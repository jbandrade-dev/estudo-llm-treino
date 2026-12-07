"""Run the 02B grid (issue #12) on CPU and write the report.

Grid: hidden width 16/32/64 (2 hidden layers) x normalisation standard/none
x seeds. Training sees only the #11 train split; the normaliser is fitted on
train only; selection uses val MAE only (mlp_common.select_run). Holdout and
extrapolation are evaluated once, after training, for every run, and are
reported separately. The analytical formula remains the reference.

Usage (from the repo root):
  python experiments/02-mlp/torch/run_grid.py --out experiments/02-mlp/reports
  python experiments/02-mlp/torch/run_grid.py --out /tmp/x --steps 200 --seeds 3407 --hidden 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import mlp_torch as mt  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" before torch)
from mlp_common import (EVAL_SPLITS, FEATURES, GATE_MAE_MM, GATE_MAX_MM, REPORT_SCHEMA,  # noqa: E402
                        Normalizer, error_metrics, fixtures_sha256, gate, load_splits,
                        numpy_forward, select_run, span_width, validate_report)

DEFAULTS = {"hidden": [16, 32, 64], "depth": 2, "normalization": ["standard", "none"],
            "seeds": [3407, 3408, 3409], "steps": 20000, "lr": 1e-2,
            "max_seconds_per_run": 120.0, "max_seconds_total": 900.0}
REPORT_NAME = "02b_torch_report.json"
SUMMARY_NAME = "02b_torch_report.md"


def _git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10, check=True).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_one(splits, hidden, depth, norm_mode, seed, steps, lr, max_seconds):
    mt.set_determinism(seed)
    x_tr, y_tr = splits["train"]
    norm = Normalizer.fit(norm_mode, x_tr, y_tr)
    model = mt.build_mlp(hidden, depth, seed=seed)
    log = mt.train(model, norm, x_tr, y_tr, steps=steps, lr=lr, max_seconds=max_seconds)
    preds, metrics = {}, {}
    metrics["train"] = error_metrics(mt.predict_mm(model, norm, x_tr), y_tr)
    for split in EVAL_SPLITS:
        p = mt.predict_mm(model, norm, splits[split][0]).reshape(-1)
        preds[split] = [float(v) if np.isfinite(v) else None for v in p]
        metrics[split] = error_metrics(p, splits[split][1])
    run = {"run_id": f"h{hidden}-d{depth}-{norm_mode}-s{seed}", "hidden": hidden, "depth": depth,
           "normalization": norm_mode, "seed": seed, "n_params": mt.n_params(model),
           "normalizer": norm.to_dict(), "training": log, "metrics": metrics, "predictions": preds}
    return run, model, norm


def per_dividers(x, y, pred):
    out = {}
    err = np.abs(np.asarray(pred).reshape(-1) - y.reshape(-1))
    for n in sorted(set(int(v) for v in x[:, 2])):
        m = x[:, 2] == n
        out[str(n)] = {"n": int(m.sum()), "mae": float(err[m].mean()), "max": float(err[m].max())}
    return out


def worst_cases(x, y, pred, k=5):
    err = np.abs(np.asarray(pred).reshape(-1) - y.reshape(-1))
    idx = np.argsort(-err, kind="stable")[:k]
    return [{FEATURES[0]: float(x[i, 0]), FEATURES[1]: float(x[i, 1]), FEATURES[2]: int(x[i, 2]),
             "span_mm": float(y[i, 0]), "pred_mm": float(pred[i]), "abs_err_mm": float(err[i])} for i in idx]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hidden", type=int, nargs="+", default=DEFAULTS["hidden"])
    ap.add_argument("--normalization", nargs="+", default=DEFAULTS["normalization"], choices=Normalizer.MODES)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULTS["seeds"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--max-seconds-per-run", type=float, default=DEFAULTS["max_seconds_per_run"])
    ap.add_argument("--max-seconds-total", type=float, default=DEFAULTS["max_seconds_total"])
    args = ap.parse_args(argv)

    repo = Path(__file__).resolve().parents[3]
    splits = load_splits()
    t_start = time.perf_counter()
    runs, models = [], {}
    budget_stop = False
    for hidden in args.hidden:
        for norm_mode in args.normalization:
            for seed in args.seeds:
                if time.perf_counter() - t_start > args.max_seconds_total:
                    budget_stop = True
                    break
                run, model, norm = run_one(splits, hidden, DEFAULTS["depth"], norm_mode, seed,
                                           args.steps, args.lr, args.max_seconds_per_run)
                runs.append(run)
                models[run["run_id"]] = (model, norm)
                m = run["metrics"]
                print(f"{run['run_id']}: {run['training']['seconds']:.1f}s val MAE={m['val']['mae']} "
                      f"holdout MAE={m['holdout_in_domain']['mae']} max={m['holdout_in_domain']['max']}",
                      flush=True)
    total_s = time.perf_counter() - t_start

    sel = select_run(runs)
    model, norm = models[sel["run_id"]]
    hold = sel["metrics"]["holdout_in_domain"]
    x_one = splits["holdout_in_domain"][0][:1]
    layers = mt.export_layers(model)
    w, t, n = (float(x_one[0, 0]), float(x_one[0, 1]), int(x_one[0, 2]))
    lat = {
        "note": "batch of 1, single thread, this machine only; diagnostic, not a benchmark",
        "torch_model": mt.model_latency(model, norm, x_one),
        "numpy_replay": mt.latency(lambda: numpy_forward(layers, norm, x_one)),
        "formula": mt.latency(lambda: span_width(w, t, n)),
    }
    same_cfg = [r for r in runs if (r["hidden"], r["normalization"]) == (sel["hidden"], sel["normalization"])]
    xs, ys = splits["holdout_in_domain"]
    pred_h = np.asarray(sel["predictions"]["holdout_in_domain"], dtype=np.float64)
    report = {
        "schema": REPORT_SCHEMA,
        "issue": 12,
        "status_note": "PROVISIONAL local fixtures from #11; didactic experiment, not for fabrication",
        "base_sha": _git_head(repo),
        "command": "python experiments/02-mlp/torch/run_grid.py " + " ".join(sys.argv[1:] if argv is None else argv),
        "environment": {"python": platform.python_version(), "torch": mt.torch.__version__,
                        "numpy": np.__version__, "platform": platform.platform(),
                        "machine": platform.machine(), "threads": 1, "device": "cpu",
                        "dtype": "float64", "cuda_visible_devices": mt.os.environ.get("CUDA_VISIBLE_DEVICES")},
        "fixtures_sha256": fixtures_sha256(),
        "trained_on_holdout": False,
        "protocol": {
            "train_split": "train (n=%d)" % len(splits["train"][1]),
            "selection": "lowest val MAE; ties: smaller hidden, standard before none, lower seed",
            "holdout_use": "evaluated once after training; never used for training, normalisation or selection",
            "extrapolation": "width > 1200 mm only; reported separately, outside the gate",
            "normalizer": "z-score fitted on train only (inputs and target) or none",
            "optimizer": "Adam full batch, cosine decay to lr*1e-3, MSE on the (normalised) target",
            "grid": {"hidden": args.hidden, "depth": DEFAULTS["depth"], "normalization": args.normalization,
                     "seeds": args.seeds, "steps": args.steps, "lr": args.lr},
            "limits": {"max_seconds_per_run": args.max_seconds_per_run,
                       "max_seconds_total": args.max_seconds_total, "gpu": False},
            "metrics": "absolute error in mm: MAE, RMSE, p95 (numpy linear interpolation), max",
        },
        "total_seconds": total_s,
        "budget_stop": budget_stop,
        "runs": runs,
        "selected": {"run_id": sel["run_id"], "layers": layers,
                     "holdout_per_dividers": per_dividers(xs, ys, pred_h),
                     "holdout_worst5": worst_cases(xs, ys, pred_h),
                     "seeds_of_selected_config_passing_gate": sum(
                         gate(r["metrics"]["holdout_in_domain"]) for r in same_cfg),
                     "seeds_of_selected_config": len(same_cfg)},
        "gate": {"rule": f"holdout_in_domain MAE <= {GATE_MAE_MM} mm and max <= {GATE_MAX_MM} mm "
                         "for the val-selected run",
                 "passed": gate(hold), "holdout_mae": hold["mae"], "holdout_max": hold["max"]},
        "latency": lat,
        "export": "not done: optional per the issue and only after parity; out of this PR",
    }
    problems = validate_report(report)
    if problems:
        print("report failed self-validation:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    (args.out / REPORT_NAME).write_bytes(data)
    (args.out / SUMMARY_NAME).write_text(render_summary(report, hashlib.sha256(data).hexdigest()),
                                         encoding="utf-8")
    print(f"{REPORT_NAME} sha256={hashlib.sha256(data).hexdigest()} gate_passed={report['gate']['passed']}")
    return 0


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_summary(rep, sha) -> str:
    g = rep["gate"]
    sel = rep["selected"]
    lines = [
        "# 02B: MLP PyTorch vs fórmula analítica (issue #12)",
        "",
        "Gerado por `run_grid.py`; não editar à mão. Fixtures provisórias da #11; a fórmula continua sendo a referência.",
        "",
        f"- Relatório: `{REPORT_NAME}` sha256 `{sha}`",
        f"- Fixtures #11 sha256 `{rep['fixtures_sha256']}`",
        f"- Base: `{rep['base_sha']}`; comando: `{rep['command']}`",
        f"- Ambiente: Python {rep['environment']['python']}, torch {rep['environment']['torch']}, "
        f"numpy {rep['environment']['numpy']}, CPU, float64, 1 thread",
        f"- Tempo total do grid: {rep['total_seconds']:.0f} s; parada por orçamento: {rep['budget_stop']}",
        "",
        f"## Gate didático: {'PASSOU' if g['passed'] else 'NÃO PASSOU'}",
        "",
        f"Regra: {g['rule']}. Selecionado pela val: `{sel['run_id']}` com holdout MAE "
        f"{_f(g['holdout_mae'], 4)} mm e máx {_f(g['holdout_max'], 3)} mm. "
        f"Seeds da mesma configuração que passam: {sel['seeds_of_selected_config_passing_gate']} de "
        f"{sel['seeds_of_selected_config']}.",
        "",
        "## Todas as corridas (erro absoluto em mm)",
        "",
        "| run | params | val MAE | holdout MAE | holdout RMSE | holdout p95 | holdout máx | extrap MAE | extrap máx | s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rep["runs"]:
        m = r["metrics"]
        h, e = m["holdout_in_domain"], m["extrapolation"]
        lines.append(f"| {r['run_id']} | {r['n_params']} | {_f(m['val']['mae'])} | {_f(h['mae'])} | "
                     f"{_f(h['rmse'])} | {_f(h['p95'])} | {_f(h['max'])} | {_f(e['mae'])} | {_f(e['max'])} | "
                     f"{r['training']['seconds']:.0f} |")
    lines += ["", "## Holdout do selecionado por número de divisórias", "",
              "| divisórias | n | MAE | máx |", "|---:|---:|---:|---:|"]
    for k, v in sel["holdout_per_dividers"].items():
        lines.append(f"| {k} | {v['n']} | {_f(v['mae'])} | {_f(v['max'])} |")
    lines += ["", "## Piores casos do holdout (selecionado)", "",
              "| largura | espessura | divisórias | vão real | previsto | erro |", "|---:|---:|---:|---:|---:|---:|"]
    for c in sel["holdout_worst5"]:
        lines.append(f"| {c['width_mm']} | {c['thickness_mm']} | {c['dividers']} | {_f(c['span_mm'])} | "
                     f"{_f(c['pred_mm'])} | {_f(c['abs_err_mm'])} |")
    lat = rep["latency"]
    lines += ["", "## Latência (lote de 1, esta máquina, só diagnóstico)", "",
              "| caminho | mediana µs | p95 µs |", "|---|---:|---:|"]
    for k in ("formula", "numpy_replay", "torch_model"):
        lines.append(f"| {k} | {lat[k]['median_us']:.2f} | {lat[k]['p95_us']:.2f} |")
    lines += ["", "Export: não feito (opcional e só com paridade).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
