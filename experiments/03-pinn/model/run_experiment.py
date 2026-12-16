"""Train all 03B runs on CPU and write the report (issue #14). Needs torch.

Usage, from the repository root:
    python experiments/03-pinn/model/run_experiment.py [--out-dir DIR]
    python experiments/03-pinn/model/run_experiment.py --validate-only

Writes 03b_pinn_report.json (weights embedded as params) and 03b_pinn_report.md,
then replays the JSON with report_check.validate_report (NumPy only).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
SLICE = Path(__file__).resolve().parents[1]
if str(SLICE) not in sys.path:
    sys.path.insert(0, str(SLICE))

import numpy as np  # noqa: E402

from model import problem as pb  # noqa: E402
from model import report_check as rc  # noqa: E402
from reference.euler_bernoulli import dimensionless_deflection  # noqa: E402
from reference.fixtures import compute_file_sha256  # noqa: E402


def _git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SLICE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _oracle_latency_us(xi) -> float:
    def fn():
        return [dimensionless_deflection(x) for x in xi]

    fn()
    t0 = time.perf_counter()
    for _ in range(200):
        fn()
    return (time.perf_counter() - t0) / (200 * len(xi)) * 1e6


def _fmt_table(summary: dict) -> list[str]:
    lines = [
        "| Variante | L2 rel. em eval.xi (mín / mediana / máx) | pior L2 (2 malhas + casos SI) "
        "| resíduo RMS máx | resíduo máx | \\|ŵ\\| no apoio máx | \\|ŵ''\\| no apoio máx | gate (todas as sementes) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v, row in summary.items():
        lines.append(
            f"| `{v}` | {row['rel_l2_min']:.2e} / {row['rel_l2_median']:.2e} / {row['rel_l2_max']:.2e} | "
            f"{row['worst_rel_l2_all_grids_and_cases']:.2e} | {row['residual_rms_max']:.2e} | "
            f"{row['residual_max_max']:.2e} | {row['bc_w_abs_max']:.1e} | {row['bc_d2_abs_max']:.1e} | "
            f"{'PASSA' if row['all_seeds_gate_passed'] else 'NÃO PASSA'} |"
        )
    return lines


def render_markdown(report: dict) -> str:
    lines = [
        "# 03B (#14): PINN e baseline supervisionado, viga Euler–Bernoulli biapoiada",
        "",
        f"Base: `{report['base_sha']}` · schema `{report['schema_version']}` · CPU float64, sem GPU.",
        "",
        "Problema adimensional da #13: ŵ''''(ξ) = 1, ŵ = ŵ'' = 0 em ξ = 0 e 1. A rede prevê "
        "v = ŵ/(5/384) (pico 1) com entrada s = 2ξ − 1; tudo abaixo está em unidades de ŵ. "
        "Treino nos 64 pontos de colocação da malha padrão da #13; avaliação em eval.xi "
        "(100 pontos médios, disjunta) e numa segunda malha disjunta (257 Lobatto interiores). "
        "Gate didático proposto no roadmap: L2 relativo ≤ 1%, exigido em todas as sementes "
        "(sem seleção de semente nem de hiperparâmetro pela avaliação).",
        "",
        *_fmt_table(report["summary"]),
        "",
        "Resíduo = ŵ'''' − 1 = (E·I·w'''' − q)/q em eval.xi. Os valores de contorno com sinal estão em cada run.",
        "",
        "## Custo (CPU, 1 thread; tempo de parede, não reprodutível bit a bit)",
        "",
        "| Run | treino (s) | passos (Adam + L-BFGS) | inferência NumPy com derivadas até 4ª (µs/ponto) |",
        "|---|---|---|---|",
    ]
    for r in report["runs"]:
        lines.append(
            f"| `{r['variant']}` s{r['seed']} | {r['elapsed_s']:.1f} | {r['steps']} | "
            f"{r['extra_eval']['inference_us_per_point']:.2f} |"
        )
    lines.append(f"| oráculo analítico (#13), só ŵ | — | — | {report['analytic_oracle_us_per_point']:.2f} |")
    lines += ["", "## Leitura", ""] + [f"- {x}" for x in report["findings"]]
    lines += ["", "## Limitações", ""] + [f"- {x}" for x in report["limitations"]]
    lines += ["", "## Reprodução", "", "```", *report["commands"], "```", ""]
    return "\n".join(lines)


def build_report(runs: list[dict], cfg: dict, base_sha: str | None, torch_version: str) -> dict:
    cases = [c for r in runs for c in rc.case_entries(r)]
    summary = rc.summarize(runs, cases)
    pen, hard, sup = (summary[v] for v in ("pinn_penalty", "pinn_hard_bc", "supervised_mlp"))
    eval_xi = runs[0]["eval"]["xi"]
    pinn_res = max(pen["residual_rms_max"], hard["residual_rms_max"])
    findings = [
        "Gate (L2 ≤ 1% em todas as sementes): "
        + ", ".join(f"{v} {'PASSA' if s['all_seeds_gate_passed'] else 'NÃO PASSA'}" for v, s in summary.items())
        + f". Pior L2 em malhas e casos SI: penalidade {pen['worst_rel_l2_all_grids_and_cases']:.1e}, "
        f"fronteira forte {hard['worst_rel_l2_all_grids_and_cases']:.1e}, supervisionado "
        f"{sup['worst_rel_l2_all_grids_and_cases']:.1e}.",
        f"Fronteira forte: |ŵ| e |ŵ''| nos apoios até {hard['bc_w_abs_max']:.0e} e {hard['bc_d2_abs_max']:.0e} "
        f"(arredondamento). Penalidade: até {pen['bc_w_abs_max']:.0e} e {pen['bc_d2_abs_max']:.0e}, pequeno mas "
        "não nulo, e depende de λ_bc.",
        f"Supervisionado: resíduo RMS até {sup['residual_rms_max']:.2g} e máximo {sup['residual_max_max']:.2g} "
        f"(em unidades de q), contra {pinn_res:.1e} nas PINNs; |ŵ''| no apoio até {sup['bc_d2_abs_max']:.1e} "
        "(pico analítico 1/8). L2 sozinho não separa os métodos, por isso resíduo e contorno vêm sempre ao lado.",
        "Os casos SI carregados (in_domain e ood_parametric) reproduzem o L2 adimensional, como esperado: todos "
        "colapsam na mesma curva ŵ(ξ). O caso de carga zero é NOT_APPLICABLE_ZERO_LOAD (saída exatamente zero, "
        "L2 relativo indefinido).",
        "As perdas finais do torch (autograd aninhado) coincidem com a recomputação NumPy (modo Taylor, "
        "implementação independente das derivadas) em todos os runs; validate_report confere com tolerância 1e-6.",
    ]
    limitations = [
        "Um único problema adimensional: não há holdout de física (#13 README). 'ood_parametric' só muda a escala; "
        "carga não uniforme, outros apoios ou EI variável não foram medidos.",
        "L2 discreto sem pesos de quadratura (métrica da #13). Gate didático, não critério de engenharia; "
        "resultado positivo aqui não aprova modelo para uso.",
        "Hiperparâmetros fixados antes do treino (1-32-32-1 tanh, Adam 3000 passos lr 1e-3 + L-BFGS ≤ 500, "
        "λ_bc = 1, 3 sementes); sem busca e sem seleção pela avaliação.",
        "Não aplicar a MDF nem usar como certificação estrutural (hipóteses EB-H1..H6 da #13).",
        "Tempos de treino e latência são de parede neste contêiner; não comparáveis entre máquinas.",
    ]
    return {
        "schema_version": rc.SCHEMA_VERSION,
        "issue": 14,
        "base_sha": base_sha,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch_version,
            "platform": platform.platform(),
            "device": "cpu",
            "dtype": "float64",
            "torch_threads": 1,
        },
        "safety": {
            "gpu_used": False,
            "holdout_used_for_training": False,
            "evaluation_used_for_selection": False,
            "mdf_applicable": False,
            "structural_certification": False,
        },
        "fixture_sha256": compute_file_sha256(),
        "grid": rc.primary_grid_config(),
        "extra_eval_grids": rc.extra_grid_configs(),
        "gate": {"metric": "rel_l2", "threshold": pb.GATE_REL_L2},
        "config": cfg,
        "seeds": list(rc.SEEDS),
        "variants": list(pb.VARIANTS),
        "normalization": {
            "input": "s = 2*xi - 1",
            "network_output": "v = w_hat / (5/384)",
            "residual": "w_hat'''' - 1 == (E I w'''' - q)/q",
            "hard_bc": "v = N - p, p cubic with p(0)=N(0), p(1)=N(1), p''(0)=N''(0), p''(1)=N''(1)",
        },
        "summary": summary,
        "analytic_oracle_us_per_point": _oracle_latency_us(eval_xi),
        "findings": findings,
        "limitations": limitations,
        "commands": [
            "python experiments/03-pinn/model/run_experiment.py",
            "python experiments/03-pinn/model/run_experiment.py --validate-only",
            "python tests/ci/ci_runner.py --mode all",
        ],
        "runs": runs,
        "cases": cases,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=rc.REPORTS_DIR)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)
    report_path = args.out_dir / rc.REPORT_PATH.name
    if not args.validate_only:
        import torch

        from model import pinn_torch as pt

        runs = []
        for variant in pb.VARIANTS:
            for seed in rc.SEEDS:
                run = pt.train_variant(variant, seed=seed)
                print(f"{variant} seed {seed}: rel_l2 {run['metrics']['rel_l2']:.3e} "
                      f"in {run['elapsed_s']:.1f}s", flush=True)
                runs.append(run)
        report = build_report(runs, pt.TrainConfig().as_dict(), _git_head(), torch.__version__)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out_dir / "03b_pinn_report.md").write_text(render_markdown(report), encoding="utf-8")
    errors = rc.validate_report(report_path)
    for e in errors[:50]:
        print("INVALID:", e)
    print("validate_report:", "PASS" if not errors else f"FAIL ({len(errors)})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
