"""Report assembly, replay and validation for 03B (issue #14), NumPy only.

run_experiment.py (torch) trains and calls run_entry()/case_entries()/summarize();
CI has no torch and calls validate_report(), which replays every stored
parameter set with the NumPy Taylor-mode forward pass and recomputes every
deterministic number: predictions, metrics, boundary values, per-case SI
metrics, gate flags and the summary. Wall-clock fields (elapsed_s, latency)
and the torch loss history cannot be recomputed; they are only range checked,
and the torch final losses are compared with an independent NumPy
recomputation of the same objective.

Report contract (agreed with the acceptance tests of #14):
    schema_version "engmath.03b.pinn_report/1"; fixture_sha256; grid (exactly
    the #13 GRID_CONFIG_KEYS); gate {"metric": "rel_l2", "threshold": 0.01};
    runs[] {variant, seed, params, train_xi, eval {xi, w_hat_pred},
            metrics {rel_l2, max_abs_error, residual_rms, residual_max,
                     bc {w_0, w_1, d2_0, d2_1}}, losses, gate_passed, steps,
            elapsed_s, extra_eval}
    cases[] {case_id, split, variant, seed, status, rel_l2_m, ...}
All model quantities are in w_hat units (dimensionless deflection of #13).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from reference.euler_bernoulli import EulerBernoulliOracle
from reference.fixtures import compute_file_sha256, load_provisional_fixtures
from reference.grids import GRID_CONFIG_KEYS, build_separated_grids, min_grid_separation
from reference.metrics import max_absolute_error, relative_l2_error

from . import problem as pb
from .taylor_mlp import as_params, model_derivatives

SCHEMA_VERSION = "engmath.03b.pinn_report/1"
SEEDS = (3407, 3408, 3409)
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
REPORT_PATH = REPORTS_DIR / "03b_pinn_report.json"
REL_TOL = 1e-9
ABS_TOL = 1e-13
LOSS_KEYS = {
    "pinn_penalty": ("residual", "bc"),
    "pinn_hard_bc": ("residual",),
    "supervised_mlp": ("data",),
}
ZERO_LOAD = "NOT_APPLICABLE_ZERO_LOAD"


def primary_grid_config() -> dict[str, Any]:
    """The #13 fixture's default grid (exactly GRID_CONFIG_KEYS)."""
    cfg = dict(load_provisional_fixtures().default_grids)
    assert set(cfg) == GRID_CONFIG_KEYS
    return cfg


def extra_grid_configs() -> dict[str, dict[str, Any]]:
    base = primary_grid_config()
    out = {}
    for name, g in pb.EVAL_GRIDS.items():
        if name == pb.PRIMARY_EVAL:
            continue
        out[name] = {**base, **g}
    return out


def _grid_bundle(cfg: Mapping[str, Any], spec=None):
    return build_separated_grids(spec or pb.UNIT_SPEC, **dict(cfg))


def replay(run: Mapping[str, Any], xi: Sequence[float]) -> tuple[list[float], ...]:
    """(w_hat, w_hat', w_hat'', w_hat''', w_hat'''') of a run at xi, from its params."""
    params = as_params(run["params"])
    d = model_derivatives(params, list(xi), hard_bc=run["variant"] in pb.HARD_BC_VARIANTS)
    return tuple([float(v) * pb.W_HAT_PEAK for v in dk] for dk in d)


def _metrics(d: tuple[list[float], ...], xi: Sequence[float]) -> dict[str, float]:
    from reference.euler_bernoulli import dimensionless_deflection

    ref = [dimensionless_deflection(float(x)) for x in xi]
    res = [v4 - 1.0 for v4 in d[4]]
    return {
        "rel_l2": relative_l2_error(d[0], ref),
        "max_abs_error": max_absolute_error(d[0], ref),
        "residual_rms": math.sqrt(math.fsum(r * r for r in res) / len(res)),
        "residual_max": max(abs(r) for r in res),
    }


def run_metrics(run: Mapping[str, Any], xi: Sequence[float]) -> dict[str, Any]:
    m = _metrics(replay(run, xi), xi)
    b = replay(run, [0.0, 1.0])
    m["bc"] = {"w_0": b[0][0], "w_1": b[0][1], "d2_0": b[2][0], "d2_1": b[2][1]}
    return m


def run_entry(variant: str, seed: int, raw_params: Any, *, losses: Mapping[str, float],
              steps: int, elapsed_s: float, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build one runs[] item from trained parameters (deterministic part recomputed here)."""
    if variant not in pb.VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    cfg = primary_grid_config()
    g = _grid_bundle(cfg)
    run: dict[str, Any] = {"variant": variant, "seed": seed, "params": raw_params}
    xi = list(g.evaluation_xi)
    run["train_xi"] = list(g.collocation_xi)
    run["eval"] = {"xi": xi, "w_hat_pred": replay(run, xi)[0]}
    run["metrics"] = run_metrics(run, xi)
    run["losses"] = {k: float(v) for k, v in losses.items()}
    run["gate_passed"] = run["metrics"]["rel_l2"] <= pb.GATE_REL_L2
    run["steps"] = int(steps)
    run["elapsed_s"] = float(elapsed_s)
    run["extra_eval"] = {**deterministic_extra(run), **dict(extra or {})}
    return run


def deterministic_extra(run: Mapping[str, Any]) -> dict[str, Any]:
    """Second evaluation grid, collocation residual and NumPy loss recomputation."""
    params = as_params(run["params"])
    out = {"params_sha256": params_sha256(run["params"]), "grids": {}}
    for name, cfg in extra_grid_configs().items():
        xi = list(_grid_bundle(cfg).evaluation_xi)
        out["grids"][name] = _metrics(replay(run, xi), xi)
    tx = run["train_xi"]
    out["collocation"] = _metrics(replay(run, tx), tx)
    out["losses_numpy"] = pb.loss_components(params, np.asarray(tx), variant=run["variant"])
    return out


def params_sha256(raw_params: Any) -> str:
    blob = json.dumps(raw_params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def case_entries(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """SI comparison of one run against the #13 oracle on every valid fixture case.

    w(x) = (q L^4 / EI) * w_hat(x / L), evaluated at the case's evaluation_x_m.
    Relative metrics are scale invariant, so loaded cases reproduce the
    dimensionless rel_l2 up to rounding (all cases collapse onto one w_hat curve).
    """
    cfg = primary_grid_config()
    out = []
    for c in load_provisional_fixtures().valid_cases:
        spec = c.spec
        g = _grid_bundle(cfg, spec)
        oracle = EulerBernoulliOracle(spec)
        scale = oracle.scales.signed_deflection_scale_m
        xi = [x / spec.length_m for x in g.evaluation_x_m]
        pred = [scale * w for w in replay(run, xi)[0]]
        ref = [oracle.deflection(x) for x in g.evaluation_x_m]
        entry = {
            "case_id": spec.case_id,
            "split": c.split,
            "variant": run["variant"],
            "seed": run["seed"],
            "max_abs_error_m": max_absolute_error(pred, ref),
        }
        if spec.distributed_load_n_per_m == 0.0:
            entry.update(status=ZERO_LOAD, rel_l2_m=None)
        else:
            entry.update(status="EVALUATED", rel_l2_m=relative_l2_error(pred, ref))
        out.append(entry)
    return out


def summarize(runs: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per variant; passes only if every seed passes (no seed selection)."""
    out = {}
    for variant in pb.VARIANTS:
        vr = [r for r in runs if r["variant"] == variant]
        if not vr:
            continue
        l2 = sorted(r["metrics"]["rel_l2"] for r in vr)
        extra_l2 = [m["rel_l2"] for r in vr for m in r["extra_eval"]["grids"].values()]
        case_l2 = [c["rel_l2_m"] for c in cases if c["variant"] == variant and c["status"] == "EVALUATED"]
        bc = [r["metrics"]["bc"] for r in vr]
        out[variant] = {
            "seeds": sorted(r["seed"] for r in vr),
            "rel_l2_min": l2[0],
            "rel_l2_median": l2[len(l2) // 2],
            "rel_l2_max": l2[-1],
            "worst_rel_l2_all_grids_and_cases": max(l2 + extra_l2 + case_l2),
            "residual_rms_max": max(r["metrics"]["residual_rms"] for r in vr),
            "residual_max_max": max(r["metrics"]["residual_max"] for r in vr),
            "bc_w_abs_max": max(max(abs(b["w_0"]), abs(b["w_1"])) for b in bc),
            "bc_d2_abs_max": max(max(abs(b["d2_0"]), abs(b["d2_1"])) for b in bc),
            "all_seeds_gate_passed": all(r["gate_passed"] for r in vr),
            "all_grids_and_cases_within_threshold": max(l2 + extra_l2 + case_l2) <= pb.GATE_REL_L2,
        }
    return out


# ----------------------------------------------------------------------------
# Validation (CI)


def _close(a: Any, b: Any, path: str, errors: list[str]) -> None:
    if isinstance(b, Mapping):
        if not isinstance(a, Mapping) or set(a) != set(b):
            errors.append(f"{path}: keys differ")
            return
        for k in b:
            _close(a[k], b[k], f"{path}.{k}", errors)
    elif isinstance(b, (list, tuple)):
        if not isinstance(a, list) or len(a) != len(b):
            errors.append(f"{path}: list length differs")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]", errors)
    elif isinstance(b, bool) or b is None or isinstance(b, str):
        if a != b or type(a) is not type(b):
            errors.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(b, (int, float)):
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a):
            errors.append(f"{path}: {a!r} is not a finite number")
        elif not math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            errors.append(f"{path}: {a!r} != recomputed {b!r}")
    else:
        errors.append(f"{path}: unexpected type {type(b).__name__}")


def _load(path: Path) -> Any:
    def no_const(name: str) -> Any:
        raise ValueError(f"JSON constant {name} not allowed")

    def no_dupes(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate key {k!r}")
            d[k] = v
        return d

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=no_const,
                      object_pairs_hook=no_dupes)


def _positive(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def _check_run(run: Mapping[str, Any], grid_cfg: Mapping[str, Any], errors: list[str]) -> None:
    key = f"{run.get('variant')}-s{run.get('seed')}"
    required = {"variant", "seed", "params", "train_xi", "eval", "metrics", "losses",
                "gate_passed", "steps", "elapsed_s", "extra_eval"}
    if not isinstance(run, Mapping) or not required <= set(run):
        errors.append(f"{key}: missing run keys {sorted(required - set(run or {}))}")
        return
    try:
        as_params(run["params"])
    except (ValueError, TypeError) as exc:
        errors.append(f"{key}: bad params: {exc}")
        return
    g = _grid_bundle(grid_cfg)
    _close(run["train_xi"], list(g.collocation_xi), f"{key}.train_xi", errors)
    ev = run["eval"]
    if not isinstance(ev, Mapping) or set(ev) != {"xi", "w_hat_pred"}:
        errors.append(f"{key}.eval: keys must be xi, w_hat_pred")
        return
    _close(ev["xi"], list(g.evaluation_xi), f"{key}.eval.xi", errors)
    tx = run["train_xi"]
    if isinstance(tx, list) and all(isinstance(x, float) and 0.0 < x < 1.0 for x in tx) and isinstance(ev["xi"], list):
        try:
            sep = min_grid_separation(tx, ev["xi"])
            if not sep >= grid_cfg["min_separation_xi"]:
                errors.append(f"{key}: train/eval separation {sep!r} below min_separation_xi")
        except (ValueError, TypeError) as exc:
            errors.append(f"{key}: separation check failed: {exc}")
    else:
        errors.append(f"{key}: train_xi must be floats strictly inside (0, 1)")
    xi = list(g.evaluation_xi)
    _close(ev["w_hat_pred"], replay(run, xi)[0], f"{key}.eval.w_hat_pred", errors)
    expected = run_metrics(run, xi)
    _close(run["metrics"], expected, f"{key}.metrics", errors)
    gate = expected["rel_l2"] <= pb.GATE_REL_L2
    if run["gate_passed"] is not gate:
        errors.append(f"{key}.gate_passed must be {gate}")
    losses = run["losses"]
    want = LOSS_KEYS.get(run["variant"])
    if want is None:
        errors.append(f"{key}: unknown variant")
    elif not isinstance(losses, Mapping) or set(losses) != set(want):
        errors.append(f"{key}.losses keys must be {want}")
    else:
        np_loss = pb.loss_components(as_params(run["params"]), np.asarray(tx), variant=run["variant"])
        for k in want:
            v = losses[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                errors.append(f"{key}.losses.{k} must be finite and >= 0")
            elif not math.isclose(v, np_loss[k], rel_tol=1e-6, abs_tol=1e-14):
                errors.append(f"{key}.losses.{k}: torch {v!r} != NumPy {np_loss[k]!r}")
    if isinstance(run["steps"], bool) or not isinstance(run["steps"], int) or run["steps"] < 1:
        errors.append(f"{key}.steps must be a positive integer")
    if not _positive(run["elapsed_s"]):
        errors.append(f"{key}.elapsed_s must be positive and finite")
    extra = run["extra_eval"]
    if not isinstance(extra, Mapping):
        errors.append(f"{key}.extra_eval must be an object")
        return
    det = deterministic_extra(run)
    for k, v in det.items():
        _close(extra.get(k), v, f"{key}.extra_eval.{k}", errors)
    if not _positive(extra.get("inference_us_per_point")):
        errors.append(f"{key}.extra_eval.inference_us_per_point must be positive")
    hist = extra.get("torch_history")
    if not isinstance(hist, list) or not hist or not isinstance(hist[-1], Mapping) or hist[-1].get("stage") != "final":
        errors.append(f"{key}.extra_eval.torch_history must end with a final entry")


def validate_report(path: Path | str = REPORT_PATH) -> list[str]:
    """Return a list of problems; empty means the report replays. Never raises on content."""
    errors: list[str] = []
    try:
        report = _load(Path(path))
    except (OSError, ValueError) as exc:
        return [f"cannot load report: {exc}"]
    if not isinstance(report, Mapping):
        return ["report must be a JSON object"]
    try:
        _validate(report, errors)
    except Exception as exc:  # content-driven failures become findings, not crashes
        errors.append(f"validation aborted: {type(exc).__name__}: {exc}")
    return errors


def _validate(report: Mapping[str, Any], errors: list[str]) -> None:
    if report.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if report.get("issue") != 14:
        errors.append("issue must be 14")
    if report.get("fixture_sha256") != compute_file_sha256():
        errors.append("fixture_sha256 does not match the #13 fixture")
    grid_cfg = primary_grid_config()
    if report.get("grid") != grid_cfg:
        errors.append(f"grid must be exactly the #13 default grid {grid_cfg}")
    if report.get("gate") != {"metric": "rel_l2", "threshold": pb.GATE_REL_L2}:
        errors.append("gate must be {'metric': 'rel_l2', 'threshold': 0.01}")
    if report.get("extra_eval_grids") != extra_grid_configs():
        errors.append("extra_eval_grids differ from the declared extra grids")
    safety = report.get("safety", {})
    for flag in ("gpu_used", "holdout_used_for_training", "evaluation_used_for_selection"):
        if not isinstance(safety, Mapping) or safety.get(flag) is not False:
            errors.append(f"safety.{flag} must be false")
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("runs must be a non-empty list")
        return
    keys = [(r.get("variant"), r.get("seed")) if isinstance(r, Mapping) else None for r in runs]
    expected = sorted((v, s) for v in pb.VARIANTS for s in SEEDS)
    if None in keys or sorted(keys) != expected:
        errors.append(f"runs must be exactly variants x seeds {expected}")
    for r in runs:
        if isinstance(r, Mapping):
            _check_run(r, grid_cfg, errors)
    if errors:
        return
    cases = [c for r in runs for c in case_entries(r)]
    _close(report.get("cases"), cases, "cases", errors)
    _close(report.get("summary"), summarize(runs, cases), "summary", errors)
