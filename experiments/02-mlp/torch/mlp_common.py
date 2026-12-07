"""NumPy-only helpers for the PyTorch MLP slice (issue #12, 02B).

Everything here runs without torch, so CI (which has no torch) can re-check a
committed report: data loading from the #11 fixtures, the train-only
normaliser, the error metrics, a NumPy forward pass that replays stored
weights, and a report validator.

The analytical formula of #11 (span_reference.span_width) stays the reference;
an MLP prediction never replaces it.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

# Only the #11 slice directory itself is put on sys.path. Its parent
# (experiments/02-mlp) is never added here: it holds directories named
# "numpy" and "torch" that would shadow the real packages.
NUMPY_SLICE = Path(__file__).resolve().parents[1] / "numpy"
if str(NUMPY_SLICE) not in sys.path:
    sys.path.insert(0, str(NUMPY_SLICE))

import make_fixtures  # noqa: E402  (#11, unchanged)
from span_reference import span_width  # noqa: E402  (#11, unchanged)

FEATURES = ("width_mm", "thickness_mm", "dividers")
TARGET = "span_mm"
# Didactic gate from the roadmap / EVALUATION_PROTOCOL, in mm, on the
# in-domain holdout. Experimental thresholds, not industrial tolerances.
GATE_MAE_MM = 0.1
GATE_MAX_MM = 0.5
EVAL_SPLITS = ("val", "holdout_in_domain", "extrapolation", "edge_cases")
REPORT_SCHEMA = "02b-torch-report/0.1-provisional"


def fixtures_bytes() -> bytes:
    """Canonical serialisation of the default #11 fixtures (seed 3407)."""
    return make_fixtures.serialise(make_fixtures.build())


def fixtures_sha256() -> str:
    return hashlib.sha256(fixtures_bytes()).hexdigest()


def load_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {split: (x (N,3) float64, y (N,1) float64)} for train and EVAL_SPLITS.

    The target is recomputed from the analytical formula and must equal the
    fixture's stored value, so a drifted fixture cannot pass silently.
    """
    fx = make_fixtures.build()
    out = {}
    for split in ("train",) + EVAL_SPLITS:
        rows = fx[split]
        x = np.array([[float(r[k]) for k in FEATURES] for r in rows], dtype=np.float64).reshape(-1, 3)
        y = np.array([[float(r[TARGET])] for r in rows], dtype=np.float64).reshape(-1, 1)
        ref = np.array([[span_width(float(r["width_mm"]), float(r["thickness_mm"]), int(r["dividers"]))]
                        for r in rows], dtype=np.float64).reshape(-1, 1)
        if not np.array_equal(y, ref):
            raise ValueError(f"fixture target of split {split!r} differs from the analytical formula")
        out[split] = (x, y)
    return out


class Normalizer:
    """Per-column z-score fitted on the TRAIN split only.

    mode "standard": inputs and target are standardised; mode "none": identity
    (raw millimetres / counts), kept as the comparison baseline.
    """

    MODES = ("standard", "none")

    def __init__(self, mode: str, x_mean, x_std, y_mean, y_std):
        if mode not in self.MODES:
            raise ValueError(f"unknown normalisation mode {mode!r}")
        self.mode = mode
        self.x_mean = np.asarray(x_mean, dtype=np.float64).reshape(-1)
        self.x_std = np.asarray(x_std, dtype=np.float64).reshape(-1)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)
        if self.x_mean.shape != (len(FEATURES),) or self.x_std.shape != (len(FEATURES),):
            raise ValueError("normaliser needs one mean/std per feature")
        stats = list(self.x_mean) + list(self.x_std) + [self.y_mean, self.y_std]
        if not all(math.isfinite(v) for v in stats):
            raise ValueError("normaliser statistics must be finite")
        if np.any(self.x_std <= 0) or self.y_std <= 0:
            raise ValueError("normaliser std must be > 0")

    @classmethod
    def fit(cls, mode: str, x_train, y_train) -> "Normalizer":
        x_train = np.asarray(x_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        if mode == "none":
            return cls(mode, np.zeros(x_train.shape[1]), np.ones(x_train.shape[1]), 0.0, 1.0)
        if x_train.ndim != 2 or x_train.shape[0] < 2:
            raise ValueError("need at least 2 training rows to fit the normaliser")
        return cls(mode, x_train.mean(axis=0), x_train.std(axis=0), float(y_train.mean()), float(y_train.std()))

    def x(self, x):
        return (np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_std

    def y(self, y):
        return (np.asarray(y, dtype=np.float64) - self.y_mean) / self.y_std

    def y_inv(self, y_norm):
        return np.asarray(y_norm, dtype=np.float64) * self.y_std + self.y_mean

    def to_dict(self) -> dict:
        return {"mode": self.mode, "x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "y_mean": self.y_mean, "y_std": self.y_std}

    @classmethod
    def from_dict(cls, d) -> "Normalizer":
        return cls(d["mode"], d["x_mean"], d["x_std"], d["y_mean"], d["y_std"])


def error_metrics(y_pred, y_true) -> dict:
    """Absolute-error metrics in mm. p95 uses numpy's default linear interpolation."""
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"shape mismatch: {y_pred.shape} vs {y_true.shape}")
    if y_pred.size == 0:
        raise ValueError("empty split")
    # A missing/non-finite prediction is a failure, never dropped from the denominator.
    if not np.all(np.isfinite(y_pred)):
        return {"n": int(y_pred.size), "finite": False, "mae": None, "rmse": None, "p95": None, "max": None}
    err = np.abs(y_pred - y_true)
    return {"n": int(err.size), "finite": True, "mae": float(err.mean()),
            "rmse": float(np.sqrt(np.mean(err ** 2))), "p95": float(np.percentile(err, 95)),
            "max": float(err.max())}


def gate(metrics: dict) -> bool:
    """Didactic gate: MAE <= 0.1 mm and max <= 0.5 mm, finite predictions only."""
    return bool(metrics["finite"] and metrics["mae"] <= GATE_MAE_MM and metrics["max"] <= GATE_MAX_MM)


def numpy_forward(layers, normalizer: Normalizer, x) -> np.ndarray:
    """Replay a stored model: layers = [{"weight": (out,in), "bias": (out,)}, ...].

    Weight layout follows torch.nn.Linear (out_features, in_features). Hidden
    layers use ReLU, the last layer is linear; output is de-normalised to mm.
    """
    a = normalizer.x(x)
    for i, layer in enumerate(layers):
        w = np.asarray(layer["weight"], dtype=np.float64)
        b = np.asarray(layer["bias"], dtype=np.float64)
        a = a @ w.T + b
        if i < len(layers) - 1:
            a = np.maximum(a, 0.0)
    return normalizer.y_inv(a)


def select_run(runs):
    """Selection rule fixed before evaluation: lowest val MAE; ties -> lower
    hidden width, then 'standard' before 'none', then lower seed. Holdout and
    extrapolation never take part."""
    order = {m: i for i, m in enumerate(Normalizer.MODES)}

    def key(r):
        mae = r["metrics"]["val"]["mae"]
        return (math.inf if mae is None else mae, r["hidden"], order[r["normalization"]], r["seed"])

    if not runs:
        raise ValueError("no runs to select from")
    return min(runs, key=key)


def validate_report(report: dict) -> list[str]:
    """Re-check a report without torch. Returns a list of problems (empty = OK).

    Checks: fixture hash, every stored metric against predictions recomputed
    from the analytical formula, the selection rule, the gate, the normaliser
    being fitted on train only, and the selected model's stored weights
    reproducing its stored predictions.
    """
    problems: list[str] = []
    if report.get("schema") != REPORT_SCHEMA:
        return [f"schema must be {REPORT_SCHEMA!r}"]
    if report.get("fixtures_sha256") != fixtures_sha256():
        problems.append("fixtures_sha256 does not match the current #11 fixtures")
    if report.get("trained_on_holdout") is not False:
        problems.append("trained_on_holdout must be the JSON boolean false")
    splits = load_splits()
    runs = report.get("runs") or []
    if not runs:
        return problems + ["report has no runs"]
    for r in runs:
        rid = r.get("run_id")
        for split in EVAL_SPLITS:
            pred = r["predictions"][split]
            if len(pred) != len(splits[split][1]):
                problems.append(f"{rid}: {split} has {len(pred)} predictions, expected {len(splits[split][1])}")
                continue
            pred_arr = np.array([math.nan if p is None else p for p in pred], dtype=np.float64)
            recomputed = error_metrics(pred_arr, splits[split][1])
            stored = r["metrics"][split]
            for k, v in recomputed.items():
                sv = stored.get(k)
                if isinstance(v, float) and isinstance(sv, (int, float)):
                    if not math.isclose(v, sv, rel_tol=1e-12, abs_tol=1e-12):
                        problems.append(f"{rid}: {split}.{k} stored {sv} != recomputed {v}")
                elif v != sv:
                    problems.append(f"{rid}: {split}.{k} stored {sv!r} != recomputed {v!r}")
        expected_norm = Normalizer.fit(r["normalization"], *splits["train"]).to_dict()
        if r.get("normalizer") != expected_norm:
            problems.append(f"{rid}: normaliser is not the train-only fit")
    sel = report.get("selected") or {}
    expected = select_run(runs)
    if sel.get("run_id") != expected["run_id"]:
        problems.append(f"selected {sel.get('run_id')!r} but the val rule picks {expected['run_id']!r}")
    hold = expected["metrics"]["holdout_in_domain"]
    if report.get("gate", {}).get("passed") is not gate(hold):
        problems.append("gate.passed disagrees with the selected run's holdout metrics")
    layers = sel.get("layers")
    if not layers:
        problems.append("selected model weights missing")
    else:
        norm = Normalizer.from_dict(expected["normalizer"])
        dims = [len(layers[0]["weight"][0])] + [len(layer["bias"]) for layer in layers]
        if dims != [len(FEATURES)] + [expected["hidden"]] * expected["depth"] + [1]:
            problems.append(f"selected weights have layer sizes {dims}")
        else:
            for split in EVAL_SPLITS:
                replay = numpy_forward(layers, norm, splits[split][0]).reshape(-1)
                stored = np.asarray(expected["predictions"][split], dtype=np.float64)
                if not np.allclose(replay, stored, rtol=1e-9, atol=1e-9):
                    worst = float(np.max(np.abs(replay - stored)))
                    problems.append(f"selected weights do not reproduce {split} predictions (max diff {worst})")
    return problems
