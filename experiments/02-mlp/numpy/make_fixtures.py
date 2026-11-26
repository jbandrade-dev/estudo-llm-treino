"""Generate PROVISIONAL local fixtures for the span-width task (issue #11).

Format is local to this slice, no interoperable manifest, no compatibility
promise (CONVENTIONS: until #3/#5). Raw physical units; normalisation is a
later step and must be fit on train only. Seed 3407.

Usage: python make_fixtures.py OUT_DIR
Writes fixtures.json and prints its sha256. Nothing is written inside the repo
unless OUT_DIR points there.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from span_reference import DOMAIN, InvalidGeometry, span_width

SEED = 3407
PROVISIONAL = "PROVISIONAL local fixture; no interoperable manifest; not for fabrication"
THICKNESSES = (12.0, 15.0, 18.0, 25.0)


def _row(w, t, n):
    return {"width_mm": float(w), "thickness_mm": float(t), "dividers": int(n),
            "span_mm": span_width(float(w), float(t), int(n))}


def _unique_triples(rng, count, w_lo, w_hi, thicknesses, d_lo, d_hi, exclude):
    out = []
    seen = set(exclude)
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > count * 1000:
            raise RuntimeError("cannot draw enough unique triples")
        w = float(rng.integers(int(w_lo * 2), int(w_hi * 2) + 1)) / 2.0  # 0.5 mm grid
        t = float(thicknesses[rng.integers(len(thicknesses))])
        n = int(rng.integers(d_lo, d_hi + 1))
        key = (w, t, n)
        if key in seen:
            continue
        try:
            row = _row(w, t, n)
        except InvalidGeometry:
            continue
        seen.add(key)
        out.append(row)
    return out


def build(n_train=400, n_val=100, n_holdout=100, n_extrap=100):
    for c in (n_train, n_val, n_holdout, n_extrap):
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise ValueError("split counts must be integers >= 0")
    rng = np.random.default_rng(SEED)
    (w0, w1), _, (d0, d1) = DOMAIN["width_mm"], DOMAIN["thickness_mm"], DOMAIN["dividers"]

    # Edge triples are reserved before any draw so no split can contain them,
    # whatever the counts. Default output is unchanged: no default draw hit them.
    edge = [_row(w0, 12.0, 0), _row(w1, 12.0, 0), _row(w0, 25.0, 5), _row(w1, 25.0, 5),
            _row(w0, 12.0, 5), _row(w1, 25.0, 0)]
    used = {(r["width_mm"], r["thickness_mm"], r["dividers"]) for r in edge}

    def take(count, *args):
        rows = _unique_triples(rng, count, *args, exclude=used)
        used.update((r["width_mm"], r["thickness_mm"], r["dividers"]) for r in rows)
        return rows

    # Splits are disjoint by triple; all in-domain.
    train = take(n_train, w0, w1, THICKNESSES, d0, d1)
    val = take(n_val, w0, w1, THICKNESSES, d0, d1)
    holdout = take(n_holdout, w0, w1, THICKNESSES, d0, d1)
    # Extrapolation: wider than the training range (width axis only), reported separately.
    extrap = take(n_extrap, w1 + 0.5, w1 + 400.0, THICKNESSES, d0, d1)

    # Edge case with exactly zero-ish margin is invalid, so listed below instead.
    invalid = [
        {"width_mm": 0.0, "thickness_mm": 18.0, "dividers": 1, "reason": "width zero"},
        {"width_mm": -500.0, "thickness_mm": 18.0, "dividers": 1, "reason": "width negative"},
        {"width_mm": 500.0, "thickness_mm": 0.0, "dividers": 1, "reason": "thickness zero"},
        {"width_mm": 500.0, "thickness_mm": -18.0, "dividers": 1, "reason": "thickness negative"},
        {"width_mm": 500.0, "thickness_mm": 18.0, "dividers": -1, "reason": "negative dividers"},
        {"width_mm": 500.0, "thickness_mm": 18.0, "dividers": 1.5, "reason": "non-integer dividers"},
        {"width_mm": 36.0, "thickness_mm": 18.0, "dividers": 0, "reason": "panels consume whole width"},
        {"width_mm": 50.0, "thickness_mm": 18.0, "dividers": 5, "reason": "panels exceed width"},
        {"width_mm": float("nan"), "thickness_mm": 18.0, "dividers": 1, "reason": "NaN width"},
        {"width_mm": float("inf"), "thickness_mm": 18.0, "dividers": 1, "reason": "inf width"},
    ]
    # JSON has no NaN/inf: store those as strings.
    for r in invalid:
        for k in ("width_mm", "thickness_mm"):
            if isinstance(r[k], float) and not np.isfinite(r[k]):
                r[k] = repr(r[k])
    return {
        "status": PROVISIONAL,
        "seed": SEED,
        "formula": "span = (W - (n+2)*t) / (n+1), unrounded",
        "domain": {k: list(v) for k, v in DOMAIN.items()},
        "train": train, "val": val, "holdout_in_domain": holdout,
        "extrapolation": extrap, "edge_cases": edge, "invalid": invalid,
    }


def serialise(fx) -> bytes:
    return json.dumps(fx, sort_keys=True, indent=1, allow_nan=False).encode("utf-8")


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    data = serialise(build())
    (out / "fixtures.json").write_bytes(data)
    print(f"fixtures.json sha256={hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
