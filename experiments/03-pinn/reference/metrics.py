"""Pure-stdlib reference error metrics for PINN / surrogate evaluation.

Supports the diagnostic metrics defined in docs/ENGMATH_RESEARCH_ROADMAP.md
(section 03 — PINN): relative L2 error, maximum deflection error, normalized
PDE residuals, and boundary condition violations.

These are discrete, unweighted sample norms evaluated on a supplied grid; they are
diagnostics, not evidence that any model was trained or validated.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .euler_bernoulli import BeamScales


@dataclass(frozen=True)
class NormalizedResidualMetrics:
    """Dimensionless PDE residual norms normalized by |q|."""

    rms_l2: float
    linf: float


@dataclass(frozen=True)
class BoundaryViolationMetrics:
    """Absolute and scale-normalized boundary condition errors at x=0 and x=L."""

    deflection_left_abs_m: float
    deflection_right_abs_m: float
    curvature_left_abs_inv_m: float
    curvature_right_abs_inv_m: float
    deflection_max_normalized: float | None
    curvature_max_normalized: float | None


def _validate_pair(predicted: Sequence[float], reference: Sequence[float]) -> None:
    if len(predicted) == 0 or len(predicted) != len(reference):
        raise ValueError(
            f"predicted ({len(predicted)}) and reference ({len(reference)}) "
            "must be non-empty sequences of equal length."
        )
    for idx, (p, r) in enumerate(zip(predicted, reference)):
        if not math.isfinite(p) or not math.isfinite(r):
            raise ValueError(f"Non-finite value at index {idx}: pred={p!r}, ref={r!r}.")


def _finite_differences(predicted: Sequence[float], reference: Sequence[float]) -> list[float]:
    diffs = [p - r for p, r in zip(predicted, reference)]
    for idx, d in enumerate(diffs):
        if not math.isfinite(d):
            raise ValueError(f"Difference overflows float64 at index {idx}.")
    return diffs


def _finite_ratio(numerator: float, denominator: float, label: str) -> float:
    """numerator / denominator, rejecting overflow and silent underflow to zero."""
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise ValueError(f"{label}: norm overflows float64 (outside supported range).")
    ratio = numerator / denominator
    if not math.isfinite(ratio):
        raise ValueError(f"{label}: ratio overflows float64 (outside supported range).")
    if ratio == 0.0 and numerator != 0.0:
        raise ValueError(f"{label}: nonzero error underflows to 0.0 (outside supported range).")
    return ratio


def relative_l2_error(predicted: Sequence[float], reference: Sequence[float]) -> float:
    """Compute ||predicted - reference||_2 / ||reference||_2.

    Discrete, unweighted Euclidean norm over the given samples (not an integral L2
    norm on non-uniform grids, which would need quadrature weights). Norms use the
    scaled math.hypot, so sums of squares neither overflow nor underflow; results
    that are not finite, or nonzero errors that underflow to 0.0, raise ValueError.
    """
    _validate_pair(predicted, reference)
    ref_norm = math.hypot(*reference)
    if ref_norm == 0.0:
        raise ValueError(
            "Reference L2 norm is zero; relative L2 error is undefined (use absolute error)."
        )
    err_norm = math.hypot(*_finite_differences(predicted, reference))
    return _finite_ratio(err_norm, ref_norm, "relative_l2_error")


def max_absolute_error(predicted: Sequence[float], reference: Sequence[float]) -> float:
    """Compute L-infinity error max_i |predicted_i - reference_i|."""
    _validate_pair(predicted, reference)
    return max(abs(d) for d in _finite_differences(predicted, reference))


def peak_magnitude_relative_error(
    predicted: Sequence[float],
    reference: Sequence[float],
) -> float:
    """Compute |max(|predicted|) - max(|reference|)| / max(|reference|).

    Convention: compares peak MAGNITUDES only; it is sign- and location-insensitive
    (a sign-inverted prediction scores 0 while its relative L2 error is 2). Never use
    it as an isolated acceptance gate; pair it with relative_l2_error.
    """
    _validate_pair(predicted, reference)
    ref_peak = max(abs(r) for r in reference)
    if ref_peak == 0.0:
        raise ValueError(
            "Reference peak deflection is zero; relative peak error is undefined."
        )
    pred_peak = max(abs(p) for p in predicted)
    return _finite_ratio(abs(pred_peak - ref_peak), ref_peak, "peak_magnitude_relative_error")


def max_deflection_relative_error(
    predicted: Sequence[float],
    reference: Sequence[float],
) -> float:
    """Backward-compatible name for peak_magnitude_relative_error (same convention)."""
    return peak_magnitude_relative_error(predicted, reference)


def normalized_residual_norms(
    residuals_n_per_m: Sequence[float],
    distributed_load_n_per_m: float,
) -> NormalizedResidualMetrics:
    """Compute RMS L2 and Linf norms of (E*I*w'''' - q) / |q|."""
    if len(residuals_n_per_m) == 0:
        raise ValueError("residuals_n_per_m must not be empty.")
    if not math.isfinite(distributed_load_n_per_m) or distributed_load_n_per_m == 0.0:
        raise ValueError(
            "distributed_load_n_per_m must be finite and non-zero for normalization."
        )
    abs_q = abs(distributed_load_n_per_m)
    normed = []
    for idx, res in enumerate(residuals_n_per_m):
        if not math.isfinite(res):
            raise ValueError(f"Non-finite residual at index {idx}: {res!r}.")
        value = res / abs_q
        if not math.isfinite(value):
            raise ValueError(f"Normalized residual overflows float64 at index {idx}.")
        normed.append(value)
    # Scaled norm: avoids overflow/underflow of the sum of squares.
    rms_l2 = math.hypot(*normed) / math.sqrt(len(normed))
    if not math.isfinite(rms_l2):
        raise ValueError("Residual RMS norm overflows float64 (outside supported range).")
    linf = max(abs(v) for v in normed)
    return NormalizedResidualMetrics(rms_l2=rms_l2, linf=linf)


def boundary_violation_metrics(
    *,
    w_left_m: float,
    w_right_m: float,
    w2_left_inv_m: float,
    w2_right_inv_m: float,
    scales: BeamScales,
) -> BoundaryViolationMetrics:
    """Evaluate absolute and scale-normalized boundary condition residuals."""
    for name, val in (
        ("w_left_m", w_left_m),
        ("w_right_m", w_right_m),
        ("w2_left_inv_m", w2_left_inv_m),
        ("w2_right_inv_m", w2_right_inv_m),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite (got {val!r}).")

    w0_abs = abs(w_left_m)
    wL_abs = abs(w_right_m)
    w2_0_abs = abs(w2_left_inv_m)
    w2_L_abs = abs(w2_right_inv_m)

    w_norm = (
        max(w0_abs, wL_abs) / scales.deflection_scale_m
        if scales.deflection_scale_m > 0.0
        else None
    )
    w2_norm = (
        max(w2_0_abs, w2_L_abs) / scales.curvature_scale_inv_m
        if scales.curvature_scale_inv_m > 0.0
        else None
    )

    return BoundaryViolationMetrics(
        deflection_left_abs_m=w0_abs,
        deflection_right_abs_m=wL_abs,
        curvature_left_abs_inv_m=w2_0_abs,
        curvature_right_abs_inv_m=w2_L_abs,
        deflection_max_normalized=w_norm,
        curvature_max_normalized=w2_norm,
    )
