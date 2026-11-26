"""Strictly separated collocation, boundary, and evaluation grids for PINN reference.

Key requirement (Issue #13 & docs/ENGMATH_RESEARCH_ROADMAP.md):
- Evaluation meshes MUST be strictly independent (disjoint) from collocation points.
- Collocation points MUST lie strictly in the interior (0, 1) / (0, L).
- Boundary points {0, 1} / {0, L} are tracked separately from interior PDE points.

Spatial disjointness is NOT a parameter holdout: every valid case collapses onto the
same dimensionless curve w_hat(xi), so "ood_parametric" cases differ only dimensionally,
not in physics. Grid separation is a precondition for evaluation; no training occurs here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Any, Mapping, Sequence

from .euler_bernoulli import BeamSpec
from .hypotheses import NUMERICAL_ENVELOPE_MAX, NUMERICAL_ENVELOPE_MIN, is_within_numerical_envelope


DEFAULT_GRID_SEED = 3407
DEFAULT_MIN_SEPARATION_XI = 1e-6

COLLOCATION_STRATEGIES: frozenset[str] = frozenset(
    {"uniform_interior", "chebyshev_interior", "stratified_seeded"}
)
EVALUATION_STRATEGIES: frozenset[str] = frozenset(
    {"midpoint_interior", "lobatto_interior", "chebyshev_interior"}
)
GRID_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "seed",
        "n_collocation",
        "collocation_strategy",
        "n_evaluation",
        "evaluation_strategy",
        "min_separation_xi",
    }
)


def _require_positive_tolerance(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a finite number > 0 (got {value!r}).")
    return float(value)


def _require_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1 (got {value!r}).")
    return value


@dataclass(frozen=True)
class GridBundle:
    """Immutable, verified bundle of disjoint collocation, boundary, and eval grids."""

    case_id: str
    length_m: float
    collocation_strategy: str
    evaluation_strategy: str
    seed: int
    collocation_xi: tuple[float, ...]
    boundary_xi: tuple[float, float]
    evaluation_xi: tuple[float, ...]
    collocation_x_m: tuple[float, ...]
    boundary_x_m: tuple[float, float]
    evaluation_x_m: tuple[float, ...]
    min_separation_xi: float
    sha256_fingerprint: str
    # Observed physical separation between collocation and evaluation points after x = xi * L.
    min_separation_x_m: float


def uniform_interior_xi(num_points: int) -> tuple[float, ...]:
    """Uniform strictly interior points k / (N + 1) for k = 1..N."""
    if num_points < 1:
        raise ValueError("num_points must be >= 1.")
    return tuple((k + 1) / (num_points + 1) for k in range(num_points))


def chebyshev_interior_xi(num_points: int) -> tuple[float, ...]:
    """Chebyshev-Gauss nodes mapped to (0, 1), strictly interior and ascending."""
    if num_points < 1:
        raise ValueError("num_points must be >= 1.")
    return tuple(
        0.5 * (1.0 - math.cos((2 * k + 1) * math.pi / (2 * num_points)))
        for k in range(num_points)
    )


def stratified_seeded_interior_xi(
    num_points: int,
    *,
    seed: int = DEFAULT_GRID_SEED,
) -> tuple[float, ...]:
    """Deterministic stratified interior samples in (0, 1) using stdlib Random."""
    if num_points < 1:
        raise ValueError("num_points must be >= 1.")
    rng = random.Random(seed)
    return tuple((k + rng.uniform(0.1, 0.9)) / num_points for k in range(num_points))


def midpoint_evaluation_xi(num_points: int) -> tuple[float, ...]:
    """Cell-centered midpoints (j + 0.5) / M in (0, 1).

    Note: When collocation uses uniform_interior_xi(N) with EVEN N (so N + 1 is odd),
    midpoint_evaluation_xi(M) is mathematically guaranteed to share zero points with
    collocation for ANY positive integer M.
    """
    if num_points < 1:
        raise ValueError("num_points must be >= 1.")
    return tuple((j + 0.5) / num_points for j in range(num_points))


def lobatto_interior_evaluation_xi(num_points: int) -> tuple[float, ...]:
    """Interior cosine-clustered points 0.5*(1 - cos((j+1)*pi/(M+1))) in (0, 1)."""
    if num_points < 1:
        raise ValueError("num_points must be >= 1.")
    return tuple(
        0.5 * (1.0 - math.cos((j + 1) * math.pi / (num_points + 1)))
        for j in range(num_points)
    )


def _validate_strictly_interior(points_xi: Sequence[float], label: str) -> None:
    if len(points_xi) == 0:
        raise ValueError(f"{label} grid must not be empty.")
    for idx, xi in enumerate(points_xi):
        if (
            isinstance(xi, bool)
            or not isinstance(xi, (int, float))
            or not math.isfinite(xi)
            or xi <= 0.0
            or xi >= 1.0
        ):
            raise ValueError(
                f"{label}[{idx}] = {xi!r} is not strictly interior to (0, 1)."
            )


def min_grid_separation(grid_a: Sequence[float], grid_b: Sequence[float]) -> float:
    """Compute the minimum pairwise Euclidean distance between two 1D grids."""
    if not grid_a or not grid_b:
        raise ValueError("Both grids must be non-empty.")
    sorted_a = sorted(grid_a)
    sorted_b = sorted(grid_b)
    i = 0
    j = 0
    best = math.inf
    while i < len(sorted_a) and j < len(sorted_b):
        diff = abs(sorted_a[i] - sorted_b[j])
        if diff < best:
            best = diff
        if sorted_a[i] < sorted_b[j]:
            i += 1
        else:
            j += 1
    return best


def assert_disjoint_grids(
    collocation_xi: Sequence[float],
    evaluation_xi: Sequence[float],
    *,
    min_separation_xi: float = DEFAULT_MIN_SEPARATION_XI,
) -> float:
    """Verify strict interior placement and disjointness between collocation and eval.

    min_separation_xi must be finite and > 0 (NaN/Inf/zero would make the comparison
    vacuous and accept coincident points).
    """
    min_separation_xi = _require_positive_tolerance(min_separation_xi, "min_separation_xi")
    _validate_strictly_interior(collocation_xi, "collocation_xi")
    _validate_strictly_interior(evaluation_xi, "evaluation_xi")

    sep = min_grid_separation(collocation_xi, evaluation_xi)
    if not math.isfinite(sep) or not sep >= min_separation_xi:
        raise ValueError(
            f"Collocation and evaluation grids are not sufficiently disjoint: "
            f"min separation {sep:.3e} < required {min_separation_xi:.3e}."
        )
    return sep


def _fingerprint_grids(
    collocation_xi: tuple[float, ...],
    boundary_xi: tuple[float, float],
    evaluation_xi: tuple[float, ...],
) -> str:
    payload = {
        "collocation_xi": [f"{v:.15g}" for v in collocation_xi],
        "boundary_xi": [f"{v:.15g}" for v in boundary_xi],
        "evaluation_xi": [f"{v:.15g}" for v in evaluation_xi],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_separated_grids(
    spec: BeamSpec,
    *,
    n_collocation: int = 64,
    n_evaluation: int = 100,
    collocation_strategy: str = "uniform_interior",
    evaluation_strategy: str = "midpoint_interior",
    seed: int = DEFAULT_GRID_SEED,
    min_separation_xi: float = DEFAULT_MIN_SEPARATION_XI,
) -> GridBundle:
    """Construct verified, strictly separated collocation, boundary, and eval grids.

    The length must lie in the numerical envelope, and the separation guarantees are
    re-verified on the PHYSICAL grids after the x = xi * L mapping: every point strictly
    inside (0, L), no duplicate physical points, and collocation/evaluation separation
    of at least half the observed xi separation times L (rounding margin).
    """
    span = spec.length_m
    if not is_within_numerical_envelope(span) or not span > 0.0:
        raise ValueError(
            f"spec.length_m must be finite, > 0 and within the numerical envelope "
            f"[{NUMERICAL_ENVELOPE_MIN:g}, {NUMERICAL_ENVELOPE_MAX:g}] m (got {span!r})."
        )

    collocation_xi, evaluation_xi = _generate_xi_grids(
        n_collocation=n_collocation,
        n_evaluation=n_evaluation,
        collocation_strategy=collocation_strategy,
        evaluation_strategy=evaluation_strategy,
        seed=seed,
    )

    observed_sep = assert_disjoint_grids(
        collocation_xi,
        evaluation_xi,
        min_separation_xi=min_separation_xi,
    )

    boundary_xi = (0.0, 1.0)
    collocation_x = tuple(xi * span for xi in collocation_xi)
    boundary_x = (0.0, span)
    evaluation_x = tuple(xi * span for xi in evaluation_xi)
    observed_sep_x = _verify_physical_grids(collocation_x, evaluation_x, span, observed_sep)
    fingerprint = _fingerprint_grids(collocation_xi, boundary_xi, evaluation_xi)

    return GridBundle(
        case_id=spec.case_id,
        length_m=span,
        collocation_strategy=collocation_strategy,
        evaluation_strategy=evaluation_strategy,
        seed=seed,
        collocation_xi=collocation_xi,
        boundary_xi=boundary_xi,
        evaluation_xi=evaluation_xi,
        collocation_x_m=collocation_x,
        boundary_x_m=boundary_x,
        evaluation_x_m=evaluation_x,
        min_separation_xi=observed_sep,
        sha256_fingerprint=fingerprint,
        min_separation_x_m=observed_sep_x,
    )


def _verify_physical_grids(
    collocation_x: tuple[float, ...],
    evaluation_x: tuple[float, ...],
    span: float,
    observed_sep_xi: float,
) -> float:
    """Re-check interior placement, uniqueness, and separation after mapping to [0, L]."""
    for label, points in (("collocation_x_m", collocation_x), ("evaluation_x_m", evaluation_x)):
        for idx, x in enumerate(points):
            if not (math.isfinite(x) and 0.0 < x < span):
                raise ValueError(f"{label}[{idx}] = {x!r} is not strictly inside (0, {span!r}).")
        if len(set(points)) != len(points):
            raise ValueError(f"{label} contains duplicate physical points after x = xi * L.")
    sep_x = min_grid_separation(collocation_x, evaluation_x)
    required = 0.5 * observed_sep_xi * span
    if not (sep_x > 0.0 and sep_x >= required):
        raise ValueError(
            f"Physical grids are not separated after mapping: min |x_c - x_e| = {sep_x!r} m "
            f"(required >= {required!r} m)."
        )
    return sep_x


def validate_grid_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a parsed grid configuration and prove its grids are disjoint.

    Requires exactly GRID_CONFIG_KEYS, integer counts/seed, known strategies, and a
    finite positive min_separation_xi; then generates the xi grids and asserts
    disjointness so a fixture cannot declare an overlapping or vacuous configuration.
    """
    if not isinstance(config, Mapping):
        raise ValueError("Grid configuration must be a JSON object.")
    keys = set(config)
    if keys != GRID_CONFIG_KEYS:
        raise ValueError(
            f"Grid configuration keys mismatch: missing={sorted(GRID_CONFIG_KEYS - keys)}, "
            f"unexpected={sorted(keys - GRID_CONFIG_KEYS)}."
        )
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer (got {seed!r}).")
    n_collocation = _require_count(config["n_collocation"], "n_collocation")
    n_evaluation = _require_count(config["n_evaluation"], "n_evaluation")
    min_separation_xi = _require_positive_tolerance(
        config["min_separation_xi"], "min_separation_xi"
    )
    collocation_strategy = config["collocation_strategy"]
    evaluation_strategy = config["evaluation_strategy"]
    collocation_xi, evaluation_xi = _generate_xi_grids(
        n_collocation=n_collocation,
        n_evaluation=n_evaluation,
        collocation_strategy=collocation_strategy,
        evaluation_strategy=evaluation_strategy,
        seed=seed,
    )
    assert_disjoint_grids(collocation_xi, evaluation_xi, min_separation_xi=min_separation_xi)
    return {
        "seed": seed,
        "n_collocation": n_collocation,
        "collocation_strategy": collocation_strategy,
        "n_evaluation": n_evaluation,
        "evaluation_strategy": evaluation_strategy,
        "min_separation_xi": min_separation_xi,
    }


def _generate_xi_grids(
    *,
    n_collocation: int,
    n_evaluation: int,
    collocation_strategy: str,
    evaluation_strategy: str,
    seed: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if collocation_strategy == "uniform_interior":
        collocation_xi = uniform_interior_xi(n_collocation)
    elif collocation_strategy == "chebyshev_interior":
        collocation_xi = chebyshev_interior_xi(n_collocation)
    elif collocation_strategy == "stratified_seeded":
        collocation_xi = stratified_seeded_interior_xi(n_collocation, seed=seed)
    else:
        raise ValueError(f"Unknown collocation_strategy: {collocation_strategy!r}.")

    if evaluation_strategy == "midpoint_interior":
        evaluation_xi = midpoint_evaluation_xi(n_evaluation)
    elif evaluation_strategy == "lobatto_interior":
        evaluation_xi = lobatto_interior_evaluation_xi(n_evaluation)
    elif evaluation_strategy == "chebyshev_interior":
        evaluation_xi = chebyshev_interior_xi(n_evaluation)
    else:
        raise ValueError(f"Unknown evaluation_strategy: {evaluation_strategy!r}.")
    return collocation_xi, evaluation_xi
