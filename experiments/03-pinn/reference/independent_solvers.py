"""Independent mathematical and numerical references for verifying the beam oracle.

None of the routines in this module call the closed-form polynomial formula
from `euler_bernoulli.py`. They provide three independent checks:
1. Navier Fourier sine-series eigenfunction expansion.
2. Coupled second-order finite-difference BVP solver (Thomas tridiagonal algorithm)
   solving M'' = -q and w'' = -M / (E*I) with Dirichlet BCs directly.
3. High-order finite-difference stencils (5-point central 4th derivative, O(h^2);
   5-point one-sided 2nd derivative, O(h^3) and exact up to degree 4) and Simpson
   quadrature for independent energy balance verification.

Spec-based solvers apply the same fail-closed admissibility contract as the oracle
(require_admissible_spec): blocked materials and numerically invalid specs raise.
Inside the numerical envelope no result can underflow; an exactly-nonzero value that
nevertheless evaluates below the smallest normal float64 raises instead of returning
a false zero.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Callable

from .euler_bernoulli import BeamSpec, require_admissible_spec
from .hypotheses import MIN_INTERIOR_QUERY_XI, DomainValidationError, is_resolvable_query


def _require_int_at_least(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r}).")
    return value


def _require_x_in_span(x_m: object, span: float) -> float:
    if (
        isinstance(x_m, bool)
        or not isinstance(x_m, (int, float))
        or not math.isfinite(x_m)
        or x_m < 0.0
        or x_m > span
    ):
        raise ValueError(f"x_m={x_m!r} must be finite and inside [0, {span}].")
    if not is_resolvable_query(x_m, span):
        raise ValueError(
            f"x_m={x_m!r} has x/L below {MIN_INTERIOR_QUERY_XI:g}; outside the numerical envelope."
        )
    return float(x_m)


def _require_resolved(value: float, name: str, *, nonzero: bool) -> float:
    """Reject non-finite results and false zeros (exact value nonzero, float64 underflow)."""
    if not math.isfinite(value) or (nonzero and abs(value) < sys.float_info.min):
        raise DomainValidationError(
            f"{name} evaluated to {value!r}; outside the float64 numerical reference envelope."
        )
    return value


def _require_finite_step(step: object) -> float:
    if (
        isinstance(step, bool)
        or not isinstance(step, (int, float))
        or not math.isfinite(step)
        or step <= 0.0
    ):
        raise ValueError(f"step must be finite and strictly positive (got {step!r}).")
    return float(step)


def _require_finite_point(x: object, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite real number (got {x!r}).")
    return float(x)


def _odd_sine_series(x_m: float, span: float, num_odd_terms: int, power: int) -> float:
    """sum_{k<N} sin(n*pi*x/L) / n^power over odd n = 2k + 1, phase-stable at supports.

    Odd modes are symmetric about midspan, sin(n*pi*(1 - xi)) = sin(n*pi*xi), so the
    phase uses the distance d = min(x, L - x) to the nearest support (REV13-R3-2).
    L - x is exact in float64 for x in [L/2, L] (Sterbenz), and d is formed before the
    division by L; rounding x/L near xi = 1 would otherwise inject a phase error of
    order n*pi*2^-53, comparable to the value itself. At x = 0 and x = L the sum is
    exactly zero. Remaining near-support error is the series truncation only.
    """
    distance = min(x_m, span - x_m)
    if distance == 0.0:
        return 0.0
    total = 0.0
    for k in range(num_odd_terms):
        n = 2 * k + 1
        total += math.sin(n * math.pi * distance / span) / (n**power)
    return total


@dataclass(frozen=True)
class FiniteDifferenceBVPResult:
    """Discrete solution from the coupled 2nd-order finite-difference BVP solver."""

    x_m: tuple[float, ...]
    moment_nm: tuple[float, ...]
    deflection_m: tuple[float, ...]
    step_m: float


def navier_fourier_deflection(
    spec: BeamSpec,
    x_m: float,
    *,
    num_odd_terms: int = 60,
    enforce_physical_regime: bool = True,
) -> float:
    """Independent Navier Fourier sine-series deflection for uniform load q.

    w(x) = (4 * q * L^4) / (pi^5 * E * I) * sum_{k=0}^{N-1} sin(n*pi*x/L) / n^5,
    where n = 2*k + 1. Returns exactly 0.0 at x = 0 and x = L; the sum is evaluated
    with the distance to the nearest support (see _odd_sine_series), so
    w(x) == w(L - x) bitwise for x in [L/2, L].
    """
    require_admissible_spec(spec, enforce_physical_regime=enforce_physical_regime)
    _require_int_at_least(num_odd_terms, "num_odd_terms", 1)
    span = spec.length_m
    x_m = _require_x_in_span(x_m, span)
    prefactor = (
        4.0 * spec.distributed_load_n_per_m * (span**4)
    ) / ((math.pi**5) * spec.flexural_rigidity_nm2)
    total = _odd_sine_series(x_m, span, num_odd_terms, 5)
    interior = spec.distributed_load_n_per_m != 0.0 and 0.0 < x_m < span
    _require_resolved(prefactor, "navier deflection prefactor", nonzero=spec.distributed_load_n_per_m != 0.0)
    if x_m == 0.0 or x_m == span:
        return 0.0
    return _require_resolved(prefactor * total, "navier_fourier_deflection", nonzero=interior)


def navier_fourier_curvature(
    spec: BeamSpec,
    x_m: float,
    *,
    num_odd_terms: int = 200,
    enforce_physical_regime: bool = True,
) -> float:
    """Independent Navier Fourier sine-series curvature w''(x).

    Same support handling as navier_fourier_deflection: exactly 0.0 at x = 0 and x = L,
    and phase computed from the distance to the nearest support.
    """
    require_admissible_spec(spec, enforce_physical_regime=enforce_physical_regime)
    _require_int_at_least(num_odd_terms, "num_odd_terms", 1)
    span = spec.length_m
    x_m = _require_x_in_span(x_m, span)
    prefactor = -(
        4.0 * spec.distributed_load_n_per_m * (span**2)
    ) / ((math.pi**3) * spec.flexural_rigidity_nm2)
    total = _odd_sine_series(x_m, span, num_odd_terms, 3)
    interior = spec.distributed_load_n_per_m != 0.0 and 0.0 < x_m < span
    _require_resolved(prefactor, "navier curvature prefactor", nonzero=spec.distributed_load_n_per_m != 0.0)
    if x_m == 0.0 or x_m == span:
        return 0.0
    return _require_resolved(prefactor * total, "navier_fourier_curvature", nonzero=interior)


def _solve_tridiagonal(
    lower: list[float],
    main: list[float],
    upper: list[float],
    rhs: list[float],
) -> list[float]:
    """Solve a tridiagonal linear system via the Thomas algorithm."""
    n = len(main)
    if n == 0:
        return []
    if len(rhs) != n or len(lower) != max(n - 1, 0) or len(upper) != max(n - 1, 0):
        raise ValueError("Inconsistent tridiagonal matrix dimensions.")

    c_prime = [0.0] * n
    d_prime = [0.0] * n

    denom = main[0]
    if denom == 0.0:
        raise ZeroDivisionError("Zero pivot encountered in tridiagonal solver.")
    c_prime[0] = (upper[0] / denom) if n > 1 else 0.0
    d_prime[0] = rhs[0] / denom

    for i in range(1, n):
        denom = main[i] - lower[i - 1] * c_prime[i - 1]
        if denom == 0.0:
            raise ZeroDivisionError("Zero pivot encountered in tridiagonal solver.")
        c_prime[i] = (upper[i] / denom) if i < n - 1 else 0.0
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    sol = [0.0] * n
    sol[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        sol[i] = d_prime[i] - c_prime[i] * sol[i + 1]
    return sol


def _solve_poisson_dirichlet_zero(
    rhs_interior: list[float],
    step_h: float,
) -> list[float]:
    """Solve u''(x) = f(x) on [0, L] with u(0) = u(L) = 0 using 2nd-order FD."""
    m = len(rhs_interior)
    if m == 0:
        return [0.0, 0.0]
    h2 = step_h * step_h
    lower = [-1.0] * (m - 1)
    main = [2.0] * m
    upper = [-1.0] * (m - 1)
    # (u_{i-1} - 2 u_i + u_{i+1}) / h^2 = f_i  =>  -u_{i-1} + 2 u_i - u_{i+1} = -h^2 f_i
    b = [-h2 * f_val for f_val in rhs_interior]
    u_interior = _solve_tridiagonal(lower, main, upper, b)
    return [0.0, *u_interior, 0.0]


def solve_bvp_finite_difference(
    spec: BeamSpec,
    *,
    num_intervals: int = 200,
    enforce_physical_regime: bool = True,
) -> FiniteDifferenceBVPResult:
    """Solve E*I*w'''' = q, w(0)=w(L)=w''(0)=w''(L)=0 via coupled 2nd-order FD.

    Step 1: M''(x) = -q,           M(0) = M(L) = 0
    Step 2: w''(x) = -M(x) / (EI), w(0) = w(L) = 0
    """
    require_admissible_spec(spec, enforce_physical_regime=enforce_physical_regime)
    _require_int_at_least(num_intervals, "num_intervals", 2)
    span = spec.length_m
    step_h = span / num_intervals
    # Endpoints are pinned to the exact domain [0, L] (REV13-R3-3): N * fl(L/N) can
    # round above (or below) L, which the oracle would then reject.
    x_nodes = (0.0, *(i * step_h for i in range(1, num_intervals)), span)
    if not all(a < b for a, b in zip(x_nodes, x_nodes[1:])):
        raise ValueError("Finite-difference nodes are not strictly increasing inside [0, L].")
    m = num_intervals - 1

    # Step 1: Bending moment M(x)
    moment_nodes = _solve_poisson_dirichlet_zero(
        [-spec.distributed_load_n_per_m] * m,
        step_h,
    )

    # Step 2: Transverse deflection w(x)
    ei = spec.flexural_rigidity_nm2
    curvature_interior = [-moment_nodes[i] / ei for i in range(1, num_intervals)]
    deflection_nodes = _solve_poisson_dirichlet_zero(curvature_interior, step_h)
    if not all(math.isfinite(v) for v in (*moment_nodes, *deflection_nodes)):
        raise ValueError("Finite-difference solution is non-finite (float64 overflow).")
    if spec.distributed_load_n_per_m != 0.0:
        # Interior M and w are exactly nonzero for q != 0: reject underflowed nodes.
        for label, nodes in (("moment", moment_nodes), ("deflection", deflection_nodes)):
            for i in range(1, num_intervals):
                _require_resolved(nodes[i], f"finite-difference {label}[{i}]", nonzero=True)

    return FiniteDifferenceBVPResult(
        x_m=x_nodes,
        moment_nm=tuple(moment_nodes),
        deflection_m=tuple(deflection_nodes),
        step_m=step_h,
    )


def finite_difference_fourth_derivative(
    fn: Callable[[float], float],
    x: float,
    step: float,
) -> float:
    """5-point central stencil [1, -4, 6, -4, 1] / h^4 for f''''(x).

    Truncation error (h^2 / 6) f^(6) = O(h^2); exact for polynomials up to degree 5.
    """
    x = _require_finite_point(x, "x")
    step = _require_finite_step(step)
    numerator = (
        fn(x - 2.0 * step)
        - 4.0 * fn(x - step)
        + 6.0 * fn(x)
        - 4.0 * fn(x + step)
        + fn(x + 2.0 * step)
    )
    return numerator / (step**4)


def finite_difference_second_derivative_left(
    fn: Callable[[float], float],
    x0: float,
    step: float,
) -> float:
    """5-point forward stencil [35, -104, 114, -56, 11] / (12 h^2) for f''(x0).

    Exact up to degree 4, but third-order accurate: truncation error O(h^3)
    (for f = x^5 at x0 = 0 the stencil returns 100 h^3 instead of 0).
    """
    x0 = _require_finite_point(x0, "x0")
    step = _require_finite_step(step)
    numerator = (
        35.0 * fn(x0)
        - 104.0 * fn(x0 + step)
        + 114.0 * fn(x0 + 2.0 * step)
        - 56.0 * fn(x0 + 3.0 * step)
        + 11.0 * fn(x0 + 4.0 * step)
    )
    return numerator / (12.0 * step * step)


def finite_difference_second_derivative_right(
    fn: Callable[[float], float],
    x_end: float,
    step: float,
) -> float:
    """5-point backward stencil [35, -104, 114, -56, 11] / (12 h^2) for f''(x_end).

    Exact up to degree 4, but third-order accurate: truncation error O(h^3).
    """
    x_end = _require_finite_point(x_end, "x_end")
    step = _require_finite_step(step)
    numerator = (
        35.0 * fn(x_end)
        - 104.0 * fn(x_end - step)
        + 114.0 * fn(x_end - 2.0 * step)
        - 56.0 * fn(x_end - 3.0 * step)
        + 11.0 * fn(x_end - 4.0 * step)
    )
    return numerator / (12.0 * step * step)


def simpson_integral(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    num_intervals: int = 200,
) -> float:
    """Composite Simpson's 1/3 rule over [a, b] (requires even num_intervals >= 2)."""
    _require_int_at_least(num_intervals, "num_intervals", 2)
    if num_intervals % 2 != 0:
        raise ValueError("num_intervals must be an even integer >= 2.")
    a = _require_finite_point(a, "a")
    b = _require_finite_point(b, "b")
    h = (b - a) / num_intervals
    total = fn(a) + fn(b)
    for i in range(1, num_intervals):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * fn(a + i * h)
    return total * h / 3.0
