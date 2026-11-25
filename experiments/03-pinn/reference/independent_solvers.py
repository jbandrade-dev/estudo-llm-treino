"""Independent mathematical and numerical references for verifying the beam oracle.

None of the routines in this module call the closed-form polynomial formula
from `euler_bernoulli.py`. They provide three independent checks:
1. Navier Fourier sine-series eigenfunction expansion.
2. Coupled second-order finite-difference BVP solver (Thomas tridiagonal algorithm)
   solving M'' = -q and w'' = -M / (E*I) with Dirichlet BCs directly.
3. High-order finite-difference stencils (5-point central 4th derivative,
   5-point 4th-order one-sided 2nd derivative) and Simpson quadrature for
   independent energy balance verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from .euler_bernoulli import BeamSpec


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
) -> float:
    """Independent Navier Fourier sine-series deflection for uniform load q.

    w(x) = (4 * q * L^4) / (pi^5 * E * I) * sum_{k=0}^{N-1} sin(n*pi*x/L) / n^5,
    where n = 2*k + 1.
    """
    if num_odd_terms < 1:
        raise ValueError("num_odd_terms must be >= 1.")
    span = spec.length_m
    if x_m < 0.0 or x_m > span:
        raise ValueError(f"x_m={x_m!r} outside [0, {span}].")
    prefactor = (
        4.0 * spec.distributed_load_n_per_m * (span**4)
    ) / ((math.pi**5) * spec.flexural_rigidity_nm2)
    total = 0.0
    for k in range(num_odd_terms):
        n = 2 * k + 1
        total += math.sin(n * math.pi * x_m / span) / (n**5)
    return prefactor * total


def navier_fourier_curvature(
    spec: BeamSpec,
    x_m: float,
    *,
    num_odd_terms: int = 200,
) -> float:
    """Independent Navier Fourier sine-series curvature w''(x)."""
    if num_odd_terms < 1:
        raise ValueError("num_odd_terms must be >= 1.")
    span = spec.length_m
    if x_m < 0.0 or x_m > span:
        raise ValueError(f"x_m={x_m!r} outside [0, {span}].")
    prefactor = -(
        4.0 * spec.distributed_load_n_per_m * (span**2)
    ) / ((math.pi**3) * spec.flexural_rigidity_nm2)
    total = 0.0
    for k in range(num_odd_terms):
        n = 2 * k + 1
        total += math.sin(n * math.pi * x_m / span) / (n**3)
    return prefactor * total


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
) -> FiniteDifferenceBVPResult:
    """Solve E*I*w'''' = q, w(0)=w(L)=w''(0)=w''(L)=0 via coupled 2nd-order FD.

    Step 1: M''(x) = -q,           M(0) = M(L) = 0
    Step 2: w''(x) = -M(x) / (EI), w(0) = w(L) = 0
    """
    if num_intervals < 2:
        raise ValueError("num_intervals must be >= 2.")
    span = spec.length_m
    step_h = span / num_intervals
    x_nodes = tuple(i * step_h for i in range(num_intervals + 1))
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
    """5-point central stencil for f''''(x) (exact for polynomials up to degree 5)."""
    if step <= 0.0:
        raise ValueError("step must be strictly positive.")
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
    """5-point forward 4th-order stencil for f''(x0) (exact up to degree 4)."""
    if step <= 0.0:
        raise ValueError("step must be strictly positive.")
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
    """5-point backward 4th-order stencil for f''(x_end) (exact up to degree 4)."""
    if step <= 0.0:
        raise ValueError("step must be strictly positive.")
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
    if num_intervals < 2 or num_intervals % 2 != 0:
        raise ValueError("num_intervals must be an even integer >= 2.")
    h = (b - a) / num_intervals
    total = fn(a) + fn(b)
    for i in range(1, num_intervals):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * fn(a + i * h)
    return total * h / 3.0
