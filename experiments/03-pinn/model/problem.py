"""Dimensionless problem, normalisation and NumPy metrics for 03B (issue #14).

Everything here is NumPy/stdlib only, so CI (no torch) can recompute every
number in the committed report from the stored weights. The analytical oracle
and the metrics of #13 (experiments/03-pinn/reference/) stay the reference;
nothing in this module redefines them.

Problem (simply supported Euler-Bernoulli beam, uniform load, SI):
    E I w''''(x) = q,  w(0) = w(L) = w''(0) = w''(L) = 0
Dimensionless form (#13): xi = x / L, w_hat = w / (q L^4 / EI):
    w_hat''''(xi) = 1,  w_hat(0) = w_hat(1) = w_hat''(0) = w_hat''(1) = 0
Output normalisation used by every network here:
    v(xi) = w_hat(xi) / W_HAT_PEAK,  W_HAT_PEAK = 5/384  (so max v = 1)
so the normalised ODE residual (E I w'''' - q) / |q| equals
    W_HAT_PEAK * v''''(xi) - 1      (for q > 0).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from reference.euler_bernoulli import BeamSpec, dimensionless_curvature, dimensionless_deflection

from .taylor_mlp import Params, model_derivatives

W_HAT_PEAK = 5.0 / 384.0
# |w_hat''| peaks at xi = 1/2 with value 1/8; in v units that is 9.6.
V_CURVATURE_PEAK = (1.0 / 8.0) / W_HAT_PEAK

VARIANTS = ("pinn_penalty", "pinn_hard_bc", "supervised_mlp")
HARD_BC_VARIANTS = frozenset({"pinn_hard_bc"})

# Didactic gate proposed by docs/ENGMATH_RESEARCH_ROADMAP.md section 03.
GATE_REL_L2 = 0.01

# Evaluation grids: the #13 fixture default (100 midpoints, the report's
# eval.xi) plus a denser grid clustered near the supports. Both are overrides
# of the #13 default grid config (64 uniform interior collocation points) and
# are rebuilt with reference.grids.build_separated_grids, which asserts
# disjointness from collocation.
EVAL_GRIDS = {
    "eval_midpoint_100": {"n_evaluation": 100, "evaluation_strategy": "midpoint_interior"},
    "eval_lobatto_257": {"n_evaluation": 257, "evaluation_strategy": "lobatto_interior"},
}
PRIMARY_EVAL = "eval_midpoint_100"

# Unit beam used only to build the dimensionless grids (L = 1 m).
UNIT_SPEC = BeamSpec(
    length_m=1.0,
    youngs_modulus_pa=1.0,
    moment_of_inertia_m4=1.0,
    distributed_load_n_per_m=1.0e-6,
    case_id="dimensionless_unit_grid",
)


def target_v(xi: Sequence[float]) -> np.ndarray:
    """Analytical v = w_hat / W_HAT_PEAK from the #13 oracle (point by point)."""
    return np.array([dimensionless_deflection(float(x)) for x in xi]) / W_HAT_PEAK


def target_v2(xi: Sequence[float]) -> np.ndarray:
    return np.array([dimensionless_curvature(float(x)) for x in xi]) / W_HAT_PEAK


def normalized_residual(v4: np.ndarray) -> np.ndarray:
    """(E I w'''' - q)/|q| for q > 0, from v''''."""
    return W_HAT_PEAK * np.asarray(v4, dtype=np.float64) - 1.0


def loss_components(params: Params, xi_col: Sequence[float], *, variant: str) -> dict[str, float]:
    """Training-loss components recomputed in NumPy on the collocation points.

    residual: mean((W_HAT_PEAK v'''' - 1)^2); bc: mean of the four squared
    normalised boundary terms; data: mean((v - v_ref)^2). Every component is
    reported for every variant (monitoring), even those not optimised.
    """
    hard = variant in HARD_BC_VARIANTS
    d = model_derivatives(params, xi_col, hard_bc=hard)
    res = normalized_residual(d[4])
    b = model_derivatives(params, [0.0, 1.0], hard_bc=hard)
    bc_terms = np.array([b[0][0], b[0][1], b[2][0] / V_CURVATURE_PEAK, b[2][1] / V_CURVATURE_PEAK])
    return {
        "residual": float(np.mean(res**2)),
        "bc": float(np.mean(bc_terms**2)),
        "data": float(np.mean((d[0] - target_v(xi_col)) ** 2)),
    }
