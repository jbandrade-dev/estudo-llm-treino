"""Independent reference verification tests for the Euler-Bernoulli beam oracle.

Verifies the analytical oracle against:
1. Navier Fourier sine-series eigenfunction solution (deflection and curvature).
2. Independent coupled 2nd-order finite-difference BVP solver (Thomas algorithm),
   including exact O(h^2) grid-refinement convergence order.
3. High-order 5-point central finite-difference 4th-derivative check of E*I*w'''' = q.
4. Strain energy vs external work balance via composite Simpson quadrature.
5. Exact equivalence between expanded Roadmap polynomial and factored form.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

_PINN_DIR = Path(__file__).resolve().parents[2]
if str(_PINN_DIR) not in sys.path:
    sys.path.insert(0, str(_PINN_DIR))

from reference.euler_bernoulli import BeamSpec, EulerBernoulliOracle
from reference.independent_solvers import (
    finite_difference_fourth_derivative,
    navier_fourier_curvature,
    navier_fourier_deflection,
    simpson_integral,
    solve_bvp_finite_difference,
)
from reference.metrics import max_absolute_error, relative_l2_error


class TestIndependentReferenceVerification(unittest.TestCase):
    """Cross-check analytical oracle against independent mathematical/numerical solvers."""

    def setUp(self) -> None:
        self.spec = BeamSpec.from_rectangular_section(
            length_m=2.0,
            width_m=0.06,
            height_m=0.10,
            youngs_modulus_pa=200.0e9,
            distributed_load_n_per_m=1000.0,
            material_tag="isotropic_linear_elastic_steel_reference",
            case_id="ref_steel_2m",
        )
        self.oracle = EulerBernoulliOracle(self.spec)

    def test_expanded_roadmap_formula_matches_factored_form(self) -> None:
        """Factored boundary-exact form matches Roadmap q*x*(L^3 - 2*L*x^2 + x^3)/(24*E*I)."""
        span = self.spec.length_m
        w_max = abs(self.oracle.max_deflection_m())
        for i in range(101):
            x = span * (i / 100.0)
            w_factored = self.oracle.deflection(x)
            w_expanded = self.oracle.deflection_expanded_form(x)
            self.assertLessEqual(abs(w_factored - w_expanded), 1e-15 * w_max)

    def test_navier_fourier_series_matches_analytical_deflection(self) -> None:
        """Independent Fourier sine series agrees with analytical w(x) across [0, L]."""
        span = self.spec.length_m
        w_max = abs(self.oracle.max_deflection_m())
        xs = [span * (i / 40.0) for i in range(41)]
        w_oracle = [self.oracle.deflection(x) for x in xs]
        w_navier = [navier_fourier_deflection(self.spec, x, num_odd_terms=60) for x in xs]

        rel_l2 = relative_l2_error(w_navier, w_oracle)
        max_abs = max_absolute_error(w_navier, w_oracle)
        self.assertLess(rel_l2, 1e-9)
        self.assertLess(max_abs / w_max, 1e-9)

    def test_navier_fourier_series_matches_analytical_curvature(self) -> None:
        """Independent Fourier sine series agrees with analytical curvature w''(x)."""
        span = self.spec.length_m
        kappa_mid = abs(self.oracle.curvature(0.5 * span))
        xs = [span * (i / 20.0) for i in range(1, 20)]
        k_oracle = [self.oracle.curvature(x) for x in xs]
        k_navier = [navier_fourier_curvature(self.spec, x, num_odd_terms=250) for x in xs]

        max_abs = max_absolute_error(k_navier, k_oracle)
        self.assertLess(max_abs / kappa_mid, 1e-5)

    def test_independent_fd_bvp_solver_matches_moment_and_deflection(self) -> None:
        """Coupled 2nd-order FD BVP solver reproduces M(x) and w(x) with O(h^2) convergence."""
        res_100 = solve_bvp_finite_difference(self.spec, num_intervals=100)
        res_200 = solve_bvp_finite_difference(self.spec, num_intervals=200)
        res_400 = solve_bvp_finite_difference(self.spec, num_intervals=400)

        # Bending moment M(x) is quadratic -> 2nd-order FD is exact to machine precision.
        m_ref_200 = [self.oracle.bending_moment(x) for x in res_200.x_m]
        m_err_200 = max_absolute_error(res_200.moment_nm, m_ref_200)
        self.assertLess(m_err_200 / self.oracle.max_bending_moment_nm(), 1e-11)

        # Deflection w(x) converges at exact second order O(h^2).
        w_ref_100 = [self.oracle.deflection(x) for x in res_100.x_m]
        w_ref_200 = [self.oracle.deflection(x) for x in res_200.x_m]
        w_ref_400 = [self.oracle.deflection(x) for x in res_400.x_m]

        err_100 = max_absolute_error(res_100.deflection_m, w_ref_100)
        err_200 = max_absolute_error(res_200.deflection_m, w_ref_200)
        err_400 = max_absolute_error(res_400.deflection_m, w_ref_400)

        self.assertLess(relative_l2_error(res_200.deflection_m, w_ref_200), 5e-5)
        self.assertLess(relative_l2_error(res_400.deflection_m, w_ref_400), 1.5e-5)

        ratio_1 = err_100 / err_200
        ratio_2 = err_200 / err_400
        self.assertAlmostEqual(ratio_1, 4.0, delta=0.01)
        self.assertAlmostEqual(ratio_2, 4.0, delta=0.01)

    def test_fourth_derivative_finite_difference_satisfies_governing_ode(self) -> None:
        """5-point central FD of w(x) independently satisfies E*I*w''''(x) = q."""
        span = self.spec.length_m
        step = 0.05 * span
        ei = self.spec.flexural_rigidity_nm2
        q = self.spec.distributed_load_n_per_m

        for frac in (0.15, 0.25, 0.4, 0.5, 0.6, 0.75, 0.85):
            x = frac * span
            d4w_fd = finite_difference_fourth_derivative(self.oracle.deflection, x, step)
            residual = ei * d4w_fd - q
            self.assertLess(abs(residual) / abs(q), 1e-8)

    def test_strain_energy_equals_external_work_by_quadrature(self) -> None:
        """Elastic strain energy U = 0.5*int(EI*(w'')^2) equals external work 0.5*int(q*w)."""
        span = self.spec.length_m
        ei = self.spec.flexural_rigidity_nm2
        q = self.spec.distributed_load_n_per_m

        strain_energy_num = simpson_integral(
            lambda x: 0.5 * ei * (self.oracle.curvature(x) ** 2),
            0.0,
            span,
            num_intervals=200,
        )
        external_work_num = simpson_integral(
            lambda x: 0.5 * q * self.oracle.deflection(x),
            0.0,
            span,
            num_intervals=200,
        )
        closed_form = self.oracle.strain_energy_j()

        self.assertTrue(math.isclose(strain_energy_num, closed_form, rel_tol=1e-7))
        self.assertTrue(math.isclose(external_work_num, closed_form, rel_tol=1e-7))
        self.assertTrue(math.isclose(strain_energy_num, external_work_num, rel_tol=1e-7))


if __name__ == "__main__":
    unittest.main()
