"""Independent tests for units, boundary conditions, symmetry, and scaling laws.

Covers Issue #13 requirements:
- SI unit conversions and dimensional homogeneity (length-unit change invariance).
- Boundary conditions w(0)=w(L)=0 and w''(0)=w''(L)=0 verified analytically and
  independently via 5-point one-sided finite-difference stencils.
- Spatial symmetry and antisymmetry around midspan x = L/2, positivity, and
  load sign reversal.
- Scaling laws in q, E, I, L, superposition, and universal collapse onto the
  dimensionless curve w_hat(xi).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

_PINN_DIR = Path(__file__).resolve().parents[2]
if str(_PINN_DIR) not in sys.path:
    sys.path.insert(0, str(_PINN_DIR))

from reference.euler_bernoulli import (
    BeamSpec,
    EulerBernoulliOracle,
    dimensionless_curvature,
    dimensionless_deflection,
    dimensionless_fourth_derivative,
    dimensionless_ode_residual,
    dimensionless_slope,
    dimensionless_third_derivative,
    gpa_to_pa,
    kn_per_m_to_n_per_m,
    m_to_mm,
    mm_to_m,
    mpa_to_pa,
    rectangular_inertia_m4,
)
from reference.independent_solvers import (
    finite_difference_second_derivative_left,
    finite_difference_second_derivative_right,
)


class TestUnitsBoundarySymmetryScaling(unittest.TestCase):
    """Verify physical invariants: SI units, BCs, symmetry, and scaling."""

    def setUp(self) -> None:
        self.spec = BeamSpec.from_rectangular_section(
            length_m=2.0,
            width_m=0.06,
            height_m=0.10,
            youngs_modulus_pa=200.0e9,
            distributed_load_n_per_m=1000.0,
            material_tag="isotropic_linear_elastic_steel_reference",
            case_id="invariants_steel_2m",
        )
        self.oracle = EulerBernoulliOracle(self.spec)

    # --- Units & dimensional analysis ---

    def test_si_unit_converters_and_rectangular_inertia(self) -> None:
        """Unit conversion helpers produce exact SI values and rectangular I = b*h^3/12."""
        self.assertAlmostEqual(mm_to_m(2000.0), 2.0, places=15)
        self.assertAlmostEqual(m_to_mm(0.00020833333333333335), 0.20833333333333334, places=15)
        self.assertAlmostEqual(gpa_to_pa(200.0), 200.0e9, places=3)
        self.assertAlmostEqual(mpa_to_pa(70000.0), 70.0e9, places=3)
        self.assertAlmostEqual(kn_per_m_to_n_per_m(1.5), 1500.0, places=12)

        inertia = rectangular_inertia_m4(mm_to_m(60.0), mm_to_m(100.0))
        self.assertTrue(math.isclose(inertia, 5.0e-6, rel_tol=1e-14))

        spec_from_mm = BeamSpec.from_rectangular_section(
            length_m=mm_to_m(2000.0),
            width_m=mm_to_m(60.0),
            height_m=mm_to_m(100.0),
            youngs_modulus_pa=gpa_to_pa(200.0),
            distributed_load_n_per_m=kn_per_m_to_n_per_m(1.0),
            case_id="converted_from_mm_gpa_kn",
        )
        oracle_from_mm = EulerBernoulliOracle(spec_from_mm)
        self.assertTrue(
            math.isclose(
                oracle_from_mm.max_deflection_m(),
                self.oracle.max_deflection_m(),
                rel_tol=1e-14,
            )
        )

    def test_dimensional_homogeneity_under_length_unit_rescaling(self) -> None:
        """Changing length unit by factor alpha scales w -> alpha*w, leaves slope invariant."""
        alpha = 1000.0  # e.g., meters -> millimeters while keeping force fixed in N
        rescaled_spec = BeamSpec(
            length_m=self.spec.length_m * alpha,
            youngs_modulus_pa=self.spec.youngs_modulus_pa / (alpha**2),  # N / L^2
            moment_of_inertia_m4=self.spec.moment_of_inertia_m4 * (alpha**4),  # L^4
            distributed_load_n_per_m=self.spec.distributed_load_n_per_m / alpha,  # N / L
            width_m=self.spec.width_m * alpha if self.spec.width_m is not None else None,
            height_m=self.spec.height_m * alpha if self.spec.height_m is not None else None,
            material_tag=self.spec.material_tag,
            case_id="length_unit_rescaled",
        )
        rescaled_oracle = EulerBernoulliOracle(rescaled_spec)

        for xi in (0.0, 0.2, 0.5, 0.75, 1.0):
            ev_base = self.oracle.evaluate_at(xi * self.spec.length_m)
            ev_scaled = rescaled_oracle.evaluate_at(xi * rescaled_spec.length_m)
            self.assertTrue(
                math.isclose(ev_scaled.deflection_m, alpha * ev_base.deflection_m, rel_tol=1e-13, abs_tol=1e-15)
            )
            self.assertTrue(
                math.isclose(ev_scaled.slope_rad, ev_base.slope_rad, rel_tol=1e-13, abs_tol=1e-15)
            )
            self.assertTrue(
                math.isclose(ev_scaled.curvature_inv_m, ev_base.curvature_inv_m / alpha, rel_tol=1e-13, abs_tol=1e-15)
            )
            self.assertTrue(
                math.isclose(ev_scaled.bending_moment_nm, alpha * ev_base.bending_moment_nm, rel_tol=1e-13, abs_tol=1e-15)
            )
            self.assertTrue(
                math.isclose(ev_scaled.shear_force_n, ev_base.shear_force_n, rel_tol=1e-13, abs_tol=1e-15)
            )

    # --- Boundary conditions ---

    def test_boundary_conditions_analytical_and_independent_one_sided_fd(self) -> None:
        """Verify w(0)=w(L)=0 and w''(0)=w''(L)=0 both analytically and via 5-pt FD."""
        span = self.spec.length_m
        ev_left = self.oracle.evaluate_at(0.0)
        ev_right = self.oracle.evaluate_at(span)

        # Exact analytical BCs
        self.assertEqual(ev_left.deflection_m, 0.0)
        self.assertEqual(ev_right.deflection_m, 0.0)
        self.assertEqual(ev_left.curvature_inv_m, 0.0)
        self.assertEqual(ev_right.curvature_inv_m, 0.0)
        self.assertEqual(ev_left.bending_moment_nm, 0.0)
        self.assertEqual(ev_right.bending_moment_nm, 0.0)

        # Independent one-sided 5-point finite-difference verification of w''(0) = w''(L) = 0
        step = 0.05 * span
        w2_left_fd = finite_difference_second_derivative_left(self.oracle.deflection, 0.0, step)
        w2_right_fd = finite_difference_second_derivative_right(self.oracle.deflection, span, step)
        k_scale = self.oracle.scales.curvature_scale_inv_m
        self.assertLess(abs(w2_left_fd) / k_scale, 1e-11)
        self.assertLess(abs(w2_right_fd) / k_scale, 1e-11)

        # Global vertical equilibrium: R_left + R_right = V(0) - V(L) = q * L
        r_left, r_right = self.oracle.support_reactions_n()
        total_load = self.spec.distributed_load_n_per_m * span
        self.assertAlmostEqual(ev_left.shear_force_n, r_left, places=12)
        self.assertAlmostEqual(ev_right.shear_force_n, -r_right, places=12)
        self.assertAlmostEqual(ev_left.shear_force_n - ev_right.shear_force_n, total_load, places=12)

        # Midspan extremum conditions
        ev_mid = self.oracle.evaluate_at(0.5 * span)
        self.assertEqual(ev_mid.slope_rad, 0.0)
        self.assertEqual(ev_mid.shear_force_n, 0.0)
        self.assertTrue(math.isclose(ev_mid.deflection_m, self.oracle.max_deflection_m(), rel_tol=1e-15))
        self.assertTrue(math.isclose(ev_mid.bending_moment_nm, self.oracle.max_bending_moment_nm(), rel_tol=1e-15))

    # --- Symmetry, monotonicity, and sign reversal ---

    def test_spatial_symmetry_and_antisymmetry_around_midspan(self) -> None:
        """w, w'', M, w'''' are even around L/2; w', w''', V are odd around L/2."""
        span = self.spec.length_m
        for frac in (0.0, 0.05, 0.13, 0.25, 0.37, 0.49):
            left = self.oracle.evaluate_at(frac * span)
            right = self.oracle.evaluate_at((1.0 - frac) * span)

            self.assertTrue(math.isclose(left.deflection_m, right.deflection_m, rel_tol=1e-14, abs_tol=1e-18))
            self.assertTrue(math.isclose(left.curvature_inv_m, right.curvature_inv_m, rel_tol=1e-14, abs_tol=1e-18))
            self.assertTrue(math.isclose(left.bending_moment_nm, right.bending_moment_nm, rel_tol=1e-14, abs_tol=1e-15))
            self.assertTrue(math.isclose(left.fourth_derivative_inv_m3, right.fourth_derivative_inv_m3, rel_tol=1e-14))

            self.assertTrue(math.isclose(left.slope_rad, -right.slope_rad, rel_tol=1e-14, abs_tol=1e-18))
            self.assertTrue(math.isclose(left.third_derivative_inv_m2, -right.third_derivative_inv_m2, rel_tol=1e-14, abs_tol=1e-18))
            self.assertTrue(math.isclose(left.shear_force_n, -right.shear_force_n, rel_tol=1e-14, abs_tol=1e-15))

    def test_positivity_monotonicity_and_load_sign_reversal(self) -> None:
        """For q > 0, w > 0 on (0, L), increases to L/2, decreases to L; -q negates response."""
        span = self.spec.length_m
        n = 40
        ws = [self.oracle.deflection(span * i / n) for i in range(n + 1)]
        for i in range(1, n):
            self.assertGreater(ws[i], 0.0)
        for i in range(n // 2):
            self.assertLess(ws[i], ws[i + 1])
        for i in range(n // 2, n):
            self.assertGreater(ws[i], ws[i + 1])

        neg_spec = BeamSpec(
            length_m=self.spec.length_m,
            youngs_modulus_pa=self.spec.youngs_modulus_pa,
            moment_of_inertia_m4=self.spec.moment_of_inertia_m4,
            distributed_load_n_per_m=-self.spec.distributed_load_n_per_m,
            width_m=self.spec.width_m,
            height_m=self.spec.height_m,
            material_tag=self.spec.material_tag,
            case_id="reversed_load",
        )
        neg_oracle = EulerBernoulliOracle(neg_spec)
        for xi in (0.1, 0.25, 0.5, 0.8):
            x = xi * span
            ev_pos = self.oracle.evaluate_at(x)
            ev_neg = neg_oracle.evaluate_at(x)
            self.assertAlmostEqual(ev_neg.deflection_m, -ev_pos.deflection_m, places=15)
            self.assertAlmostEqual(ev_neg.slope_rad, -ev_pos.slope_rad, places=15)
            self.assertAlmostEqual(ev_neg.bending_moment_nm, -ev_pos.bending_moment_nm, places=12)
            self.assertAlmostEqual(ev_neg.shear_force_n, -ev_pos.shear_force_n, places=12)

    # --- Scaling, superposition, and nondimensional collapse ---

    def test_scaling_laws_in_q_e_i_and_l(self) -> None:
        """Verify w ~ q^1 * E^-1 * I^-1 * L^4 and matching derivative/force exponents."""
        c_q = 3.0
        c_e = 1.5
        c_i = 2.0
        c_l = 2.0

        scaled_q = EulerBernoulliOracle(
            BeamSpec(
                length_m=self.spec.length_m,
                youngs_modulus_pa=self.spec.youngs_modulus_pa,
                moment_of_inertia_m4=self.spec.moment_of_inertia_m4,
                distributed_load_n_per_m=c_q * self.spec.distributed_load_n_per_m,
                height_m=self.spec.height_m,
            )
        )
        scaled_ei = EulerBernoulliOracle(
            BeamSpec(
                length_m=self.spec.length_m,
                youngs_modulus_pa=c_e * self.spec.youngs_modulus_pa,
                moment_of_inertia_m4=c_i * self.spec.moment_of_inertia_m4,
                distributed_load_n_per_m=self.spec.distributed_load_n_per_m,
                height_m=self.spec.height_m,
            )
        )
        scaled_l = EulerBernoulliOracle(
            BeamSpec(
                length_m=c_l * self.spec.length_m,
                youngs_modulus_pa=self.spec.youngs_modulus_pa,
                moment_of_inertia_m4=self.spec.moment_of_inertia_m4,
                distributed_load_n_per_m=self.spec.distributed_load_n_per_m,
                height_m=self.spec.height_m,
            )
        )

        for xi in (0.2, 0.5, 0.7):
            ev0 = self.oracle.evaluate_at(xi * self.spec.length_m)
            ev_q = scaled_q.evaluate_at(xi * self.spec.length_m)
            ev_ei = scaled_ei.evaluate_at(xi * self.spec.length_m)
            ev_l = scaled_l.evaluate_at(xi * c_l * self.spec.length_m)

            self.assertTrue(math.isclose(ev_q.deflection_m, c_q * ev0.deflection_m, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_ei.deflection_m, ev0.deflection_m / (c_e * c_i), rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.deflection_m, (c_l**4) * ev0.deflection_m, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.slope_rad, (c_l**3) * ev0.slope_rad, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.curvature_inv_m, (c_l**2) * ev0.curvature_inv_m, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.third_derivative_inv_m2, c_l * ev0.third_derivative_inv_m2, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.fourth_derivative_inv_m3, ev0.fourth_derivative_inv_m3, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.bending_moment_nm, (c_l**2) * ev0.bending_moment_nm, rel_tol=1e-14))
            self.assertTrue(math.isclose(ev_l.shear_force_n, c_l * ev0.shear_force_n, rel_tol=1e-14))

    def test_superposition_and_universal_nondimensional_collapse(self) -> None:
        """Linear superposition in q holds and distinct physical beams collapse to w_hat(xi)."""
        q1 = 400.0
        q2 = 600.0
        o1 = EulerBernoulliOracle(
            BeamSpec(
                length_m=self.spec.length_m,
                youngs_modulus_pa=self.spec.youngs_modulus_pa,
                moment_of_inertia_m4=self.spec.moment_of_inertia_m4,
                distributed_load_n_per_m=q1,
                height_m=self.spec.height_m,
            )
        )
        o2 = EulerBernoulliOracle(
            BeamSpec(
                length_m=self.spec.length_m,
                youngs_modulus_pa=self.spec.youngs_modulus_pa,
                moment_of_inertia_m4=self.spec.moment_of_inertia_m4,
                distributed_load_n_per_m=q2,
                height_m=self.spec.height_m,
            )
        )
        for xi in (0.15, 0.5, 0.85):
            x = xi * self.spec.length_m
            self.assertTrue(
                math.isclose(
                    self.oracle.deflection(x),
                    o1.deflection(x) + o2.deflection(x),
                    rel_tol=1e-14,
                )
            )

        # Universal collapse onto w_hat(xi) across very different physical beams
        long_beam = EulerBernoulliOracle(
            BeamSpec(
                length_m=6.0,
                youngs_modulus_pa=200.0e9,
                moment_of_inertia_m4=8.0e-5,
                distributed_load_n_per_m=5000.0,
                height_m=0.30,
            )
        )
        for xi in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            w_hat = dimensionless_deflection(xi)
            w1_hat = dimensionless_slope(xi)
            w2_hat = dimensionless_curvature(xi)
            w3_hat = dimensionless_third_derivative(xi)
            w4_hat = dimensionless_fourth_derivative(xi)
            self.assertEqual(dimensionless_ode_residual(xi), 0.0)

            for oracle in (self.oracle, long_beam):
                ev = oracle.evaluate_at(oracle.from_dimensionless_x(xi))
                w0 = oracle.scales.signed_deflection_scale_m
                span = oracle.spec.length_m
                self.assertTrue(math.isclose(ev.deflection_m, w0 * w_hat, rel_tol=1e-14, abs_tol=1e-18))
                self.assertTrue(math.isclose(ev.slope_rad, (w0 / span) * w1_hat, rel_tol=1e-14, abs_tol=1e-18))
                self.assertTrue(math.isclose(ev.curvature_inv_m, (w0 / (span**2)) * w2_hat, rel_tol=1e-14, abs_tol=1e-18))
                self.assertTrue(math.isclose(ev.third_derivative_inv_m2, (w0 / (span**3)) * w3_hat, rel_tol=1e-14, abs_tol=1e-18))
                self.assertTrue(math.isclose(ev.fourth_derivative_inv_m3, (w0 / (span**4)) * w4_hat, rel_tol=1e-14, abs_tol=1e-18))


if __name__ == "__main__":
    unittest.main()
