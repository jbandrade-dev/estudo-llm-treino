"""Tests for separated grids, physical hypotheses, provisional fixtures, and metrics.

Covers Issue #13 requirements:
- Strict separation between collocation, boundary, and evaluation grids.
- Explicit physical hypothesis declarations and blocking of unreliable cases
  (MDF/particleboard, deep beams, large deflections, non-positive/non-finite
  parameters, out-of-domain spatial queries).
- Verification of all provisional valid and blocked fixtures in
  data/provisional_beam_cases.json and non-interoperable / non-certification flags.
- Pure-stdlib reference metric calculations and edge-case error handling.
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
    dimensionless_deflection,
    validate_beam_spec,
)
from reference.fixtures import compute_file_sha256, load_provisional_fixtures
from reference.grids import (
    assert_disjoint_grids,
    build_separated_grids,
    chebyshev_interior_xi,
    midpoint_evaluation_xi,
    uniform_interior_xi,
)
from reference.hypotheses import (
    PHYSICAL_HYPOTHESES,
    SCOPE_DISCLAIMERS,
    DomainValidationError,
    find_blocked_material_match,
)
from reference.metrics import (
    boundary_violation_metrics,
    max_absolute_error,
    max_deflection_relative_error,
    normalized_residual_norms,
    relative_l2_error,
)


class TestGridsHypothesesFixturesMetrics(unittest.TestCase):
    """Verify separated grids, hypothesis guards, provisional fixtures, and metrics."""

    def setUp(self) -> None:
        self.bundle = load_provisional_fixtures()
        self.nominal_spec = self.bundle.valid_cases[0].spec

    # --- Collocation vs evaluation grid separation ---

    def test_default_grids_are_strictly_disjoint_and_deterministic(self) -> None:
        """Collocation and evaluation grids are strictly interior, disjoint, and reproducible."""
        cfg = self.bundle.default_grids
        g1 = build_separated_grids(
            self.nominal_spec,
            n_collocation=int(cfg["n_collocation"]),
            n_evaluation=int(cfg["n_evaluation"]),
            collocation_strategy=str(cfg["collocation_strategy"]),
            evaluation_strategy=str(cfg["evaluation_strategy"]),
            seed=int(cfg["seed"]),
            min_separation_xi=float(cfg["min_separation_xi"]),
        )
        g2 = build_separated_grids(
            self.nominal_spec,
            n_collocation=int(cfg["n_collocation"]),
            n_evaluation=int(cfg["n_evaluation"]),
            collocation_strategy=str(cfg["collocation_strategy"]),
            evaluation_strategy=str(cfg["evaluation_strategy"]),
            seed=int(cfg["seed"]),
            min_separation_xi=float(cfg["min_separation_xi"]),
        )

        self.assertEqual(g1.sha256_fingerprint, g2.sha256_fingerprint)
        self.assertEqual(len(g1.sha256_fingerprint), 64)
        self.assertEqual(g1.boundary_xi, (0.0, 1.0))
        self.assertEqual(g1.boundary_x_m, (0.0, self.nominal_spec.length_m))
        self.assertGreaterEqual(g1.min_separation_xi, float(cfg["min_separation_xi"]))

        # Strictly interior checks
        self.assertTrue(all(0.0 < xi < 1.0 for xi in g1.collocation_xi))
        self.assertTrue(all(0.0 < xi < 1.0 for xi in g1.evaluation_xi))
        self.assertEqual(set(g1.collocation_xi).intersection(set(g1.evaluation_xi)), set())
        self.assertEqual(set(g1.collocation_xi).intersection({0.0, 1.0}), set())

    def test_multiple_grid_strategies_and_overlap_rejection(self) -> None:
        """Chebyshev/stratified collocation + lobatto eval work; overlapping grids raise."""
        g_cheb = build_separated_grids(
            self.nominal_spec,
            n_collocation=32,
            n_evaluation=45,
            collocation_strategy="chebyshev_interior",
            evaluation_strategy="lobatto_interior",
        )
        self.assertGreater(g_cheb.min_separation_xi, 1e-6)

        g_strat = build_separated_grids(
            self.nominal_spec,
            n_collocation=40,
            n_evaluation=73,
            collocation_strategy="stratified_seeded",
            evaluation_strategy="midpoint_interior",
            seed=3407,
        )
        self.assertGreater(g_strat.min_separation_xi, 1e-6)

        # Overlapping collocation & evaluation grids MUST be rejected
        colloc = uniform_interior_xi(9)  # includes 0.5
        eval_overlapping = midpoint_evaluation_xi(9)  # also includes 0.5!
        with self.assertRaises(ValueError):
            assert_disjoint_grids(colloc, eval_overlapping)

        # Boundary point leaked into collocation MUST be rejected
        with self.assertRaises(ValueError):
            assert_disjoint_grids((0.0, 0.25, 0.75), chebyshev_interior_xi(10))

    # --- Physical hypotheses & blocked cases ---

    def test_hypotheses_and_disclaimers_are_explicitly_declared(self) -> None:
        """All 6 Euler-Bernoulli hypotheses and non-MDF/non-certification flags exist."""
        ids = {h.hypothesis_id for h in PHYSICAL_HYPOTHESES}
        self.assertEqual(ids, {"EB-H1", "EB-H2", "EB-H3", "EB-H4", "EB-H5", "EB-H6"})
        self.assertEqual(SCOPE_DISCLAIMERS["schema_status"], "PROVISIONAL_LOCAL_ONLY")
        self.assertFalse(SCOPE_DISCLAIMERS["interoperable_manifest"])
        self.assertFalse(SCOPE_DISCLAIMERS["mdf_applicable"])
        self.assertFalse(SCOPE_DISCLAIMERS["structural_certification"])
        self.assertFalse(SCOPE_DISCLAIMERS["fabrication_authorized"])

    def test_mdf_and_wood_composites_are_always_blocked(self) -> None:
        """MDF, aglomerado, particleboard, plywood, and wood variants are blocked."""
        for tag in (
            "mdf",
            "MDF_18mm",
            "raw-particleboard",
            "aglomerado_moveleiro",
            "compensado",
            "wood_composite",
        ):
            self.assertIsNotNone(find_blocked_material_match(tag), msg=f"Failed to block {tag}")
            spec = BeamSpec.from_rectangular_section(
                length_m=1.2,
                width_m=0.30,
                height_m=0.02,
                youngs_modulus_pa=3.0e9,
                distributed_load_n_per_m=10.0,
                material_tag=tag,
                case_id=f"blocked_{tag}",
            )
            report = validate_beam_spec(spec)
            self.assertEqual(report.status, "BLOCKED")
            self.assertIn(
                "UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP",
                {v.code for v in report.violations},
            )
            with self.assertRaises(DomainValidationError):
                EulerBernoulliOracle(spec)

    def test_spatial_and_parameter_out_of_domain_queries_blocked(self) -> None:
        """Coordinates outside [0, L] or [0, 1] and NaN/Inf inputs raise DomainValidationError."""
        oracle = EulerBernoulliOracle(self.nominal_spec)
        with self.assertRaises(DomainValidationError):
            oracle.deflection(-1e-9)
        with self.assertRaises(DomainValidationError):
            oracle.deflection(self.nominal_spec.length_m + 1e-9)
        with self.assertRaises(DomainValidationError):
            dimensionless_deflection(-0.01)
        with self.assertRaises(DomainValidationError):
            dimensionless_deflection(1.01)

        nan_spec = BeamSpec(
            length_m=float("nan"),
            youngs_modulus_pa=200.0e9,
            moment_of_inertia_m4=5.0e-6,
            distributed_load_n_per_m=1000.0,
        )
        self.assertEqual(validate_beam_spec(nan_spec).status, "BLOCKED")
        with self.assertRaises(DomainValidationError):
            EulerBernoulliOracle(nan_spec)

    # --- Provisional fixture verification ---

    def test_provisional_fixture_metadata_and_sha256(self) -> None:
        """Fixture bundle carries provisional flags and consistent SHA-256."""
        self.assertEqual(self.bundle.sha256, compute_file_sha256())
        self.assertEqual(len(self.bundle.sha256), 64)
        self.assertEqual(self.bundle.metadata["schema_status"], "PROVISIONAL_LOCAL_ONLY")
        self.assertFalse(self.bundle.metadata["interoperable_manifest"])
        self.assertFalse(self.bundle.metadata["mdf_applicable"])
        self.assertFalse(self.bundle.metadata["structural_certification"])
        self.assertFalse(self.bundle.metadata["fabrication_authorized"])

    def test_all_valid_provisional_fixtures_match_oracle(self) -> None:
        """Every valid fixture case passes regime checks and matches expected analytical values."""
        self.assertGreaterEqual(len(self.bundle.valid_cases), 5)
        splits = {case.split for case in self.bundle.valid_cases}
        self.assertTrue({"in_domain", "ood_parametric", "edge_case"}.issubset(splits))

        for case in self.bundle.valid_cases:
            report = validate_beam_spec(case.spec)
            self.assertTrue(report.is_valid, msg=f"{case.spec.case_id} unexpectedly blocked: {report.violations}")
            oracle = EulerBernoulliOracle(case.spec)
            exp = case.expected
            span = case.spec.length_m

            self.assertTrue(
                math.isclose(oracle.scales.deflection_scale_m, exp["deflection_scale_m"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.max_deflection_m(), exp["max_deflection_m"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.deflection(0.25 * span), exp["quarter_span_deflection_m"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.end_slope_rad(), exp["end_slope_rad"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.max_bending_moment_nm(), exp["max_bending_moment_nm"], rel_tol=1e-12, abs_tol=1e-12),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.support_reactions_n()[0], exp["support_reaction_n"], rel_tol=1e-12, abs_tol=1e-12),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.curvature(0.5 * span), exp["midspan_curvature_inv_m"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )
            self.assertTrue(
                math.isclose(oracle.strain_energy_j(), exp["strain_energy_j"], rel_tol=1e-12, abs_tol=1e-15),
                msg=case.spec.case_id,
            )

    def test_all_blocked_provisional_fixtures_are_rejected_with_expected_codes(self) -> None:
        """Every blocked negative fixture is rejected with all expected violation codes."""
        self.assertGreaterEqual(len(self.bundle.blocked_cases), 4)
        for case in self.bundle.blocked_cases:
            report = validate_beam_spec(case.spec)
            self.assertEqual(report.status, "BLOCKED", msg=case.spec.case_id)
            observed_codes = {v.code for v in report.violations}
            for expected_code in case.expected_violation_codes:
                self.assertIn(expected_code, observed_codes, msg=case.spec.case_id)
            with self.assertRaises(DomainValidationError):
                EulerBernoulliOracle(case.spec)

    # --- Metrics ---

    def test_reference_metrics_exact_and_perturbed_cases(self) -> None:
        """Metrics return 0 for exact oracle, accurate values for 1% perturbation, and guard q=0."""
        oracle = EulerBernoulliOracle(self.nominal_spec)
        grids = build_separated_grids(self.nominal_spec)
        evals = oracle.evaluate_grid(grids.evaluation_x_m)
        w_ref = [ev.deflection_m for ev in evals]
        residuals = [ev.ode_residual_n_per_m for ev in evals]

        # Exact match
        self.assertEqual(relative_l2_error(w_ref, w_ref), 0.0)
        self.assertEqual(max_absolute_error(w_ref, w_ref), 0.0)
        self.assertEqual(max_deflection_relative_error(w_ref, w_ref), 0.0)

        res_norms = normalized_residual_norms(residuals, self.nominal_spec.distributed_load_n_per_m)
        self.assertLessEqual(res_norms.rms_l2, 1e-15)
        self.assertLessEqual(res_norms.linf, 1e-15)

        bc_metrics = boundary_violation_metrics(
            w_left_m=oracle.deflection(0.0),
            w_right_m=oracle.deflection(self.nominal_spec.length_m),
            w2_left_inv_m=oracle.curvature(0.0),
            w2_right_inv_m=oracle.curvature(self.nominal_spec.length_m),
            scales=oracle.scales,
        )
        self.assertEqual(bc_metrics.deflection_left_abs_m, 0.0)
        self.assertEqual(bc_metrics.deflection_right_abs_m, 0.0)
        self.assertEqual(bc_metrics.curvature_left_abs_inv_m, 0.0)
        self.assertEqual(bc_metrics.curvature_right_abs_inv_m, 0.0)
        self.assertEqual(bc_metrics.deflection_max_normalized, 0.0)
        self.assertEqual(bc_metrics.curvature_max_normalized, 0.0)

        # Uniform 1% scaling perturbation -> exact 0.01 relative L2 and peak error
        w_perturbed = [1.01 * w for w in w_ref]
        self.assertAlmostEqual(relative_l2_error(w_perturbed, w_ref), 0.01, places=12)
        self.assertAlmostEqual(max_deflection_relative_error(w_perturbed, w_ref), 0.01, places=12)

        # Zero reference / zero load edge-case guards
        with self.assertRaises(ValueError):
            relative_l2_error([0.0, 0.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            normalized_residual_norms([0.0, 0.0], 0.0)


if __name__ == "__main__":
    unittest.main()
