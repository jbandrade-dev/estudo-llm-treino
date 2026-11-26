"""Regression tests for the second independent review REV13-R2 (Issue #13, head 9629d19).

Each test class pins one finding so it cannot silently return:
- R2-1: explicit float64 numerical envelope; no false zeros from intermediate overflow
  or underflow in the oracle, Navier series, or FD solver (checked against Fraction).
- R2-2: physical task identity (L, EI, q) is canonical: section declaration, b/h,
  material, signed zero, and E/I trades cannot hide a duplicate.
- R2-3: every metric ratio follows one overflow/underflow policy.
- R2-4: grid length envelope and re-verification of the physical grids.
- R2-5: fixture SI vocabulary, sign convention, and expectations re-derived in exact
  rational arithmetic (independent of the oracle).

Nothing here certifies any real beam or material.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
import json
import math
import sys
import tempfile
from pathlib import Path
import unittest

_PINN_DIR = Path(__file__).resolve().parents[2]
if str(_PINN_DIR) not in sys.path:
    sys.path.insert(0, str(_PINN_DIR))

from reference.euler_bernoulli import BeamSpec, EulerBernoulliOracle, validate_beam_spec
from reference.fixtures import (
    DEFAULT_FIXTURE_PATH,
    FIXTURE_SI_UNITS,
    exact_rational_expected_summaries,
    load_provisional_fixtures,
    physical_parameter_fingerprint,
    physically_equivalent,
)
from reference.grids import build_separated_grids
from reference.hypotheses import (
    NUMERICAL_ENVELOPE_MAX,
    NUMERICAL_ENVELOPE_MIN,
    DomainValidationError,
)
from reference.independent_solvers import (
    navier_fourier_curvature,
    navier_fourier_deflection,
    solve_bvp_finite_difference,
)
from reference.metrics import (
    boundary_violation_metrics,
    normalized_residual_norms,
    relative_l2_error,
)

TINY = sys.float_info.min


def _nominal(**overrides: object) -> BeamSpec:
    params: dict[str, object] = dict(
        length_m=2.0,
        youngs_modulus_pa=200.0e9,
        moment_of_inertia_m4=5.0e-6,
        distributed_load_n_per_m=1000.0,
        width_m=0.06,
        height_m=0.10,
        material_tag="isotropic_linear_elastic_steel_reference",
        case_id="rev13_r2_nominal",
    )
    params.update(overrides)
    return BeamSpec(**params)  # type: ignore[arg-type]


def _codes(spec: BeamSpec) -> set[str]:
    return {v.code for v in validate_beam_spec(spec).violations}


def _exact_ei(spec: BeamSpec) -> Fraction:
    return Fraction(spec.youngs_modulus_pa) * Fraction(spec.moment_of_inertia_m4)


def _is_normal_nonzero(value: float) -> bool:
    return math.isfinite(value) and abs(value) >= TINY


class TestR2_1NumericalEnvelope(unittest.TestCase):
    def test_reported_overflow_repro_is_blocked_everywhere(self) -> None:
        # EI = 7e305 is finite but 384*EI and pi^5*EI overflow; previously w_max -> 0.0.
        spec = BeamSpec(1.0, 7e305, 1.0, 1e150)
        self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(spec))
        for enforce in (True, False):
            with self.assertRaises(DomainValidationError):
                EulerBernoulliOracle(spec, enforce_physical_regime=enforce)
            with self.assertRaises(DomainValidationError):
                navier_fourier_deflection(spec, 0.5, enforce_physical_regime=enforce)
            with self.assertRaises(DomainValidationError):
                navier_fourier_curvature(spec, 0.5, enforce_physical_regime=enforce)
            with self.assertRaises(DomainValidationError):
                solve_bvp_finite_difference(spec, num_intervals=10, enforce_physical_regime=enforce)

    def test_each_parameter_just_outside_envelope_is_blocked(self) -> None:
        base = dict(
            length_m=1.0,
            youngs_modulus_pa=1.0,
            moment_of_inertia_m4=1.0,
            distributed_load_n_per_m=1.0,
        )
        for key in base:
            for bad in (NUMERICAL_ENVELOPE_MAX * 10.0, NUMERICAL_ENVELOPE_MIN / 10.0):
                values = dict(base)
                values[key] = bad if key != "distributed_load_n_per_m" else -bad
                spec = BeamSpec(**values)  # type: ignore[arg-type]
                self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(spec), msg=f"{key}={bad!r}")
        ei_out = BeamSpec(1.0, 1e20, 1e20, 1.0)  # E, I inside; EI = 1e40 outside
        self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(ei_out))
        for dim in ("width_m", "height_m"):
            spec = _nominal(section_type="generic_prismatic", **{dim: 1e-31})
            self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(spec), msg=dim)
        # Exact zero load (either sign) stays admissible.
        for q in (0.0, -0.0):
            self.assertTrue(validate_beam_spec(_nominal(distributed_load_n_per_m=q)).is_valid)

    def test_envelope_corners_are_coherent_nonzero_and_match_fraction(self) -> None:
        checked = 0
        for span in (NUMERICAL_ENVELOPE_MIN, NUMERICAL_ENVELOPE_MAX):
            for q in (NUMERICAL_ENVELOPE_MIN, -NUMERICAL_ENVELOPE_MIN, NUMERICAL_ENVELOPE_MAX, -NUMERICAL_ENVELOPE_MAX):
                for e_val, i_val in ((1e-30, 1e30), (1e30, 1e-30), (1.0, 1e-30), (1.0, 1e30)):
                    spec = BeamSpec(span, e_val, i_val, q, case_id="corner")
                    report = validate_beam_spec(spec)
                    self.assertEqual(report.hard_violations, (), msg=(span, q, e_val, i_val))
                    oracle = EulerBernoulliOracle(spec, enforce_physical_regime=False)
                    ei = _exact_ei(spec)
                    fq, fl = Fraction(q), Fraction(span)
                    exact_mid = 5 * fq * fl**4 / (384 * ei)
                    exact_quarter = 57 * fq * fl**4 / (6144 * ei)
                    exact_energy = fq * fq * fl**5 / (240 * ei)
                    mid = oracle.deflection(0.5 * span)
                    w_max = oracle.max_deflection_m()
                    for value in (mid, w_max, oracle.strain_energy_j(), oracle.curvature(0.5 * span)):
                        self.assertTrue(_is_normal_nonzero(value), msg=(span, q, e_val, value))
                    self.assertTrue(math.isclose(mid, w_max, rel_tol=1e-14))
                    self.assertTrue(math.isclose(w_max, float(exact_mid), rel_tol=1e-13))
                    self.assertTrue(
                        math.isclose(oracle.deflection(0.25 * span), float(exact_quarter), rel_tol=1e-13)
                    )
                    self.assertTrue(math.isclose(oracle.strain_energy_j(), float(exact_energy), rel_tol=1e-13))
                    navier = navier_fourier_deflection(spec, 0.5 * span, enforce_physical_regime=False)
                    self.assertTrue(math.isclose(navier, float(exact_mid), rel_tol=1e-8), msg=navier)
                    # Coupled FD (N = 10): w_h(L/2) = w(L/2) + q h^2 L^2 / (96 EI) exactly.
                    fd = solve_bvp_finite_difference(spec, num_intervals=10, enforce_physical_regime=False)
                    h = fl / 10
                    exact_fd_mid = exact_mid + fq * h * h * fl * fl / (96 * ei)
                    self.assertTrue(math.isclose(fd.deflection_m[5], float(exact_fd_mid), rel_tol=1e-10))
                    checked += 1
        self.assertEqual(checked, 32)

    def test_tiny_interior_query_raises_instead_of_false_zero(self) -> None:
        spec = _nominal()
        oracle = EulerBernoulliOracle(spec)
        for x in (5e-324, 1e-300, 1e-200):
            with self.assertRaises(DomainValidationError, msg=x):
                oracle.deflection(x)
            with self.assertRaises(DomainValidationError, msg=x):
                oracle.evaluate_at(x)
            with self.assertRaises(ValueError, msg=x):
                navier_fourier_deflection(spec, x)
        self.assertEqual(oracle.deflection(0.0), 0.0)
        self.assertEqual(oracle.deflection(-0.0), 0.0)
        self.assertTrue(_is_normal_nonzero(oracle.deflection(1e-90)))

    def test_nominal_reference_values_preserved(self) -> None:
        oracle = EulerBernoulliOracle(_nominal())
        self.assertTrue(math.isclose(oracle.max_deflection_m(), 0.00020833333333333335, rel_tol=1e-15))
        self.assertTrue(math.isclose(oracle.strain_energy_j(), 0.13333333333333333, rel_tol=1e-15))
        report = validate_beam_spec(_nominal())
        self.assertTrue(report.is_valid)
        self.assertTrue(
            math.isclose(report.diagnostics["max_deflection_to_span_ratio"], 0.00020833333333333335 / 2.0, rel_tol=1e-14)
        )
        self.assertTrue(math.isclose(report.diagnostics["max_slope_abs_rad"], 1.0 / 3000.0, rel_tol=1e-14))


class TestR2_2PhysicalTaskIdentity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.payload = json.loads(DEFAULT_FIXTURE_PATH.read_text(encoding="utf-8"))

    def _assert_duplicate_rejected(self, clone: dict) -> None:
        self.payload["valid_cases"].append(clone)
        path = Path(self._tmp.name) / "dup_fixture.json"
        path.write_text(json.dumps(self.payload), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_provisional_fixtures(path)
        self.assertIn("identical physical parameters", str(ctx.exception))

    def test_explicit_rectangular_copy_rejected(self) -> None:
        first = self.payload["valid_cases"][0]
        self._assert_duplicate_rejected(
            dict(first, case_id="dup_rect", split="ood_parametric", section_type="rectangular")
        )

    def test_generic_prismatic_copy_rejected(self) -> None:
        first = self.payload["valid_cases"][0]
        self._assert_duplicate_rejected(
            dict(first, case_id="dup_generic", split="ood_parametric", section_type="generic_prismatic")
        )

    def test_signed_zero_load_copy_rejected(self) -> None:
        zero = next(c for c in self.payload["valid_cases"] if c["distributed_load_n_per_m"] == 0.0)
        self._assert_duplicate_rejected(
            dict(zero, case_id="dup_neg_zero", split="ood_parametric", distributed_load_n_per_m=-0.0)
        )

    def test_same_flexural_rigidity_trade_rejected(self) -> None:
        long_span = next(c for c in self.payload["valid_cases"] if c["width_m"] is None)
        self._assert_duplicate_rejected(
            dict(
                long_span,
                case_id="dup_ei_trade",
                split="in_domain",
                youngs_modulus_pa=2.0 * long_span["youngs_modulus_pa"],
                moment_of_inertia_m4=0.5 * long_span["moment_of_inertia_m4"],
            )
        )

    def test_different_envelope_dimensions_copy_rejected(self) -> None:
        first = self.payload["valid_cases"][0]
        self._assert_duplicate_rejected(
            dict(first, case_id="dup_height", split="edge_case", width_m=None, height_m=0.15)
        )

    def test_fingerprint_ignores_non_determining_attributes(self) -> None:
        base = physical_parameter_fingerprint(_nominal())
        for variant in (
            _nominal(section_type="rectangular"),
            _nominal(section_type="generic_prismatic"),
            _nominal(width_m=None, height_m=None),
            _nominal(material_tag="isotropic_linear_elastic_reference", case_id="x", notes="y"),
            _nominal(youngs_modulus_pa=400.0e9, moment_of_inertia_m4=2.5e-6, width_m=None),
        ):
            self.assertEqual(physical_parameter_fingerprint(variant), base)
        self.assertEqual(
            physical_parameter_fingerprint(_nominal(distributed_load_n_per_m=0.0)),
            physical_parameter_fingerprint(_nominal(distributed_load_n_per_m=-0.0)),
        )
        self.assertNotEqual(physical_parameter_fingerprint(_nominal(distributed_load_n_per_m=1001.0)), base)

    def test_equivalence_tolerance_is_explicit(self) -> None:
        self.assertTrue(physically_equivalent(_nominal(), _nominal(distributed_load_n_per_m=1000.0 * (1 + 1e-14))))
        self.assertFalse(physically_equivalent(_nominal(), _nominal(distributed_load_n_per_m=1000.0 * (1 + 1e-9))))
        self.assertTrue(
            physically_equivalent(_nominal(distributed_load_n_per_m=0.0), _nominal(distributed_load_n_per_m=-0.0))
        )


class TestR2_3MetricRatioPolicy(unittest.TestCase):
    def test_residual_underflow_is_rejected_not_zero(self) -> None:
        with self.assertRaises(ValueError):
            normalized_residual_norms([1e-200], 1e200)  # ratio 1e-400
        with self.assertRaises(ValueError):
            normalized_residual_norms([1e-300], 1e10)  # subnormal ratio 1e-310
        with self.assertRaises(ValueError):
            normalized_residual_norms([1.0], True)  # type: ignore[arg-type]
        exact = normalized_residual_norms([0.0, -0.0], 5.0)
        self.assertEqual((exact.rms_l2, exact.linf), (0.0, 0.0))
        scaled = normalized_residual_norms([3.0, -4.0], 2.0)
        self.assertTrue(math.isclose(scaled.rms_l2, 2.5 / math.sqrt(2.0), rel_tol=1e-15))
        self.assertEqual(scaled.linf, 2.0)

    def test_relative_l2_subnormal_ratio_rejected(self) -> None:
        with self.assertRaises(ValueError):
            relative_l2_error([1e300, 1e-15], [1e300, 0.0])  # 1e-315

    def test_boundary_metrics_overflow_and_invalid_scales_rejected(self) -> None:
        oracle = EulerBernoulliOracle(_nominal())
        with self.assertRaises(ValueError):
            boundary_violation_metrics(
                w_left_m=1e308, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=oracle.scales
            )
        with self.assertRaises(ValueError):
            boundary_violation_metrics(
                w_left_m=0.0, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=1e308, scales=oracle.scales
            )
        for bad in (math.nan, math.inf, -1.0, 1e-320):
            scales = dataclasses.replace(oracle.scales, deflection_scale_m=bad)
            with self.assertRaises(ValueError, msg=bad):
                boundary_violation_metrics(
                    w_left_m=0.0, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=scales
                )
        with self.assertRaises(TypeError):
            boundary_violation_metrics(
                w_left_m=0.0, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=None  # type: ignore[arg-type]
            )
        zero_load = EulerBernoulliOracle(_nominal(distributed_load_n_per_m=0.0))
        metrics = boundary_violation_metrics(
            w_left_m=1e-9, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=zero_load.scales
        )
        self.assertIsNone(metrics.deflection_max_normalized)
        self.assertIsNone(metrics.curvature_max_normalized)
        finite = boundary_violation_metrics(
            w_left_m=0.016e-6, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=oracle.scales
        )
        self.assertTrue(math.isclose(finite.deflection_max_normalized, 1e-6, rel_tol=1e-12))


class TestR2_4PhysicalGrids(unittest.TestCase):
    def test_lengths_outside_envelope_rejected(self) -> None:
        for span in (5e-324, 1e-31, 1e31, 0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError, msg=span):
                build_separated_grids(BeamSpec(span, 1.0, 1.0, 0.0))

    def test_physical_grids_verified_after_mapping(self) -> None:
        reference = build_separated_grids(_nominal())
        self.assertTrue(math.isclose(reference.min_separation_x_m, 2.0 / 2600.0, rel_tol=1e-9))
        for span in (NUMERICAL_ENVELOPE_MIN, 2.0, NUMERICAL_ENVELOPE_MAX):
            bundle = build_separated_grids(BeamSpec(span, 1.0, 1.0, 0.0))
            self.assertEqual(bundle.sha256_fingerprint, reference.sha256_fingerprint)
            for points in (bundle.collocation_x_m, bundle.evaluation_x_m):
                self.assertTrue(all(0.0 < x < span for x in points), msg=span)
                self.assertEqual(len(set(points)), len(points))
            self.assertEqual(set(bundle.collocation_x_m) & set(bundle.evaluation_x_m), set())
            self.assertGreaterEqual(bundle.min_separation_x_m, 0.5 * bundle.min_separation_xi * span)
            self.assertTrue(_is_normal_nonzero(bundle.min_separation_x_m))


class TestR2_5FixtureSIAndExpectations(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.text = DEFAULT_FIXTURE_PATH.read_text(encoding="utf-8")

    def _assert_rejected(self, mutate) -> None:  # type: ignore[no-untyped-def]
        payload = json.loads(self.text)
        mutate(payload)
        path = Path(self._tmp.name) / "si_fixture.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_provisional_fixtures(path)

    def test_non_si_units_and_sign_convention_rejected(self) -> None:
        for mutate in (
            lambda p: p["units"].__setitem__("length", "mm"),
            lambda p: p["units"].__setitem__("distributed_load", "kg"),
            lambda p: p["units"].__setitem__("extra", "m"),
            lambda p: p["units"].pop("strain_energy"),
            lambda p: p.__setitem__("units", []),
            lambda p: p.__setitem__("sign_convention", "positive load upward"),
        ):
            self._assert_rejected(mutate)
        self.assertEqual(load_provisional_fixtures().metadata["units"], dict(FIXTURE_SI_UNITS))

    def test_tampered_expectations_rejected(self) -> None:
        nominal_zero = lambda p: p["valid_cases"][0]["expected"].__setitem__("max_deflection_m", 0.0)  # noqa: E731
        flipped = lambda p: p["valid_cases"][0]["expected"].__setitem__(  # noqa: E731
            "midspan_curvature_inv_m", 0.0005
        )
        perturbed = lambda p: p["valid_cases"][1]["expected"].__setitem__(  # noqa: E731
            "strain_energy_j", 0.025111607142857144 * (1 + 1e-6)
        )
        abs_scale = lambda p: p["valid_cases"][2]["expected"].__setitem__(  # noqa: E731
            "deflection_scale_m", -0.006095238095238095
        )

        def zero_load_nonzero(p: dict) -> None:
            zero = next(c for c in p["valid_cases"] if c["distributed_load_n_per_m"] == 0.0)
            zero["expected"]["strain_energy_j"] = 1e-20

        for mutate in (nominal_zero, flipped, perturbed, abs_scale, zero_load_nonzero):
            self._assert_rejected(mutate)

    def test_original_expectations_agree_with_exact_rationals(self) -> None:
        bundle = load_provisional_fixtures()
        for case in bundle.valid_cases:
            exact = exact_rational_expected_summaries(case.spec)
            self.assertEqual(set(exact), set(case.expected))
            for key, value in exact.items():
                self.assertTrue(
                    math.isclose(case.expected[key], float(value), rel_tol=1e-12, abs_tol=0.0)
                    or (value == 0 and case.expected[key] == 0.0),
                    msg=(case.spec.case_id, key),
                )
        nominal = bundle.valid_cases[0]
        exact = exact_rational_expected_summaries(nominal.spec)
        # Hand-derived: 5 q L^4 / (384 EI) = 5 * 1000 * 16 / (384 * 1e6) = 1 / 4800 m.
        self.assertTrue(math.isclose(float(exact["max_deflection_m"]), 1.0 / 4800.0, rel_tol=1e-15))
        self.assertTrue(math.isclose(float(exact["strain_energy_j"]), 2.0 / 15.0, rel_tol=1e-15))
        self.assertEqual(exact["support_reaction_n"], Fraction(1000))


if __name__ == "__main__":
    unittest.main()
