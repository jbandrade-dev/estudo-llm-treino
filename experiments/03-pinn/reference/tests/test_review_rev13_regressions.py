"""Regression tests for independent review REV13 (Issue #13, head 1a3db6c).

Each test class pins one blocker so it cannot silently return:
- B1: material blocking is fail-closed (allowlist), not bypassable, and applies to
  the independent solvers too.
- B2: grid separation tolerance must be finite and > 0; coincident points rejected.
- B3: relative L2 uses a scaled norm (no false zero from overflow/underflow).
- B4: numerical domain (EI, derived scales, thresholds, x) and section geometry
  are fail-closed; regime checks are labeled heuristic.
- B5: the fixture loader rejects cross-split duplication, IDs, splits, and
  non-strict JSON.
Plus the surviving ode_residual mutant and the one-sided stencil order (O(h^3)).

Nothing here certifies any real beam or material.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
import unittest

_PINN_DIR = Path(__file__).resolve().parents[2]
if str(_PINN_DIR) not in sys.path:
    sys.path.insert(0, str(_PINN_DIR))

from reference.euler_bernoulli import (
    BeamSpec,
    EulerBernoulliOracle,
    require_admissible_spec,
    validate_beam_spec,
)
from reference.fixtures import (
    DEFAULT_FIXTURE_PATH,
    FIXTURE_SPLITS,
    load_provisional_fixtures,
)
from reference.grids import (
    assert_disjoint_grids,
    build_separated_grids,
    validate_grid_config,
)
from reference.hypotheses import (
    ALLOWED_MATERIAL_TAGS,
    SCOPE_DISCLAIMERS,
    DomainValidationError,
    find_blocked_material_match,
)
from reference.independent_solvers import (
    finite_difference_fourth_derivative,
    finite_difference_second_derivative_left,
    finite_difference_second_derivative_right,
    navier_fourier_curvature,
    navier_fourier_deflection,
    solve_bvp_finite_difference,
)
from reference.metrics import (
    max_deflection_relative_error,
    normalized_residual_norms,
    peak_magnitude_relative_error,
    relative_l2_error,
)


def _nominal(**overrides: object) -> BeamSpec:
    params: dict[str, object] = dict(
        length_m=2.0,
        youngs_modulus_pa=200.0e9,
        moment_of_inertia_m4=5.0e-6,
        distributed_load_n_per_m=1000.0,
        width_m=0.06,
        height_m=0.10,
        material_tag="isotropic_linear_elastic_steel_reference",
        case_id="rev13_nominal",
    )
    params.update(overrides)
    return BeamSpec(**params)  # type: ignore[arg-type]


def _codes(spec: BeamSpec, **kwargs: float) -> set[str]:
    return {v.code for v in validate_beam_spec(spec, **kwargs).violations}


class TestB1MaterialFailClosed(unittest.TestCase):
    ALIASES_DENYLISTED = (
        "MDF18mm",
        "medium density fiberboard",
        "carbon_fiber_composite",
        "laminated_composite",
        "Plywood-Birch",
        "glulam_beam",
    )
    NOT_ALLOWLISTED = (
        "",
        "   ",
        "unknown",
        "isotropic_nonlinear",
        "steel",
        "Isotropic_Linear_Elastic_Reference",
        " isotropic_linear_elastic_reference",
    )

    def test_aliases_and_composites_are_blocked_by_denylist(self) -> None:
        for tag in self.ALIASES_DENYLISTED:
            self.assertIsNotNone(find_blocked_material_match(tag), msg=tag)
            self.assertIn("UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP", _codes(_nominal(material_tag=tag)), msg=tag)

    def test_unknown_empty_and_non_exact_tags_fail_closed(self) -> None:
        for tag in self.NOT_ALLOWLISTED:
            report = validate_beam_spec(_nominal(material_tag=tag))
            self.assertEqual(report.status, "BLOCKED", msg=repr(tag))
            self.assertTrue(
                {"UNSUPPORTED_MATERIAL_NOT_ALLOWLISTED", "UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP"}
                & {v.code for v in report.violations},
                msg=repr(tag),
            )
        for bad in (None, 5, b"isotropic_linear_elastic_reference"):
            self.assertIn("UNSUPPORTED_MATERIAL_NOT_ALLOWLISTED", _codes(_nominal(material_tag=bad)))

    def test_allowlisted_tags_are_not_denylisted_and_nominal_is_valid(self) -> None:
        for tag in ALLOWED_MATERIAL_TAGS:
            self.assertIsNone(find_blocked_material_match(tag), msg=tag)
            self.assertTrue(validate_beam_spec(_nominal(material_tag=tag)).is_valid, msg=tag)

    def test_enforce_physical_regime_false_cannot_bypass_material_or_parameters(self) -> None:
        for spec in (
            _nominal(material_tag="MDF"),
            _nominal(material_tag="MDF18mm"),
            _nominal(material_tag="unknown"),
            _nominal(length_m=-1.0),
        ):
            with self.assertRaises(DomainValidationError, msg=spec.material_tag):
                EulerBernoulliOracle(spec, enforce_physical_regime=False)

    def test_enforce_physical_regime_false_relaxes_only_regime_heuristics(self) -> None:
        deep = BeamSpec.from_rectangular_section(
            length_m=0.4,
            width_m=0.05,
            height_m=0.10,
            youngs_modulus_pa=200.0e9,
            distributed_load_n_per_m=1000.0,
            material_tag="isotropic_linear_elastic_steel_reference",
            case_id="deep_math_only",
        )
        with self.assertRaises(DomainValidationError):
            EulerBernoulliOracle(deep)
        oracle = EulerBernoulliOracle(deep, enforce_physical_regime=False)
        self.assertFalse(oracle.regime_enforced)
        self.assertEqual(oracle.validity_report.status, "BLOCKED")
        self.assertEqual(oracle.validity_report.hard_violations, ())

    def test_independent_solvers_enforce_same_contract(self) -> None:
        mdf = _nominal(material_tag="MDF")
        for enforce in (True, False):
            with self.assertRaises(DomainValidationError):
                navier_fourier_deflection(mdf, 1.0, enforce_physical_regime=enforce)
            with self.assertRaises(DomainValidationError):
                navier_fourier_curvature(mdf, 1.0, enforce_physical_regime=enforce)
            with self.assertRaises(DomainValidationError):
                solve_bvp_finite_difference(mdf, num_intervals=10, enforce_physical_regime=enforce)
        with self.assertRaises(TypeError):
            require_admissible_spec("not a spec")  # type: ignore[arg-type]


class TestB2GridTolerance(unittest.TestCase):
    def test_non_finite_or_non_positive_tolerance_rejected(self) -> None:
        for tol in (float("nan"), float("inf"), -float("inf"), 0.0, -1e-6, True, "1e-6", None):
            with self.assertRaises(ValueError, msg=repr(tol)):
                assert_disjoint_grids([0.5], [0.25], min_separation_xi=tol)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=repr(tol)):
                build_separated_grids(_nominal(), min_separation_xi=tol)  # type: ignore[arg-type]

    def test_coincident_points_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assert_disjoint_grids([0.5], [0.5])
        with self.assertRaises(ValueError):
            assert_disjoint_grids([0.25, 0.5], [0.5, 0.75], min_separation_xi=1e-300)

    def test_default_grid_separation_and_fingerprint_are_pinned(self) -> None:
        # k/65 vs (2j+1)/200: |200k - 65(2j+1)| is odd*5 >= 5, so min sep = 5/13000 = 1/2600.
        bundle = build_separated_grids(_nominal())
        self.assertTrue(math.isclose(bundle.min_separation_xi, 1.0 / 2600.0, rel_tol=1e-9))
        self.assertEqual(
            bundle.sha256_fingerprint,
            "00029a02302c15317b99c5c50073ff43b44ee6d42bafd57cd1589a5f0a80d57d",
        )

    def test_grid_config_validation(self) -> None:
        good = {
            "seed": 3407,
            "n_collocation": 64,
            "collocation_strategy": "uniform_interior",
            "n_evaluation": 100,
            "evaluation_strategy": "midpoint_interior",
            "min_separation_xi": 1e-6,
        }
        self.assertEqual(validate_grid_config(good)["min_separation_xi"], 1e-6)
        for key, bad in (
            ("min_separation_xi", float("nan")),
            ("min_separation_xi", 0.0),
            ("min_separation_xi", True),
            ("n_collocation", 0),
            ("n_collocation", 64.0),
            ("seed", "3407"),
            ("collocation_strategy", "random"),
        ):
            cfg = dict(good)
            cfg[key] = bad
            with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                validate_grid_config(cfg)
        overlapping = dict(good, n_collocation=9, n_evaluation=9)  # both contain 0.5
        with self.assertRaises(ValueError):
            validate_grid_config(overlapping)
        missing = dict(good)
        del missing["seed"]
        with self.assertRaises(ValueError):
            validate_grid_config(missing)


class TestB3StableNorms(unittest.TestCase):
    def test_no_false_zero_from_overflow_or_underflow(self) -> None:
        self.assertTrue(math.isclose(relative_l2_error([1e155, 1e154], [1e155, 0.0]), 0.1, rel_tol=1e-12))
        self.assertTrue(math.isclose(relative_l2_error([1.0, 1e-200], [1.0, 0.0]), 1e-200, rel_tol=1e-12))

    def test_scale_invariance_over_supported_range(self) -> None:
        base = [1.0, 2.0, 3.0]
        for scale in (1e-300, 1e-150, 1.0, 1e150, 1e300):
            ref = [scale * v for v in base]
            pred = [1.01 * r for r in ref]
            self.assertTrue(math.isclose(relative_l2_error(pred, ref), 0.01, rel_tol=1e-9), msg=scale)

    def test_out_of_range_raises_instead_of_wrong_value(self) -> None:
        with self.assertRaises(ValueError):
            relative_l2_error([1e308, -1e308], [-1e308, 1e308])  # difference overflows
        with self.assertRaises(ValueError):
            relative_l2_error([1e300, 1e-300], [1e300, 0.0])  # nonzero ratio underflows

    def test_peak_magnitude_convention_is_sign_insensitive(self) -> None:
        ref = [1.0, 2.0, 1.0]
        inverted = [-v for v in ref]
        self.assertEqual(peak_magnitude_relative_error(inverted, ref), 0.0)
        self.assertEqual(max_deflection_relative_error(inverted, ref), 0.0)
        self.assertTrue(math.isclose(relative_l2_error(inverted, ref), 2.0, rel_tol=1e-15))

    def test_residual_norms_are_scaled(self) -> None:
        norms = normalized_residual_norms([1e200, 1e200], 1.0)
        self.assertTrue(math.isclose(norms.rms_l2, 1e200, rel_tol=1e-12))
        with self.assertRaises(ValueError):
            normalized_residual_norms([1e300], 1e-300)


class TestB4NumericalDomainAndSection(unittest.TestCase):
    def test_finite_inputs_with_overflowing_or_underflowing_ei_are_blocked(self) -> None:
        for e_val, i_val in ((1e200, 1e200), (1e-200, 1e-200)):
            spec = _nominal(youngs_modulus_pa=e_val, moment_of_inertia_m4=i_val, width_m=None)
            self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(spec))
            for enforce in (True, False):
                with self.assertRaises(DomainValidationError):
                    EulerBernoulliOracle(spec, enforce_physical_regime=enforce)

    def test_derived_scale_overflow_and_silent_underflow_are_blocked(self) -> None:
        huge_span = _nominal(length_m=1e100, width_m=None, height_m=None)
        self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(huge_span))
        tiny_load = BeamSpec(
            length_m=1.0,
            youngs_modulus_pa=1e10,
            moment_of_inertia_m4=1e10,
            distributed_load_n_per_m=1e-300,  # w scale 1e-320 is subnormal
        )
        self.assertIn("NUMERICAL_DOMAIN_VIOLATION", _codes(tiny_load))

    def test_invalid_thresholds_block_instead_of_passing_vacuously(self) -> None:
        heavy = _nominal(distributed_load_n_per_m=1e9)
        self.assertEqual(validate_beam_spec(heavy).status, "BLOCKED")
        for bad in (float("nan"), float("inf"), 0.0, -1.0):
            codes = _codes(heavy, max_deflection_to_span_ratio=bad, max_slope_rad=bad)
            self.assertIn("INVALID_VALIDATION_THRESHOLD", codes, msg=repr(bad))
            with self.assertRaises(DomainValidationError):
                EulerBernoulliOracle(
                    heavy,
                    enforce_physical_regime=False,
                    max_deflection_to_span_ratio=bad,
                    max_slope_rad=bad,
                )
        self.assertIn("INVALID_VALIDATION_THRESHOLD", _codes(_nominal(), min_slenderness_ratio=float("nan")))

    def test_non_finite_query_points_rejected_by_independent_solvers(self) -> None:
        spec = _nominal()
        for x in (float("nan"), float("inf"), -0.1, 2.1):
            with self.assertRaises(ValueError):
                navier_fourier_deflection(spec, x)
            with self.assertRaises(ValueError):
                navier_fourier_curvature(spec, x)
        with self.assertRaises(ValueError):
            finite_difference_fourth_derivative(lambda x: x, 0.5, float("nan"))

    def test_section_geometry_must_be_consistent_or_declared(self) -> None:
        inconsistent = _nominal(moment_of_inertia_m4=1.0)
        self.assertIn("SECTION_GEOMETRY_INCONSISTENT", _codes(inconsistent))
        declared_generic = _nominal(moment_of_inertia_m4=1.0, section_type="generic_prismatic")
        self.assertNotIn("SECTION_GEOMETRY_INCONSISTENT", _codes(declared_generic))
        self.assertIn("SECTION_GEOMETRY_INCONSISTENT", _codes(_nominal(section_type="circle")))
        self.assertIn(
            "SECTION_GEOMETRY_INCONSISTENT",
            _codes(_nominal(width_m=None, section_type="rectangular")),
        )
        self.assertTrue(validate_beam_spec(_nominal(section_type="rectangular")).is_valid)

    def test_regime_checks_are_labeled_heuristic_and_missing_height_unverified(self) -> None:
        no_height = validate_beam_spec(_nominal(width_m=None, height_m=None))
        self.assertTrue(no_height.is_valid)
        self.assertEqual(no_height.diagnostics["slenderness_status"], "UNVERIFIED_HEIGHT_NOT_PROVIDED")
        with_height = validate_beam_spec(_nominal())
        self.assertEqual(with_height.diagnostics["slenderness_status"], "HEURISTIC_CHECKED")
        self.assertIn("HEURISTIC_ONLY", str(with_height.diagnostics["regime_scope"]))
        self.assertTrue(SCOPE_DISCLAIMERS["regime_checks_heuristic_only"])
        self.assertFalse(SCOPE_DISCLAIMERS["structural_certification"])


class TestB5StrictFixtureLoader(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.text = DEFAULT_FIXTURE_PATH.read_text(encoding="utf-8")
        self.payload = json.loads(self.text)

    def _write(self, content: str) -> Path:
        path = Path(self._tmp.name) / "adversarial_fixture.json"
        path.write_text(content, encoding="utf-8")
        return path

    def _assert_rejected(self, payload: object, fragment: str = "") -> None:
        path = self._write(json.dumps(payload))
        with self.assertRaises(ValueError) as ctx:
            load_provisional_fixtures(path)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))

    def test_original_fixture_loads_with_unique_ids_and_fingerprints(self) -> None:
        bundle = load_provisional_fixtures()
        ids = [c.spec.case_id for c in (*bundle.valid_cases, *bundle.blocked_cases)]
        self.assertEqual(len(ids), len(set(ids)))
        fps = [c.physical_fingerprint for c in bundle.valid_cases]
        self.assertEqual(len(fps), len(set(fps)))
        self.assertTrue({c.split for c in bundle.valid_cases}.issubset(FIXTURE_SPLITS))

    def test_cross_split_duplicate_rejected(self) -> None:
        clone = dict(self.payload["valid_cases"][0], case_id="eb_steel_bench_01_copy", split="ood_parametric")
        self.payload["valid_cases"].append(clone)
        self._assert_rejected(self.payload, "identical physical parameters")

    def test_relabeled_material_duplicate_rejected(self) -> None:
        clone = dict(
            self.payload["valid_cases"][0],
            case_id="eb_relabeled_copy",
            material_tag="isotropic_linear_elastic_reference",
        )
        self.payload["valid_cases"].append(clone)
        self._assert_rejected(self.payload, "identical physical parameters")

    def test_exact_copy_with_same_id_rejected(self) -> None:
        self.payload["valid_cases"].append(dict(self.payload["valid_cases"][0], split="ood_parametric"))
        self._assert_rejected(self.payload, "Duplicate case_id")

    def test_nan_min_separation_rejected(self) -> None:
        mutated = self.text.replace('"min_separation_xi": 1e-6', '"min_separation_xi": NaN', 1)
        self.assertNotEqual(mutated, self.text)
        with self.assertRaises(ValueError):
            load_provisional_fixtures(self._write(mutated))

    def test_duplicate_json_key_rejected(self) -> None:
        mutated = self.text.replace('"split": "in_domain",', '"split": "in_domain", "split": "ood_parametric",', 1)
        self.assertNotEqual(mutated, self.text)
        with self.assertRaises(ValueError):
            load_provisional_fixtures(self._write(mutated))

    def test_unknown_split_and_bad_types_rejected(self) -> None:
        for mutate in (
            lambda p: p["valid_cases"][0].__setitem__("split", "train"),
            lambda p: p["valid_cases"][0].__setitem__("length_m", "2.0"),
            lambda p: p["valid_cases"][0].__setitem__("length_m", True),
            lambda p: p["valid_cases"][0].__setitem__("unexpected_field", 1),
            lambda p: p["valid_cases"][0]["expected"].pop("strain_energy_j"),
            lambda p: p.__setitem__("extra_top_level", 1),
            lambda p: p["default_grids"].__setitem__("min_separation_xi", 0.0),
            lambda p: p["blocked_cases"][0].__setitem__("expected_violation_codes", ["NOT_A_CODE"]),
        ):
            payload = json.loads(self.text)
            mutate(payload)
            self._assert_rejected(payload)

    def test_valid_case_that_is_blocked_rejected(self) -> None:
        self.payload["valid_cases"][0]["material_tag"] = "MDF18mm"
        self._assert_rejected(self.payload, "BLOCKED")


class TestResidualAndStencilOrder(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = _nominal()
        self.oracle = EulerBernoulliOracle(self.spec)

    def test_ode_residual_public_method_is_zero_and_consistent(self) -> None:
        q = self.spec.distributed_load_n_per_m
        ei = self.spec.flexural_rigidity_nm2
        span = self.spec.length_m
        step = 0.05 * span
        for i in range(21):
            x = span * i / 20.0
            residual = self.oracle.ode_residual(x)
            self.assertLessEqual(abs(residual), 1e-12 * abs(q), msg=x)
            self.assertEqual(self.oracle.evaluate_at(x).ode_residual_n_per_m, residual)
            self.assertEqual(residual, ei * self.oracle.fourth_derivative(x) - q)
            if 2.0 * step <= x <= span - 2.0 * step:
                fd_residual = ei * finite_difference_fourth_derivative(self.oracle.deflection, x, step) - q
                self.assertLess(abs(fd_residual - residual), 1e-8 * abs(q), msg=x)

    def test_one_sided_second_derivative_is_third_order(self) -> None:
        quintic = lambda x: x**5  # noqa: E731
        left = [finite_difference_second_derivative_left(quintic, 0.0, h) for h in (0.1, 0.05)]
        right = [finite_difference_second_derivative_right(quintic, 0.0, h) for h in (0.1, 0.05)]
        for values in (left, right):
            self.assertTrue(math.isclose(abs(values[0]), 100.0 * 0.1**3, rel_tol=1e-9))
            self.assertTrue(math.isclose(abs(values[0]) / abs(values[1]), 8.0, rel_tol=1e-6))
        quartic = lambda x: x**4 + 3.0 * x**3  # noqa: E731
        exact = 12.0 * 0.3**2 + 18.0 * 0.3
        self.assertTrue(math.isclose(finite_difference_second_derivative_left(quartic, 0.3, 0.01), exact, rel_tol=1e-7))


if __name__ == "__main__":
    unittest.main()
