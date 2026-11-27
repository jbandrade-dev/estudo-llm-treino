"""Regression tests for the third independent review REV13-R3 (Issue #13, head c96e6ee).

Each test class pins one finding so it cannot silently return:
- R3-1: deflection_expanded_form had catastrophic cancellation near x = L (false zeros
  and wrong signs); checked against an independent Fraction reference.
- R3-2: Navier series phase error near the right support; exact zeros at supports,
  bitwise mirror symmetry, and near-support error bounded by the series truncation.
- R3-3: FD nodes must start at exactly 0 and end at exactly L.
- Nonblocking observations: bool samples in metrics, RMS scaling, BeamScales coherence,
  from_dimensionless_x query contract, non-transitive physical equivalence.

References are independent of the oracle: closed forms integrated by hand from
E*I*w'''' = q with w = w'' = 0 at both ends, evaluated in Fraction on the binary
float64 inputs. Nothing here certifies any real beam or material.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
import math
import random
import sys
from pathlib import Path
import unittest

_PINN_DIR = Path(__file__).resolve().parents[2]
if str(_PINN_DIR) not in sys.path:
    sys.path.insert(0, str(_PINN_DIR))

from reference.euler_bernoulli import BeamSpec, EulerBernoulliOracle
from reference.fixtures import physically_equivalent
from reference.hypotheses import DomainValidationError
from reference.independent_solvers import (
    navier_fourier_curvature,
    navier_fourier_deflection,
    solve_bvp_finite_difference,
)
from reference.metrics import (
    boundary_violation_metrics,
    max_absolute_error,
    normalized_residual_norms,
    peak_magnitude_relative_error,
    relative_l2_error,
)


def _exact_ei(spec: BeamSpec) -> Fraction:
    return Fraction(spec.youngs_modulus_pa) * Fraction(spec.moment_of_inertia_m4)


def _exact_deflection(spec: BeamSpec, x: float) -> Fraction:
    """w = q x (L - x) (L^2 + x (L - x)) / (24 EI), exact on the float inputs."""
    span, fx, q = Fraction(spec.length_m), Fraction(x), Fraction(spec.distributed_load_n_per_m)
    u = span - fx
    return q * fx * u * (span * span + fx * u) / (24 * _exact_ei(spec))


def _exact_curvature(spec: BeamSpec, x: float) -> Fraction:
    """w'' = -q x (L - x) / (2 EI), exact on the float inputs."""
    span, fx, q = Fraction(spec.length_m), Fraction(x), Fraction(spec.distributed_load_n_per_m)
    return -q * fx * (span - fx) / (2 * _exact_ei(spec))


def _navier_deflection_truncation_bound(num_odd_terms: int) -> float:
    """Relative truncation bound 32 / (pi^4 (M - 2)^3), M = 2N + 1, valid for all x.

    |tail| <= pi*xi_d * sum_{odd n >= M} n^-4 <= pi*xi_d / (6 (M - 2)^3), and the exact
    sum is pi^5 w_hat / 4 >= pi^5 xi_d / 192 with xi_d the distance to the nearest support.
    """
    return 32.0 / (math.pi**4 * (2 * num_odd_terms - 1) ** 3)


def _navier_curvature_truncation_bound(num_odd_terms: int) -> float:
    """Relative truncation bound 8 / (pi^2 (M - 2)), M = 2N + 1, valid for all x.

    |tail| <= pi*xi_d / (2 (M - 2)) and the exact sum is pi^3 xi (1 - xi) / 8 >= pi^3 xi_d / 16.
    """
    return 8.0 / (math.pi**2 * (2 * num_odd_terms - 1))


def _rel_err(value: float, exact: Fraction) -> float:
    return float(abs(Fraction(value) - exact) / abs(exact))


class TestR3_1ExpandedFormCancellation(unittest.TestCase):
    def test_reported_case_default_regime(self) -> None:
        spec = BeamSpec(1.3, 1.0, 1.0, 1e-6)
        oracle = EulerBernoulliOracle(spec)  # default physical regime is admissible
        x = math.nextafter(1.3, 0.0)
        exact = _exact_deflection(spec, x)
        expanded = oracle.deflection_expanded_form(x)
        self.assertGreater(expanded, 0.0)  # was 0.0
        self.assertEqual(expanded, float(exact))
        self.assertTrue(math.isclose(expanded, 2.032633320917891e-23, rel_tol=1e-12))
        self.assertTrue(math.isclose(oracle.deflection(x), expanded, rel_tol=1e-12))

    def test_seeded_sweep_next_to_right_support(self) -> None:
        rng = random.Random(1303)
        for _ in range(1000):
            span = 10.0 ** rng.uniform(-15.0, 15.0)
            spec = BeamSpec(span, 1.0, 1.0, 1e-30)
            oracle = EulerBernoulliOracle(spec, enforce_physical_regime=False)
            x = math.nextafter(span, 0.0)
            expanded = oracle.deflection_expanded_form(x)
            # Previously 229 false zeros and 43 negative values on this exact sweep.
            self.assertGreater(expanded, 0.0, msg=span)
            self.assertEqual(expanded, float(_exact_deflection(spec, x)), msg=span)
            self.assertTrue(math.isclose(oracle.deflection(x), expanded, rel_tol=1e-12), msg=span)

    def test_supports_exact_zero_and_sign_for_negative_load(self) -> None:
        spec = BeamSpec(1.3, 1.0, 1.0, -1e-6)
        oracle = EulerBernoulliOracle(spec)
        self.assertEqual(oracle.deflection_expanded_form(0.0), 0.0)
        self.assertEqual(oracle.deflection_expanded_form(1.3), 0.0)
        for x in (math.nextafter(1.3, 0.0), 1e-99 * 1.3, 0.65, 1.0):
            value = oracle.deflection_expanded_form(x)
            self.assertLess(value, 0.0, msg=x)
            self.assertEqual(value, float(_exact_deflection(spec, x)), msg=x)


class TestR3_2NavierSupportSymmetry(unittest.TestCase):
    def test_reported_case_near_right_support(self) -> None:
        spec = BeamSpec(1.0, 1.0, 1.0, 0.01)
        x = math.nextafter(1.0, 0.0)
        w = navier_fourier_deflection(spec, x, num_odd_terms=60)
        k = navier_fourier_curvature(spec, x, num_odd_terms=250)
        # Previously +62.9 % and 66.9 % relative error (phase error of x/L near 1).
        self.assertLessEqual(
            _rel_err(w, _exact_deflection(spec, x)), _navier_deflection_truncation_bound(60) + 1e-12
        )
        self.assertLessEqual(
            _rel_err(k, _exact_curvature(spec, x)), _navier_curvature_truncation_bound(250) + 1e-12
        )

    def test_supports_return_exact_zero(self) -> None:
        for q in (0.01, -0.01):
            spec = BeamSpec(1.0, 1.0, 1.0, q)
            for x in (0.0, 1.0):
                # Previously w(1) = 1.6e-20 and w''(1) = -2.0e-19 for q = 0.01.
                self.assertEqual(navier_fourier_deflection(spec, x), 0.0)
                self.assertEqual(navier_fourier_curvature(spec, x), 0.0)

    def test_mirror_symmetry_is_bitwise(self) -> None:
        for span in (1.0, 1.3, 2.0, 1e-15, 1e15):
            spec = BeamSpec(span, 1.0, 1.0, 1e-30)
            for x in (math.nextafter(span, 0.0), 0.999 * span, 0.75 * span, 0.5 * span):
                mirror = span - x  # exact for x in [L/2, L]
                self.assertEqual(
                    navier_fourier_deflection(spec, x, enforce_physical_regime=False),
                    navier_fourier_deflection(spec, mirror, enforce_physical_regime=False),
                    msg=(span, x),
                )
                self.assertEqual(
                    navier_fourier_curvature(spec, x, enforce_physical_regime=False),
                    navier_fourier_curvature(spec, mirror, enforce_physical_regime=False),
                    msg=(span, x),
                )

    def test_near_support_error_is_truncation_only(self) -> None:
        for span in (1.0, 1.3, 1e-15, 1e15):
            spec = BeamSpec(span, 1.0, 1.0, 1e-30)
            points = (1e-99 * span, 1e-8 * span, math.nextafter(span, 0.0), span - 1e-8 * span)
            for num_terms in (1, 60, 250):
                w_bound = _navier_deflection_truncation_bound(num_terms) + 1e-12
                k_bound = _navier_curvature_truncation_bound(num_terms) + 1e-12
                for x in points:
                    w = navier_fourier_deflection(spec, x, num_odd_terms=num_terms, enforce_physical_regime=False)
                    k = navier_fourier_curvature(spec, x, num_odd_terms=num_terms, enforce_physical_regime=False)
                    self.assertLessEqual(_rel_err(w, _exact_deflection(spec, x)), w_bound, msg=(span, x, num_terms))
                    self.assertLessEqual(_rel_err(k, _exact_curvature(spec, x)), k_bound, msg=(span, x, num_terms))


class TestR3_3FiniteDifferenceNodes(unittest.TestCase):
    def test_reported_case_endpoint_is_exactly_span(self) -> None:
        spec = BeamSpec(0.1, 1.0, 1.0, 0.0)
        fd = solve_bvp_finite_difference(spec, num_intervals=11)
        self.assertEqual(fd.x_m[0], 0.0)
        self.assertEqual(fd.x_m[-1], 0.1)  # was 0.10000000000000002
        EulerBernoulliOracle(spec).evaluate_grid(fd.x_m)  # previously rejected

    def test_nodes_inside_domain_for_many_spans_and_sizes(self) -> None:
        spans = (1e-30, 1e-15, 0.1, 0.3, 0.7, 1.0, 1.3, 2.0, 3.7, 1e3, 1e15, 1e30)
        for span in spans:
            spec = BeamSpec(span, 1.0, 1.0, 0.0)
            for n in range(2, 101):
                nodes = solve_bvp_finite_difference(spec, num_intervals=n).x_m
                self.assertEqual(len(nodes), n + 1)
                self.assertEqual((nodes[0], nodes[-1]), (0.0, span), msg=(span, n))
                self.assertTrue(all(a < b for a, b in zip(nodes, nodes[1:])), msg=(span, n))

    def test_nodal_values_match_exact_discrete_solution(self) -> None:
        # Coupled FD with quadratic M is exact for M; w_h - w = q h^2 x (L - x) / (24 EI).
        # The solver only sees h, so the discrete span is N * h (equal to L up to rounding).
        spec = BeamSpec(0.1, 1.0, 1.0, 1.0)
        fd = solve_bvp_finite_difference(spec, num_intervals=11)
        h = Fraction(fd.step_m)
        q, ei, span = Fraction(1), _exact_ei(spec), 11 * h
        for i in range(1, 11):
            x = i * h
            u = span - x
            exact = q * x * u * (span * span + x * u) / (24 * ei) + q * h * h * x * u / (24 * ei)
            self.assertTrue(math.isclose(fd.deflection_m[i], float(exact), rel_tol=1e-12), msg=i)
        self.assertEqual((fd.deflection_m[0], fd.deflection_m[-1]), (0.0, 0.0))


class TestR3NonblockingObservations(unittest.TestCase):
    def test_bool_samples_rejected_by_all_pair_metrics(self) -> None:
        for metric in (relative_l2_error, max_absolute_error, peak_magnitude_relative_error):
            with self.assertRaises(ValueError, msg=metric.__name__):
                metric([True], [1.0])
            with self.assertRaises(ValueError, msg=metric.__name__):
                metric([1.0], [False])
        self.assertEqual(relative_l2_error([1, 2], [1.0, 2.0]), 0.0)  # int samples still fine

    def test_residual_rms_scaled_before_norm(self) -> None:
        norms = normalized_residual_norms([1e308] * 4, 1.0)  # was a false overflow
        self.assertEqual(norms.linf, 1e308)
        self.assertTrue(math.isclose(norms.rms_l2, 1e308, rel_tol=1e-15))
        mixed = normalized_residual_norms([3.0, -4.0], 2.0)
        self.assertTrue(math.isclose(mixed.rms_l2, 2.5 / math.sqrt(2.0), rel_tol=1e-15))

    def test_incoherent_beam_scales_rejected(self) -> None:
        oracle = EulerBernoulliOracle(BeamSpec(2.0, 200.0e9, 5.0e-6, 1000.0))
        for field in ("deflection_scale_m", "curvature_scale_inv_m"):
            scales = dataclasses.replace(oracle.scales, **{field: 0.0})
            with self.assertRaises(ValueError, msg=field):
                boundary_violation_metrics(
                    w_left_m=1.0, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=scales
                )
        zero_load = EulerBernoulliOracle(BeamSpec(2.0, 200.0e9, 5.0e-6, 0.0))
        forged = dataclasses.replace(zero_load.scales, deflection_scale_m=1.0)
        with self.assertRaises(ValueError):
            boundary_violation_metrics(
                w_left_m=1.0, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=forged
            )
        coherent = boundary_violation_metrics(
            w_left_m=1e-9, w_right_m=0.0, w2_left_inv_m=0.0, w2_right_inv_m=0.0, scales=zero_load.scales
        )
        self.assertIsNone(coherent.deflection_max_normalized)

    def test_from_dimensionless_x_honours_query_contract(self) -> None:
        oracle = EulerBernoulliOracle(BeamSpec(2.0, 200.0e9, 5.0e-6, 1000.0))
        with self.assertRaises(DomainValidationError):
            oracle.from_dimensionless_x(1e-101)
        self.assertEqual(oracle.from_dimensionless_x(0.0), 0.0)
        self.assertEqual(oracle.from_dimensionless_x(1.0), 2.0)
        oracle.deflection(oracle.from_dimensionless_x(1e-99))

    def test_physical_equivalence_is_pairwise_not_transitive(self) -> None:
        def spec(rel: float) -> BeamSpec:
            return BeamSpec(2.0 * (1.0 + rel), 200.0e9, 5.0e-6, 1000.0)

        a, b, c = spec(0.0), spec(0.75e-12), spec(1.5e-12)
        self.assertTrue(physically_equivalent(a, b))
        self.assertTrue(physically_equivalent(b, c))
        self.assertFalse(physically_equivalent(a, c))


if __name__ == "__main__":
    unittest.main()
