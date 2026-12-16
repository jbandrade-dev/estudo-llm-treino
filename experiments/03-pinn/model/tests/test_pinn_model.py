"""Unit tests for 03B (issue #14): Taylor-mode derivatives, hard-BC lift,
report replay and tamper detection. NumPy only; torch tests skip without torch.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

SLICE = Path(__file__).resolve().parents[2]
if str(SLICE) not in sys.path:
    sys.path.insert(0, str(SLICE))

import numpy as np  # noqa: E402

from model import problem as pb  # noqa: E402
from model import report_check as rc  # noqa: E402
from model.taylor_mlp import as_params, forward_derivatives, hard_bc_lift, model_derivatives  # noqa: E402
from reference.euler_bernoulli import dimensionless_deflection  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _random_params(seed: int, hidden=(6, 5)) -> list:
    rng = np.random.default_rng(seed)
    sizes = (1, *hidden, 1)
    return [
        [rng.normal(size=(b, a)).tolist(), rng.normal(size=b).tolist()]
        for a, b in zip(sizes[:-1], sizes[1:])
    ]


def _tanh_series(z0: Fraction, order: int = 4) -> list[float]:
    """Exact-ish reference: derivatives of tanh at z0 via mpmath-free sympy-free
    recurrence on the polynomial P_k(t) with tanh^(k) = P_k(tanh)."""
    # P_0 = t, P_{k+1} = P_k'(t) * (1 - t^2)
    polys = [[0, 1]]  # coefficients in t, low to high
    for _ in range(order):
        p = polys[-1]
        dp = [i * p[i] for i in range(1, len(p))] or [0]
        prod = [0] * (len(dp) + 2)
        for i, c in enumerate(dp):
            prod[i] += c
            prod[i + 2] -= c
        polys.append(prod)
    t = math.tanh(float(z0))
    return [sum(c * t**i for i, c in enumerate(p)) for p in polys]


class TaylorModeTests(unittest.TestCase):
    def test_single_unit_matches_tanh_derivative_polynomials(self):
        # N(xi) = tanh(a*s + b), s = 2 xi - 1 -> d^k N / d xi^k = (2a)^k tanh^(k)(z).
        a, b = 0.7, -0.3
        params = as_params([[[[a]], [b]], [[[1.0]], [0.0]]])
        xi = 0.37
        z = a * (2 * xi - 1) + b
        ref = _tanh_series(Fraction(z))
        got = forward_derivatives(params, [xi])
        for k in range(5):
            self.assertAlmostEqual(got[k][0], ref[k] * (2 * a) ** k, places=12)

    def test_derivatives_match_central_differences(self):
        params = as_params(_random_params(1))
        x = np.array([0.21, 0.5, 0.83])
        h = 1e-4
        d = forward_derivatives(params, x)
        for k in range(1, 5):
            fp = forward_derivatives(params, x + h)[k - 1]
            fm = forward_derivatives(params, x - h)[k - 1]
            np.testing.assert_allclose(d[k], (fp - fm) / (2 * h), rtol=1e-4, atol=1e-4)

    def test_linear_output_layer_is_exact_for_zero_hidden_weights(self):
        raw = _random_params(2)
        raw[0][0] = [[0.0] for _ in raw[0][0]]
        d = forward_derivatives(as_params(raw), [0.1, 0.9])
        for k in range(1, 5):
            np.testing.assert_array_equal(d[k], 0.0)

    def test_hard_bc_lift_enforces_four_conditions_and_keeps_fourth_derivative(self):
        params = as_params(_random_params(3))
        ends = model_derivatives(params, [0.0, 1.0], hard_bc=True)
        for arr in (ends[0], ends[2]):
            np.testing.assert_allclose(arr, 0.0, atol=1e-14)
        xi = [0.13, 0.5, 0.77]
        raw = forward_derivatives(params, xi)
        lifted = model_derivatives(params, xi, hard_bc=True)
        np.testing.assert_array_equal(lifted[4], raw[4])

    def test_lift_coefficients_reproduce_end_values(self):
        a, b, c, d = hard_bc_lift(1.5, -2.0, 0.25, 3.0)
        p = lambda x: a + b * x + c * x**2 + d * x**3  # noqa: E731
        p2 = lambda x: 2 * c + 6 * d * x  # noqa: E731
        self.assertAlmostEqual(p(0.0), 1.5)
        self.assertAlmostEqual(p(1.0), -2.0)
        self.assertAlmostEqual(p2(0.0), 0.25)
        self.assertAlmostEqual(p2(1.0), 3.0)

    def test_as_params_rejects_bad_shapes_and_values(self):
        good = _random_params(4)
        bad_shape = copy.deepcopy(good)
        bad_shape[1][0] = bad_shape[1][0][:-1]
        bad_nan = copy.deepcopy(good)
        bad_nan[0][1][0] = float("nan")
        two_out = copy.deepcopy(good)
        two_out[-1] = [two_out[-1][0] * 2, two_out[-1][1] * 2]
        for raw in (bad_shape, bad_nan, two_out, good[-1:]):
            with self.assertRaises(ValueError):
                as_params(raw)


class ProblemTests(unittest.TestCase):
    def test_normalised_target_peaks_at_one(self):
        self.assertAlmostEqual(float(pb.target_v([0.5])[0]), 1.0, places=15)
        self.assertAlmostEqual(float(pb.target_v2([0.5])[0]), -pb.V_CURVATURE_PEAK, places=13)

    def test_residual_normalisation_is_relative_to_load(self):
        # v'''' = 1/W_HAT_PEAK is the exact solution -> zero residual.
        self.assertEqual(float(pb.normalized_residual(np.array([1.0 / pb.W_HAT_PEAK]))[0]), 0.0)


class ReportReplayTests(unittest.TestCase):
    """The committed report must replay in NumPy (the CI has no torch)."""

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(rc.REPORT_PATH.read_text(encoding="utf-8"))

    def test_committed_report_replays(self):
        self.assertEqual(rc.validate_report(rc.REPORT_PATH), [])

    def test_report_shape_and_safety_flags(self):
        r = self.report
        self.assertEqual(r["schema_version"], rc.SCHEMA_VERSION)
        self.assertEqual(r["gate"], {"metric": "rel_l2", "threshold": 0.01})
        self.assertEqual({(x["variant"], x["seed"]) for x in r["runs"]},
                         {(v, s) for v in pb.VARIANTS for s in rc.SEEDS})
        self.assertFalse(r["safety"]["gpu_used"])
        self.assertFalse(r["safety"]["evaluation_used_for_selection"])

    def test_zero_load_case_is_not_applicable(self):
        zero = [c for c in self.report["cases"] if c["case_id"] == "eb_zero_load_edge_05"]
        self.assertEqual(len(zero), len(self.report["runs"]))
        for c in zero:
            self.assertEqual(c["status"], rc.ZERO_LOAD)
            self.assertIsNone(c["rel_l2_m"])
            self.assertEqual(c["max_abs_error_m"], 0.0)

    def test_loaded_cases_reproduce_dimensionless_l2(self):
        by_run = {(r["variant"], r["seed"]): r["metrics"]["rel_l2"] for r in self.report["runs"]}
        for c in self.report["cases"]:
            if c["status"] == "EVALUATED":
                self.assertTrue(math.isclose(c["rel_l2_m"], by_run[(c["variant"], c["seed"])], rel_tol=1e-6))

    def test_supervised_residual_is_reported_large(self):
        # The supervised baseline must not hide its physics residual.
        s = self.report["summary"]
        self.assertGreater(s["supervised_mlp"]["residual_rms_max"], 100 * s["pinn_penalty"]["residual_rms_max"])

    def test_replay_reproduces_predictions_independently(self):
        run = self.report["runs"][0]
        xi = run["eval"]["xi"]
        w = rc.replay(run, xi)[0]
        np.testing.assert_allclose(w, run["eval"]["w_hat_pred"], rtol=1e-12, atol=1e-16)
        ref = [dimensionless_deflection(x) for x in xi]
        l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(w, ref)) / sum(b * b for b in ref))
        self.assertAlmostEqual(l2, run["metrics"]["rel_l2"], delta=1e-12)

    def _tampered(self, mutate) -> list[str]:
        r = copy.deepcopy(self.report)
        mutate(r)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            p.write_text(json.dumps(r), encoding="utf-8")
            return rc.validate_report(p)

    def test_tampering_is_detected(self):
        def pred(r):
            r["runs"][0]["eval"]["w_hat_pred"][10] *= 1.001

        def metric(r):
            r["runs"][2]["metrics"]["rel_l2"] *= 0.5

        def gate(r):
            r["runs"][6]["gate_passed"] = False

        def bc(r):
            r["runs"][1]["metrics"]["bc"]["d2_0"] = 0.0 if r["runs"][1]["metrics"]["bc"]["d2_0"] else 1e-3

        def weights(r):
            r["runs"][3]["params"][0][1][0] += 1e-6

        def grid(r):
            r["grid"]["n_evaluation"] = 101

        def eval_xi(r):
            r["runs"][0]["eval"]["xi"][5] = r["runs"][0]["train_xi"][5]

        def fixture(r):
            r["fixture_sha256"] = "0" * 64

        def drop_run(r):
            r["runs"].pop()

        def loss(r):
            r["runs"][4]["losses"]["residual"] *= 10

        def case(r):
            r["cases"][0]["rel_l2_m"] = 1e-9

        def summary(r):
            r["summary"]["supervised_mlp"]["residual_rms_max"] = 1e-3

        def extra(r):
            r["runs"][0]["extra_eval"]["grids"]["eval_lobatto_257"]["rel_l2"] = 0.0

        def nan(r):
            r["runs"][0]["metrics"]["residual_rms"] = float("nan")

        def safety(r):
            r["safety"]["gpu_used"] = True

        for mutate in (pred, metric, gate, bc, weights, grid, eval_xi, fixture, drop_run,
                       loss, case, summary, extra, nan, safety):
            with self.subTest(mutation=mutate.__name__):
                self.assertNotEqual(self._tampered(mutate), [])

    def test_validate_report_does_not_raise_on_garbage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            for text in ("[]", "{}", '{"runs": [1, 2]}', "not json", '{"runs": [{"variant": "x"}]}'):
                p.write_text(text, encoding="utf-8")
                self.assertNotEqual(rc.validate_report(p), [])


@unittest.skipUnless(HAS_TORCH, "torch not installed (CI is NumPy only)")
class TorchParityTests(unittest.TestCase):
    def test_autograd_matches_taylor_mode(self):
        import torch

        from model.pinn_torch import TanhMLP, model_outputs

        torch.manual_seed(0)
        net = TanhMLP((8, 8))
        params = as_params(net.export())
        xi = np.array([0.0, 0.1, 0.45, 0.9, 1.0])
        for hard in (False, True):
            t = model_outputs(net, torch.tensor(xi.reshape(-1, 1)), hard_bc=hard, order=4)
            n = model_derivatives(params, xi, hard_bc=hard)
            for k in range(5):
                np.testing.assert_allclose(t[k].detach().numpy()[:, 0], n[k], rtol=1e-10, atol=1e-10)

    def test_short_training_is_deterministic_and_finite(self):
        from model.pinn_torch import train_variant

        for variant in pb.VARIANTS:
            a = train_variant(variant, seed=11, max_steps=5)
            b = train_variant(variant, seed=11, max_steps=5)
            self.assertEqual(a["params"], b["params"])
            self.assertTrue(all(math.isfinite(v) and v >= 0 for v in a["losses"].values()))
            self.assertEqual(set(a["losses"]), set(rc.LOSS_KEYS[variant]))


if __name__ == "__main__":
    unittest.main()
