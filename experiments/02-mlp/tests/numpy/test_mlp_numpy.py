"""Tests for the NumPy MLP and span reference (issue #11). stdlib unittest; pytest also collects it.

Run (from repo root):
  python -m unittest discover -s experiments/02-mlp/tests/numpy -v
"""
import hashlib
import sys
import unittest
from fractions import Fraction
from pathlib import Path

# Only the slice's own directory is added; its parent is NOT put on sys.path
# because the directory is named "numpy" and must not shadow the real package.
SRC = Path(__file__).resolve().parents[2] / "numpy"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

import make_fixtures  # noqa: E402
import mlp_numpy as m  # noqa: E402
from span_reference import DOMAIN, InvalidGeometry, in_domain, span_width  # noqa: E402


class TestPrimitives(unittest.TestCase):
    def test_relu(self):
        z = np.array([-1.0, 0.0, 2.0])
        np.testing.assert_array_equal(m.relu(z), [0.0, 0.0, 2.0])
        np.testing.assert_array_equal(m.relu_grad(z), [0.0, 0.0, 1.0])

    def test_mse(self):
        self.assertEqual(m.mse(np.array([[1.0], [3.0]]), np.array([[0.0], [1.0]])), 2.5)

    def test_mse_multioutput_mean_over_all_elements(self):
        # Denominator is N*out = 4, not N = 2 (hand-computed, independent of backward).
        p = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(m.mse(p, np.zeros((2, 2))), 7.5)
        np.testing.assert_array_equal(m.mse_grad(p, np.zeros((2, 2))), [[0.5, 1.0], [1.5, 2.0]])

    def test_mse_invalid(self):
        with self.assertRaises(ValueError):
            m.mse(np.zeros((2, 1)), np.zeros((3, 1)))
        with self.assertRaises(ValueError):
            m.mse(np.zeros((0, 1)), np.zeros((0, 1)))


class TestManual(unittest.TestCase):
    """Hand-computed 1-2-1 network: x=2, t=1, W1=[1,-1], W2=[1,1]."""

    def setUp(self):
        self.net = m.MLP([1, 2, 1])
        self.net.weights[0][:] = [[1.0, -1.0]]
        self.net.biases[0][:] = 0.0
        self.net.weights[1][:] = [[1.0], [1.0]]
        self.net.biases[1][:] = 0.0
        self.x, self.t = np.array([[2.0]]), np.array([[1.0]])

    def test_forward_loss_grads(self):
        y = self.net.forward(self.x)
        self.assertEqual(y.item(), 2.0)  # h = relu([2,-2]) = [2,0]
        loss, g = self.net.loss_and_grads(self.x, self.t)
        self.assertEqual(loss, 1.0)
        np.testing.assert_allclose(g[0], [[4.0, 0.0]])  # dW1
        np.testing.assert_allclose(g[1], [2.0, 0.0])    # db1
        np.testing.assert_allclose(g[2], [[4.0], [0.0]])  # dW2
        np.testing.assert_allclose(g[3], [2.0])         # db2

    def test_sgd_step(self):
        _, g = self.net.loss_and_grads(self.x, self.t)
        self.net.sgd_step(g, 0.1)
        np.testing.assert_allclose(self.net.weights[0], [[0.6, -1.0]])
        np.testing.assert_allclose(self.net.biases[1], [-0.2])


class TestManualMultiOutput(unittest.TestCase):
    """Hand-computed linear 2-2 net: W = I, b = 0, x = [[1,2],[3,4]], y = 0.

    y_pred = x; L = (1+4+9+16)/4 = 7.5; dL/dy_pred = x/2;
    dW = x^T (x/2) = [[5,7],[7,10]]; db = column sums of x/2 = [2,3].
    """

    def test_forward_loss_grads(self):
        net = m.MLP([2, 2])
        net.weights[0][:] = np.eye(2)
        net.biases[0][:] = 0.0
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        loss, g = net.loss_and_grads(x, np.zeros((2, 2)))
        self.assertEqual(loss, 7.5)
        np.testing.assert_allclose(g[0], [[5.0, 7.0], [7.0, 10.0]], rtol=1e-15)
        np.testing.assert_allclose(g[1], [2.0, 3.0], rtol=1e-15)


class TestFiniteDifference(unittest.TestCase):
    def test_gradients_match(self):
        rng = np.random.default_rng(0)
        for sizes in ([3, 5, 2], [3, 6, 4, 1], [2, 1]):
            net = m.MLP(sizes, seed=1)
            for b in net.biases:  # non-zero biases to exercise db
                b[:] = rng.normal(0, 0.1, b.shape)
            x = rng.normal(size=(7, sizes[0]))
            y = rng.normal(size=(7, sizes[-1]))
            _, ana = net.loss_and_grads(x, y)
            num = m.numerical_grads(net, x, y)
            for a, n in zip(ana, num):
                np.testing.assert_allclose(a, n, rtol=1e-5, atol=1e-8)


class TestTraining(unittest.TestCase):
    def test_micro_overfit(self):
        x = np.linspace(-1.0, 1.0, 8).reshape(-1, 1)
        y = np.abs(x)
        net = m.MLP([1, 16, 1], seed=m.DEFAULT_SEED)
        hist = net.fit(x, y, lr=0.05, steps=3000)
        self.assertLess(hist[-1], 0.1 * hist[0])
        self.assertLess(hist[-1], 1e-2)

    def test_minibatch_deterministic(self):
        x = np.linspace(-1, 1, 10).reshape(-1, 1)
        h1 = m.MLP([1, 4, 1]).fit(x, x, lr=0.01, steps=5, batch_size=3)
        h2 = m.MLP([1, 4, 1]).fit(x, x, lr=0.01, steps=5, batch_size=3)
        self.assertEqual(h1, h2)

    @staticmethod
    def _recorded_batches(seed, steps, n=10, batch_size=3):
        """Run fit on x = 0..n-1 and return the batches (as x values) it consumed."""
        seen = []

        class Spy(m.MLP):
            def loss_and_grads(self, xb, yb):
                seen.append(tuple(xb[:, 0].astype(int)))
                return super().loss_and_grads(xb, yb)

        x = np.arange(n, dtype=float).reshape(-1, 1)  # value == row index
        Spy([1, 4, 1]).fit(x, x * 0.01, lr=1e-6, steps=steps, batch_size=batch_size, seed=seed)
        return seen

    def test_minibatch_indices_valid_and_diverse(self):
        batches = self._recorded_batches(seed=7, steps=12)
        self.assertEqual(len(batches), 12)
        for b in batches:
            self.assertEqual(len(b), 3)
            self.assertEqual(len(set(b)), 3, "no repeated rows within a batch")
            self.assertTrue(all(0 <= i < 10 for i in b))
        self.assertGreater(len(set(batches)), 3, "batches must vary between steps")
        self.assertNotEqual(set(batches), {(0, 1, 2)})
        covered = {i for b in batches for i in b}
        self.assertGreater(len(covered), 6)

    def test_minibatch_seed_controls_sampling(self):
        a = self._recorded_batches(seed=1, steps=12)
        b = self._recorded_batches(seed=2, steps=12)
        self.assertEqual(a, self._recorded_batches(seed=1, steps=12))
        self.assertNotEqual(a, b)

    def test_minibatch_one_step_oracle(self):
        n, bs, seed, lr = 10, 3, 5, 0.05
        x = np.linspace(-1, 1, n).reshape(-1, 1)
        y = x ** 2
        net = m.MLP([1, 4, 1])
        ref = m.MLP([1, 4, 1])
        idx = np.random.default_rng(seed).choice(n, size=bs, replace=False)
        _, g = ref.loss_and_grads(x[idx], y[idx])
        expected = [p - lr * gi for p, gi in zip(ref.params, g)]
        net.fit(x, y, lr=lr, steps=1, batch_size=bs, seed=seed)
        self.assertEqual(len(net.params), len(expected))
        for got, want in zip(net.params, expected):  # every W and b, not just W0/b1
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
        # and it differs from the first-rows batch (guards fixed-slice sampling)
        ref2 = m.MLP([1, 4, 1])
        _, g2 = ref2.loss_and_grads(x[:bs], y[:bs])
        self.assertFalse(np.allclose(g[0], g2[0]))

    def test_minibatch_xy_pairing_every_step(self):
        # Distinct labels per row; every consumed batch must keep (x_i, y_i) together.
        def label(x):
            return np.column_stack([3.0 * x[:, 0] + 7.0, -2.0 * x[:, 1] + 1.0])

        pairs = []

        class Spy(m.MLP):
            def loss_and_grads(self, xb, yb):
                pairs.append((np.array(xb, copy=True), np.array(yb, copy=True)))
                return super().loss_and_grads(xb, yb)

        n = 10
        x = np.column_stack([np.arange(n, dtype=float), 10.0 * np.arange(n) - 5.0])
        Spy([2, 4, 2]).fit(x, label(x), lr=1e-6, steps=12, batch_size=3, seed=5)
        self.assertEqual(len(pairs), 12)
        for step, (xb, yb) in enumerate(pairs):
            with self.subTest(step=step):
                self.assertEqual(xb.shape, (3, 2))
                np.testing.assert_array_equal(yb, label(xb))

    def test_minibatch_multistep_reference(self):
        # Independent replay of the documented sampler: rng(seed).choice per step,
        # no replacement, x[idx] paired with y[idx], plain SGD after each loss.
        n, bs, seed, lr, steps = 12, 4, 11, 0.02, 6
        data = np.random.default_rng(0)
        x = data.normal(size=(n, 2))
        y = np.column_stack([3.0 * x[:, 0] + 7.0, x[:, 1] - 2.0 * x[:, 0]])
        net = m.MLP([2, 5, 2])
        hist = net.fit(x, y, lr=lr, steps=steps, batch_size=bs, seed=seed)

        ref = m.MLP([2, 5, 2])
        sampler = np.random.default_rng(seed)
        want = []
        for _ in range(steps):
            idx = sampler.choice(n, size=bs, replace=False)
            loss, g = ref.loss_and_grads(x[idx], y[idx])
            for p, gi in zip(ref.params, g):
                p -= lr * gi
            want.append(loss)
        np.testing.assert_allclose(hist, want, rtol=1e-12, atol=0.0)
        for got, exp in zip(net.params, ref.params):
            np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-15)

    def test_invalid_inputs(self):
        net = m.MLP([2, 3, 1])
        with self.assertRaises(ValueError):
            net.forward(np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            net.forward(np.array([[np.nan, 0.0]]))
        with self.assertRaises(ValueError):
            net.forward(np.zeros((0, 2)))
        with self.assertRaises(ValueError):
            net.sgd_step([], 0.0)
        with self.assertRaises(ValueError):
            net.fit(np.zeros((2, 2)), np.zeros((3, 1)), lr=0.1, steps=1)
        with self.assertRaises(ValueError):
            m.MLP([3])

    def test_fit_rejects_non_finite_y_without_changes(self):
        for bad in (np.nan, np.inf, -np.inf):
            net = m.MLP([2, 3, 1])
            before = [p.copy() for p in net.params]
            y = np.zeros((4, 1))
            y[1, 0] = bad
            with self.assertRaises(ValueError):
                net.fit(np.ones((4, 2)), y, lr=0.1, steps=2)
            for b, p in zip(before, net.params):
                np.testing.assert_array_equal(b, p)

    def test_fit_rejects_non_finite_outside_sampled_batch(self):
        # The bad row is never drawn in the single step, so only the up-front
        # validation of the whole x/y can reject it.
        n, bs, seed = 10, 3, 5
        idx = set(np.random.default_rng(seed).choice(n, size=bs, replace=False).tolist())
        bad_row = min(set(range(n)) - idx)
        for which in ("x", "y"):
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(which=which, bad=bad):
                    net = m.MLP([1, 3, 1])
                    before = [p.copy() for p in net.params]
                    x = np.linspace(-1, 1, n).reshape(-1, 1)
                    y = x.copy()
                    (x if which == "x" else y)[bad_row, 0] = bad
                    with self.assertRaises(ValueError):
                        net.fit(x, y, lr=0.1, steps=1, batch_size=bs, seed=seed)
                    for b, p in zip(before, net.params):
                        np.testing.assert_array_equal(b, p)

    def test_loss_and_grads_rejects_non_finite_y(self):
        net = m.MLP([2, 3, 1])
        for bad in (np.nan, np.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                net.loss_and_grads(np.ones((2, 2)), np.array([[0.0], [bad]]))

    def test_sgd_step_overflow_is_atomic(self):
        # Finite grads and lr whose product overflows: reject, change nothing.
        net = m.MLP([1, 1])
        net.weights[0][:] = 1.0
        net.biases[0][:] = 0.0
        before = [p.copy() for p in net.params]
        with self.assertRaises(ValueError):
            net.sgd_step([np.array([[1.0]]), np.array([1e308])], 2.0)
        for b, p in zip(before, net.params):
            np.testing.assert_array_equal(b, p)

    def test_sgd_step_validates_grads_before_mutating(self):
        net = m.MLP([2, 3, 1])
        before = [p.copy() for p in net.params]
        good = [np.ones_like(p) for p in net.params]
        bad_cases = {
            "empty": [],
            "too_few": good[:-1],
            "too_many": good + [np.ones(1)],
            "wrong_shape_last": good[:-1] + [np.ones(5)],
            "nan_last": good[:-1] + [np.array([np.nan])],
            "inf_first": [np.full_like(good[0], np.inf)] + good[1:],
        }
        for name, grads in bad_cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                net.sgd_step(grads, 0.1)
            for b, p in zip(before, net.params):  # nothing changed, even partially
                np.testing.assert_array_equal(b, p)
        net.sgd_step(good, 0.1)
        for b, p in zip(before, net.params):
            np.testing.assert_allclose(p, b - 0.1)

    def test_numerical_grads_restores_params_and_validates_eps(self):
        net = m.MLP([2, 3, 1])
        before = [p.copy() for p in net.params]
        x = np.ones((2, 2))
        for eps in (0.0, -1e-6, float("nan"), float("inf")):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                m.numerical_grads(net, x, np.zeros((2, 1)), eps=eps)
        with self.assertRaises(ValueError):  # loss fails (shape mismatch) mid-loop
            m.numerical_grads(net, x, np.zeros((3, 1)))
        for b, p in zip(before, net.params):
            np.testing.assert_array_equal(b, p)


class TestLossMagnitude(unittest.TestCase):
    """R3-01: no false infinite loss; unsupported magnitudes are rejected."""

    POLICIES = ({"all": "ignore"}, {"all": "warn"}, {"all": "raise"})

    @staticmethod
    def _zero_net():
        net = m.MLP([1, 1])
        net.weights[0][:] = 0.0
        net.biases[0][:] = 0.0
        return net

    @staticmethod
    def _decimal_mean_sq(diffs):
        import decimal
        with decimal.localcontext() as ctx:
            ctx.prec = 100
            vals = [decimal.Decimal.from_float(float(d)) for d in diffs]
            return sum(v * v for v in vals) / len(vals)

    def test_representable_mean_matches_decimal_oracle(self):
        for pol in self.POLICIES:
            for y in (1e154, 1.3e154, 5e153):  # mean <= float64 max (~1.797e308)
                with self.subTest(policy=pol, y=y), np.errstate(**pol):
                    net = self._zero_net()
                    yt = np.full((2, 1), y)
                    loss, grads = net.loss_and_grads(np.zeros((2, 1)), yt)
                    expect = float(self._decimal_mean_sq([y, y]))
                    self.assertTrue(np.isfinite(loss))
                    self.assertAlmostEqual(loss / expect, 1.0, delta=4e-16)
                    self.assertTrue(all(np.all(np.isfinite(g)) for g in grads))

    def test_mixed_magnitudes_match_decimal_oracle(self):
        diffs = [1e154, -1e154, 1e100, 3.0, 0.0, 2e154]
        yt = np.array(diffs).reshape(-1, 1)
        loss = m.mse(np.zeros_like(yt), yt)
        expect = float(self._decimal_mean_sq(diffs))
        self.assertAlmostEqual(loss / expect, 1.0, delta=1e-15)

    def test_nominal_mse_is_unchanged(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=(7, 3)), rng.normal(size=(7, 3))
        self.assertEqual(m.mse(a, b), float(np.mean((a - b) ** 2)))

    def test_out_of_range_loss_is_rejected(self):
        for pol in self.POLICIES:
            for y in (1.4e154, 1e155, 1e200, 1e308):
                with self.subTest(policy=pol, y=y), np.errstate(**pol):
                    net = self._zero_net()
                    before = [p.copy() for p in net.params]
                    yt = np.full((2, 1), y)
                    with self.assertRaises(ValueError):
                        net.loss_and_grads(np.zeros((2, 1)), yt)
                    with self.assertRaises(ValueError):
                        net.fit(np.zeros((2, 1)), yt, 0.01, 1)
                    for b, p in zip(before, net.params):
                        np.testing.assert_array_equal(b, p)

    def test_fit_accepts_representable_large_loss(self):
        for pol in self.POLICIES:
            net = self._zero_net()
            with np.errstate(**pol):
                hist = net.fit(np.zeros((2, 1)), np.full((2, 1), 1e154), 0.01, 1)
            self.assertTrue(all(np.isfinite(hist)))
            self.assertAlmostEqual(hist[0] / 1e308, 1.0, delta=1e-15)

    def test_multipass_nonfinite_loss_raises_without_history(self):
        x, y = np.ones((1, 1)), np.ones((1, 1))
        ref = self._zero_net()
        hist2 = ref.fit(x, y, 1e80, 2)  # first two passes are valid and finite
        self.assertTrue(all(np.isfinite(hist2)))
        net = self._zero_net()
        with self.assertRaises(ValueError):  # third pass loss exceeds float64
            net.fit(x, y, 1e80, 3)
        # Earlier valid steps are NOT rolled back; the invalid step is not applied.
        for a, b in zip(ref.params, net.params):
            np.testing.assert_array_equal(a, b)


class TestUnderflowAndGradientGuards(unittest.TestCase):
    """R4-01/02/03: lower float64 boundary, ambient-errstate independence."""

    POLICIES = TestLossMagnitude.POLICIES
    SUBNORMAL_MIN = 5e-324  # 2**-1074

    def test_representable_subnormal_mse_is_not_a_false_zero(self):
        # Exact mean rounds to the smallest subnormal although each square is
        # below it (Fraction oracle on the exact binary values).
        for ys in ([2e-162, 1.4e-162], [2.3e-162, 1.2e-162]):
            exact = sum(Fraction(v) ** 2 for v in ys) / len(ys)
            self.assertEqual(float(exact), self.SUBNORMAL_MIN)
            yt = np.array(ys).reshape(-1, 1)
            for pol in TestLossMagnitude.POLICIES:
                with self.subTest(ys=ys, policy=pol), np.errstate(**pol):
                    self.assertEqual(m.mse(np.zeros_like(yt), yt), self.SUBNORMAL_MIN)
                    net = TestLossMagnitude._zero_net()
                    hist = net.fit(np.zeros((2, 1)), yt, 0.01, 1)
                    self.assertEqual(hist, [self.SUBNORMAL_MIN])

    def test_legitimate_zero_rounding_is_still_zero(self):
        yt = np.full((2, 1), 1e-170)  # exact mean ~1e-340 rounds to 0
        self.assertEqual(m.mse(np.zeros_like(yt), yt), 0.0)
        self.assertEqual(m.mse(np.zeros((2, 1)), np.zeros((2, 1))), 0.0)

    def test_sgd_underflow_is_independent_of_ambient_errstate(self):
        for pol in self.POLICIES:
            with self.subTest(policy=pol), np.errstate(**pol):
                net = TestLossMagnitude._zero_net()
                net.sgd_step([np.full((1, 1), 1e-160), np.full(1, 1e-160)], 1e-160)
                np.testing.assert_array_equal(net.weights[0], [[-1e-320]])
                np.testing.assert_array_equal(net.biases[0], [-1e-320])
                self.assertLess(net.biases[0][0], 0.0)  # subnormal, not flushed to 0
                net = TestLossMagnitude._zero_net()
                hist = net.fit(np.zeros((1, 1)), np.full((1, 1), 1e-100), 1e-250, 1)
                self.assertAlmostEqual(hist[0] / 1e-200, 1.0, delta=4e-16)

    def test_errstate_is_restored_after_calls(self):
        with np.errstate(under="raise", over="warn"):
            net = TestLossMagnitude._zero_net()
            net.sgd_step([np.ones((1, 1)), np.ones(1)], 0.1)
            m.mse(np.zeros((2, 1)), np.full((2, 1), 2e-162))
            self.assertEqual(np.geterr()["under"], "raise")
            self.assertEqual(np.geterr()["over"], "warn")

    def test_finite_loss_with_nonfinite_gradient_is_rejected(self):
        # x=1e308, y=2: loss is 4 but dW = -4e308 overflows.
        x, y = np.array([[1e308]]), np.array([[2.0]])
        for pol in TestLossMagnitude.POLICIES:
            with self.subTest(policy=pol), np.errstate(**pol):
                net = TestLossMagnitude._zero_net()
                before = [p.copy() for p in net.params]
                with self.assertRaises(ValueError):
                    net.loss_and_grads(x, y)
                with self.assertRaises(ValueError):
                    net.fit(x, y, 0.01, 1)
                for b, p in zip(before, net.params):
                    np.testing.assert_array_equal(b, p)


class TestSpanReference(unittest.TestCase):
    def test_values(self):
        self.assertEqual(span_width(800, 18, 1), (800 - 3 * 18) / 2)
        self.assertEqual(span_width(600, 15, 0), 570.0)

    def test_not_rounded(self):
        self.assertAlmostEqual(span_width(1000, 18, 2), (1000 - 72) / 3)
        self.assertNotEqual(span_width(1000, 18, 2), round(span_width(1000, 18, 2)))

    def test_independent_table_all_dividers(self):
        # Independent expected values (hand-derived, exact Fractions), n = 0..5.
        table = [
            (600, 15, 0, Fraction(570)),
            (800, 18, 1, Fraction(373)),
            (1000, 18, 2, Fraction(928, 3)),
            (1000, 20, 3, Fraction(225)),
            (1200, 18, 4, Fraction(1092, 5)),
            (1200, 25, 5, Fraction(1025, 6)),
        ]
        for w, t, n, want in table:
            with self.subTest(w=w, t=t, n=n):
                self.assertAlmostEqual(span_width(w, t, n), float(want), places=9)

    def test_conservation_invariant(self):
        # W == 2t + n*t + (n+1)*span for every n, including domain margins.
        for n in range(0, 6):
            for w, t in ((400, 12), (400, 25), (1200, 12), (1200, 25), (733.5, 15)):
                if w - (n + 2) * t <= 0:
                    with self.assertRaises(InvalidGeometry):
                        span_width(w, t, n)
                    continue
                with self.subTest(w=w, t=t, n=n):
                    s = Fraction(span_width(w, t, n))
                    total = 2 * Fraction(t) + n * Fraction(t) + (n + 1) * s
                    self.assertLess(abs(total - Fraction(w)), Fraction(1, 10**9))

    def test_margin_boundary(self):
        self.assertAlmostEqual(span_width(36.5, 18, 0), 0.5)
        with self.assertRaises(InvalidGeometry):
            span_width(36, 18, 0)  # exactly zero span
        with self.assertRaises(InvalidGeometry):
            span_width(35.5, 18, 0)

    def test_in_domain_coherent_with_span_width_types(self):
        self.assertTrue(in_domain(400, 12, 0))
        self.assertTrue(in_domain(1200.0, 25.0, 5))
        for args in [(399.9, 18, 1), (1200.1, 18, 1), (800, 11.9, 1), (800, 25.1, 1),
                     (800, 18, -1), (800, 18, 6),
                     (800, 18, 1.5), (800, 18, True), (True, 18, 1), (800, True, 1),
                     (float("nan"), 18, 1), (800, float("inf"), 1), ("800", 18, 1)]:
            with self.subTest(args=args):
                self.assertFalse(in_domain(*args))
        # Domain is a provisional range only: the oracle itself still extrapolates.
        self.assertGreater(span_width(1600, 18, 1), 0)

    def test_invalid(self):
        for args in [(0, 18, 1), (-5, 18, 1), (500, 0, 1), (500, 18, -1), (500, 18, 1.5),
                     (36, 18, 0), (50, 18, 5), (float("nan"), 18, 1), (float("inf"), 18, 1),
                     (True, 18, 1), ("500", 18, 1)]:
            with self.subTest(args=args), self.assertRaises(InvalidGeometry):
                span_width(*args)


class TestFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = make_fixtures.build()

    def key(self, r):
        return (r["width_mm"], r["thickness_mm"], r["dividers"])

    def test_deterministic(self):
        a = hashlib.sha256(make_fixtures.serialise(make_fixtures.build())).hexdigest()
        b = hashlib.sha256(make_fixtures.serialise(make_fixtures.build())).hexdigest()
        self.assertEqual(a, b)

    def test_marked_provisional(self):
        self.assertIn("PROVISIONAL", self.fx["status"])
        self.assertEqual(self.fx["seed"], 3407)

    SPLITS = ["train", "val", "holdout_in_domain", "extrapolation"]

    def test_expected_cardinalities(self):
        for name, count in (("train", 400), ("val", 100), ("holdout_in_domain", 100),
                            ("extrapolation", 100), ("edge_cases", 6), ("invalid", 10)):
            self.assertEqual(len(self.fx[name]), count, name)

    def test_unique_within_split(self):
        for n in self.SPLITS + ["edge_cases"]:
            keys = [self.key(r) for r in self.fx[n]]
            self.assertEqual(len(keys), len(set(keys)), f"duplicates in {n}")

    def test_splits_disjoint(self):
        sets = {n: {self.key(r) for r in self.fx[n]} for n in self.SPLITS}
        for n, s in sets.items():
            self.assertTrue(s, f"{n} is empty")  # no vacuous pass
        for i, a in enumerate(self.SPLITS):
            for b in self.SPLITS[i + 1:]:
                self.assertFalse(sets[a] & sets[b], (a, b))

    def test_edge_cases_separate_and_cover_extremes(self):
        edge = {self.key(r) for r in self.fx["edge_cases"]}
        for n in self.SPLITS:
            self.assertFalse(edge & {self.key(r) for r in self.fx[n]}, n)
        (w0, w1), _, _ = DOMAIN.values()
        self.assertEqual({k[0] for k in edge}, {w0, w1})
        self.assertEqual({k[2] for k in edge}, {0, 5})
        self.assertEqual({k[1] for k in edge}, {12.0, 25.0})

    def test_in_domain_split_coverage(self):
        # Every divider count and thickness is exercised in the training split.
        train = self.fx["train"]
        self.assertEqual({r["dividers"] for r in train}, set(range(0, 6)))
        self.assertEqual({r["thickness_mm"] for r in train}, set(make_fixtures.THICKNESSES))
        for r in self.fx["extrapolation"]:
            self.assertLessEqual(r["width_mm"], DOMAIN["width_mm"][1] + 400.0)

    def test_sampling_grid_and_extrapolation_axis(self):
        # All drawn splits use the declared grid; extrapolation leaves only width.
        w1 = DOMAIN["width_mm"][1]
        for name in self.SPLITS:
            for r in self.fx[name]:
                with self.subTest(split=name, row=r):
                    self.assertIn(r["thickness_mm"], make_fixtures.THICKNESSES)
                    self.assertIs(type(r["dividers"]), int)
                    self.assertIn(r["dividers"], range(0, 6))
                    self.assertEqual(r["width_mm"] * 2, int(r["width_mm"] * 2))  # 0.5 mm grid
        extrap = self.fx["extrapolation"]
        for r in extrap:
            self.assertGreater(r["width_mm"], w1)
            self.assertTrue(in_domain(w1, r["thickness_mm"], r["dividers"]), r)
        self.assertEqual({r["thickness_mm"] for r in extrap}, set(make_fixtures.THICKNESSES))
        self.assertEqual({r["dividers"] for r in extrap}, set(range(0, 6)))

    def test_custom_counts_keep_edge_cases_disjoint(self):
        # Reproduced in REV11-R2: n_train=8000 used to draw (400.0, 25.0, 5) into train.
        fx = make_fixtures.build(n_train=8000)
        self.assertEqual(len(fx["train"]), 8000)
        edge = {self.key(r) for r in fx["edge_cases"]}
        self.assertEqual(len(edge), 6)
        sets = {n: {self.key(r) for r in fx[n]} for n in self.SPLITS}
        for n, s in sets.items():
            self.assertFalse(edge & s, n)
        for i, a in enumerate(self.SPLITS):
            for b in self.SPLITS[i + 1:]:
                self.assertFalse(sets[a] & sets[b], (a, b))

    def test_invalid_counts_rejected(self):
        for kwargs in ({"n_train": -1}, {"n_val": 1.5}, {"n_holdout": True}, {"n_extrap": "1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_fixtures.build(**kwargs)

    def test_invalid_list_contents(self):
        reasons = [r["reason"] for r in self.fx["invalid"]]
        self.assertEqual(len(reasons), len(set(reasons)))
        for needed in ("width zero", "thickness negative", "non-integer dividers",
                       "panels consume whole width", "NaN width", "inf width"):
            self.assertIn(needed, reasons)

    def test_labels_match_independent_oracle(self):
        # Exact-rational oracle written separately from span_reference.span_width.
        def oracle(w, t, n):
            return (Fraction(w) - (n + 2) * Fraction(t)) / (n + 1)

        for name in self.SPLITS + ["edge_cases"]:
            for r in self.fx[name]:
                want = oracle(r["width_mm"], r["thickness_mm"], r["dividers"])
                self.assertGreater(want, 0)
                self.assertLess(abs(Fraction(r["span_mm"]) - want), Fraction(1, 10**9), (name, r))

    def test_domains_and_targets(self):
        for n in ("train", "val", "holdout_in_domain", "edge_cases"):
            for r in self.fx[n]:
                self.assertTrue(in_domain(*self.key(r)), (n, r))
        for r in self.fx["extrapolation"]:
            self.assertGreater(r["width_mm"], DOMAIN["width_mm"][1])
        for n in ("train", "val", "holdout_in_domain", "extrapolation", "edge_cases"):
            for r in self.fx[n]:
                self.assertEqual(r["span_mm"], span_width(*self.key(r)))

    def test_invalid_cases_rejected(self):
        for r in self.fx["invalid"]:
            w, t = r["width_mm"], r["thickness_mm"]
            w = float(w) if isinstance(w, str) else w
            t = float(t) if isinstance(t, str) else t
            with self.subTest(reason=r["reason"]), self.assertRaises(InvalidGeometry):
                span_width(w, t, r["dividers"])


if __name__ == "__main__":
    unittest.main()
