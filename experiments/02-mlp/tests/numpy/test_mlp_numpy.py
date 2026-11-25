"""Tests for the NumPy MLP and span reference (issue #11). stdlib unittest; pytest also collects it.

Run (from repo root):
  python -m unittest discover -s experiments/02-mlp/tests/numpy -v
"""
import hashlib
import sys
import unittest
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


class TestSpanReference(unittest.TestCase):
    def test_values(self):
        self.assertEqual(span_width(800, 18, 1), (800 - 3 * 18) / 2)
        self.assertEqual(span_width(600, 15, 0), 570.0)

    def test_not_rounded(self):
        self.assertAlmostEqual(span_width(1000, 18, 2), (1000 - 72) / 3)
        self.assertNotEqual(span_width(1000, 18, 2), round(span_width(1000, 18, 2)))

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

    def test_splits_disjoint(self):
        names = ["train", "val", "holdout_in_domain", "extrapolation"]
        sets = [{self.key(r) for r in self.fx[n]} for n in names]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                self.assertFalse(sets[i] & sets[j], (names[i], names[j]))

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
