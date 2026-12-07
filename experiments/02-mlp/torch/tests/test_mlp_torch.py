"""Tests for the 02B PyTorch slice (issue #12). stdlib unittest.

Torch-free tests always run (CI has no torch): metrics, normaliser, selection,
gate and a full re-check of the committed report (weights replayed in NumPy).
Tests that need torch are skipped when the real package is absent.

Run (from repo root):
  python -m unittest discover -s experiments/02-mlp/torch/tests -v
"""
import copy
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Only the slice directory itself goes on sys.path; never experiments/02-mlp,
# whose "numpy"/"torch" subdirectories would shadow the real packages.
SLICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SLICE))

import numpy as np  # noqa: E402

import mlp_common as mc  # noqa: E402

REPORT = SLICE.parent / "reports" / "02b_torch_report.json"


def _real_torch_available() -> bool:
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:  # absent, or a bare namespace directory
        return False
    import torch
    return hasattr(torch, "nn")


HAS_TORCH = _real_torch_available()
needs_torch = unittest.skipUnless(HAS_TORCH, "real torch not installed (CI is torch-free)")


class TestMetrics(unittest.TestCase):
    def test_hand_computed(self):
        m = mc.error_metrics([1.0, 2.0, 4.0, 0.0], [1.0, 1.0, 1.0, 1.0])  # errors 0,1,3,1
        self.assertEqual(m["n"], 4)
        self.assertTrue(m["finite"])
        self.assertEqual(m["mae"], 1.25)
        self.assertAlmostEqual(m["rmse"], math.sqrt(11 / 4), places=15)
        self.assertEqual(m["max"], 3.0)
        # numpy linear p95 over sorted [0,1,1,3]: position 0.95*3 = 2.85 -> 1 + 0.85*2
        self.assertAlmostEqual(m["p95"], 2.7, places=12)

    def test_non_finite_prediction_is_a_failure_not_dropped(self):
        m = mc.error_metrics([1.0, float("nan")], [1.0, 1.0])
        self.assertEqual(m["n"], 2)
        self.assertFalse(m["finite"])
        self.assertIsNone(m["mae"])
        self.assertFalse(mc.gate(m))

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            mc.error_metrics([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            mc.error_metrics([], [])

    def test_gate_boundaries(self):
        base = {"finite": True, "mae": 0.1, "max": 0.5}
        self.assertTrue(mc.gate(base))
        self.assertFalse(mc.gate({**base, "mae": 0.1000001}))
        self.assertFalse(mc.gate({**base, "max": 0.5000001}))
        self.assertFalse(mc.gate({**base, "finite": False}))


class TestNormalizer(unittest.TestCase):
    def test_fit_uses_given_rows_only(self):
        x = np.array([[400.0, 12.0, 0.0], [600.0, 18.0, 2.0], [800.0, 24.0, 4.0]])
        y = np.array([[10.0], [20.0], [30.0]])
        n = mc.Normalizer.fit("standard", x, y)
        np.testing.assert_allclose(n.x_mean, [600.0, 18.0, 2.0])
        np.testing.assert_allclose(n.x_std, x.std(axis=0))
        self.assertEqual(n.y_mean, 20.0)
        np.testing.assert_allclose(n.y_inv(n.y(y)), y)
        np.testing.assert_allclose(n.x(x).mean(axis=0), 0.0, atol=1e-12)

    def test_none_is_identity(self):
        x = np.array([[400.0, 12.0, 0.0], [600.0, 18.0, 2.0]])
        n = mc.Normalizer.fit("none", x, np.array([[1.0], [2.0]]))
        np.testing.assert_array_equal(n.x(x), x)
        np.testing.assert_array_equal(n.y_inv(np.array([[3.0]])), [[3.0]])

    def test_round_trip_and_invalid(self):
        n = mc.Normalizer("standard", [1, 2, 3], [1, 1, 1], 5.0, 2.0)
        self.assertEqual(mc.Normalizer.from_dict(n.to_dict()).to_dict(), n.to_dict())
        with self.assertRaises(ValueError):
            mc.Normalizer("minmax", [0, 0, 0], [1, 1, 1], 0.0, 1.0)
        with self.assertRaises(ValueError):
            mc.Normalizer("standard", [0, 0, 0], [1, 0, 1], 0.0, 1.0)
        with self.assertRaises(ValueError):
            mc.Normalizer("standard", [0, 0, float("nan")], [1, 1, 1], 0.0, 1.0)
        with self.assertRaises(ValueError):
            mc.Normalizer.fit("standard", np.zeros((1, 3)), np.zeros((1, 1)))


class TestSelection(unittest.TestCase):
    @staticmethod
    def _run(rid, hidden, norm, seed, val_mae, hold_mae):
        return {"run_id": rid, "hidden": hidden, "normalization": norm, "seed": seed,
                "metrics": {"val": {"mae": val_mae}, "holdout_in_domain": {"mae": hold_mae}}}

    def test_val_only(self):
        runs = [self._run("a", 64, "standard", 1, 0.5, 0.01), self._run("b", 16, "standard", 1, 0.4, 9.0)]
        self.assertEqual(mc.select_run(runs)["run_id"], "b")  # holdout ignored

    def test_ties_and_missing(self):
        runs = [self._run("a", 64, "standard", 1, 0.4, 0), self._run("b", 32, "none", 1, 0.4, 0),
                self._run("c", 32, "standard", 2, 0.4, 0), self._run("d", 32, "standard", 1, 0.4, 0),
                self._run("e", 16, "standard", 1, None, 0)]
        self.assertEqual(mc.select_run(runs)["run_id"], "d")
        with self.assertRaises(ValueError):
            mc.select_run([])


class TestFixturesAndLayout(unittest.TestCase):
    def test_splits_shapes_and_formula(self):
        s = mc.load_splits()
        self.assertEqual({k: len(v[1]) for k, v in s.items()},
                         {"train": 400, "val": 100, "holdout_in_domain": 100, "extrapolation": 100,
                          "edge_cases": 6})
        x, y = s["holdout_in_domain"]
        i = 7
        self.assertEqual(y[i, 0], (x[i, 0] - (x[i, 2] + 2) * x[i, 1]) / (x[i, 2] + 1))

    def test_no_package_markers_that_could_shadow(self):
        # The directories are named like real packages; an __init__.py would make
        # them shadow numpy/torch whenever experiments/02-mlp is on sys.path.
        for name in ("torch", "numpy"):
            self.assertFalse((SLICE.parent / name / "__init__.py").exists(), name)

    def test_namespace_directory_is_not_mistaken_for_torch(self):
        # ci_runner puts experiments/02-mlp on PYTHONPATH; without real torch,
        # "import torch" would then find this directory as a namespace package.
        old = list(sys.path)
        saved = sys.modules.pop("torch", None)
        try:
            sys.path.insert(0, str(SLICE.parent))
            spec = importlib.util.find_spec("torch")
            if spec is not None and spec.origin is None:
                self.assertIn(str(SLICE), [str(Path(p)) for p in spec.submodule_search_locations])
                self.assertFalse(HAS_TORCH and spec.origin is None)
        finally:
            sys.path[:] = old
            if saved is not None:
                sys.modules["torch"] = saved


class TestCommittedReport(unittest.TestCase):
    """Re-checks the committed report without torch (this is what CI runs)."""

    @classmethod
    def setUpClass(cls):
        cls.rep = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_validates(self):
        self.assertEqual(mc.validate_report(self.rep), [])

    def test_full_grid_and_budget(self):
        p = self.rep["protocol"]["grid"]
        self.assertEqual((p["hidden"], p["depth"], p["normalization"], p["seeds"]),
                         ([16, 32, 64], 2, ["standard", "none"], [3407, 3408, 3409]))
        got = {(r["hidden"], r["normalization"], r["seed"]) for r in self.rep["runs"]}
        self.assertEqual(len(self.rep["runs"]), 18)
        self.assertEqual(len(got), 18)
        self.assertFalse(self.rep["budget_stop"])
        self.assertLessEqual(self.rep["total_seconds"], 900)
        self.assertFalse(self.rep["protocol"]["limits"]["gpu"])
        self.assertEqual(self.rep["environment"]["device"], "cpu")
        for r in self.rep["runs"]:
            self.assertEqual(r["training"]["steps_done"], p["steps"], r["run_id"])
            self.assertEqual(r["training"]["stopped_by"], "steps", r["run_id"])

    def test_summary_matches_report(self):
        md = (REPORT.parent / "02b_torch_report.md").read_text(encoding="utf-8")
        import hashlib
        self.assertIn(hashlib.sha256(REPORT.read_bytes()).hexdigest(), md)
        self.assertIn(self.rep["selected"]["run_id"], md)
        self.assertIn("NÃO PASSOU" if not self.rep["gate"]["passed"] else "PASSOU", md)

    def _assert_tamper_caught(self, mutate, needle):
        rep = copy.deepcopy(self.rep)
        mutate(rep)
        problems = mc.validate_report(rep)
        self.assertTrue(any(needle in p for p in problems), problems)

    def _sel(self, rep):
        return next(r for r in rep["runs"] if r["run_id"] == rep["selected"]["run_id"])

    def test_tamper_metric(self):
        def m(rep):
            rep["runs"][0]["metrics"]["holdout_in_domain"]["mae"] *= 0.5
        self._assert_tamper_caught(m, "holdout_in_domain.mae")

    def test_tamper_prediction(self):
        def m(rep):
            self._sel(rep)["predictions"]["holdout_in_domain"][3] += 1e-3
        self._assert_tamper_caught(m, "do not reproduce holdout_in_domain")

    def test_tamper_weight(self):
        def m(rep):
            rep["selected"]["layers"][-1]["bias"][0] += 1e-3
        self._assert_tamper_caught(m, "do not reproduce")

    def test_tamper_selection(self):
        def m(rep):
            other = max(rep["runs"], key=lambda r: r["metrics"]["val"]["mae"])
            rep["selected"]["run_id"] = other["run_id"]
        self._assert_tamper_caught(m, "val rule picks")

    def test_tamper_gate(self):
        def m(rep):
            rep["gate"]["passed"] = not rep["gate"]["passed"]
        self._assert_tamper_caught(m, "gate.passed")

    def test_tamper_normalizer_leak(self):
        def m(rep):
            s = mc.load_splits()
            x = np.concatenate([s["train"][0], s["holdout_in_domain"][0]])
            y = np.concatenate([s["train"][1], s["holdout_in_domain"][1]])
            rep["runs"][0]["normalizer"] = mc.Normalizer.fit(rep["runs"][0]["normalization"], x, y).to_dict()
        rep0 = self.rep["runs"][0]
        self.assertEqual(rep0["normalization"], "standard")
        self._assert_tamper_caught(m, "train-only fit")

    def test_tamper_fixture_hash_and_flags(self):
        self._assert_tamper_caught(lambda r: r.update(fixtures_sha256="0" * 64), "fixtures_sha256")
        self._assert_tamper_caught(lambda r: r.update(trained_on_holdout="false"), "trained_on_holdout")

    def test_tamper_truncated_predictions(self):
        def m(rep):
            rep["runs"][1]["predictions"]["extrapolation"].pop()
        self._assert_tamper_caught(m, "has 99 predictions")


@needs_torch
class TestTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlp_torch
        cls.mt = mlp_torch
        cls.torch = mlp_torch.torch
        sys.path.insert(0, str(mc.NUMPY_SLICE))
        import mlp_numpy
        cls.mn = mlp_numpy

    def test_cpu_only(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        model = self.mt.build_mlp(8)
        self.assertTrue(all(p.device.type == "cpu" and p.dtype == self.torch.float64
                            for p in model.parameters()))

    def test_parity_with_numpy_mlp_forward_and_grads(self):
        rng = np.random.default_rng(0)
        npm = self.mn.MLP([3, 8, 8, 1], seed=11)
        tm = self.mt.build_mlp(8, 2)
        self.mt.load_numpy_mlp_weights(tm, npm.weights, npm.biases)
        x = rng.normal(size=(17, 3))
        y = rng.normal(size=(17, 1))
        loss_np, grads_np = npm.loss_and_grads(x, y)
        xt = self.torch.as_tensor(x)
        loss_t = self.torch.mean((tm(xt) - self.torch.as_tensor(y)) ** 2)
        loss_t.backward()
        self.assertAlmostEqual(float(loss_t), loss_np, places=12)
        for lin, gw, gb in zip(self.mt.linear_layers(tm), grads_np[0::2], grads_np[1::2]):
            np.testing.assert_allclose(lin.weight.grad.numpy().T, gw, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(lin.bias.grad.numpy(), gb, rtol=1e-10, atol=1e-12)

    def test_export_replays_in_numpy(self):
        s = mc.load_splits()
        n = mc.Normalizer.fit("standard", *s["train"])
        model = self.mt.build_mlp(16, seed=5)
        x = s["val"][0]
        np.testing.assert_allclose(mc.numpy_forward(self.mt.export_layers(model), n, x),
                                   self.mt.predict_mm(model, n, x), rtol=1e-12, atol=1e-9)

    def _run(self, splits, seed=3407, steps=60):
        import run_grid
        return run_grid.run_one(splits, 16, 2, "standard", seed, steps, 1e-2, 60.0)[0]

    def test_deterministic(self):
        s = mc.load_splits()
        a, b = self._run(s), self._run(s)
        self.assertEqual(a["predictions"], b["predictions"])
        self.assertNotEqual(a["predictions"], self._run(s, seed=3408)["predictions"])

    def test_training_never_reads_eval_splits(self):
        s = mc.load_splits()
        poisoned = dict(s)
        for split in mc.EVAL_SPLITS:
            x, y = s[split]
            poisoned[split] = (x, y + 1e6)
        a, b = self._run(s), self._run(poisoned)
        self.assertEqual(a["training"]["final_loss"], b["training"]["final_loss"])
        self.assertEqual(a["predictions"], b["predictions"])
        self.assertEqual(a["normalizer"], b["normalizer"])
        self.assertLess(a["training"]["final_loss"], a["training"]["first_loss"])

    def test_wall_clock_ceiling(self):
        s = mc.load_splits()
        n = mc.Normalizer.fit("standard", *s["train"])
        log = self.mt.train(self.mt.build_mlp(8), n, *s["train"], steps=10_000, lr=1e-2, max_seconds=1e-9)
        self.assertEqual((log["stopped_by"], log["steps_done"]), ("max_seconds", 250))
        with self.assertRaises(ValueError):
            self.mt.train(self.mt.build_mlp(8), n, *s["train"], steps=0, lr=1e-2, max_seconds=1)

    def test_grid_smoke_writes_valid_report(self):
        import run_grid
        with tempfile.TemporaryDirectory() as d:
            rc = run_grid.main(["--out", d, "--steps", "30", "--seeds", "3407", "--hidden", "16",
                                "--normalization", "standard", "none"])
            self.assertEqual(rc, 0)
            rep = json.loads((Path(d) / run_grid.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(mc.validate_report(rep), [])
            self.assertTrue((Path(d) / run_grid.SUMMARY_NAME).is_file())


if __name__ == "__main__":
    unittest.main()
