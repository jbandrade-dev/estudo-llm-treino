"""Benchmark pareado e IC por bootstrap (diagnóstico; o gate Clopper–Pearson é da #25)."""

import math
import unittest

from harness.eval import paired


class BootstrapTests(unittest.TestCase):
    def test_rate_ci_contains_point_and_is_deterministic(self):
        vals = [1] * 80 + [0] * 20
        a = paired.bootstrap_rate_ci(vals, seed=1)
        b = paired.bootstrap_rate_ci(vals, seed=1)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["rate"], 0.8)
        self.assertLess(a["ci_low"], 0.8)
        self.assertGreater(a["ci_high"], 0.8)
        self.assertTrue(0.65 < a["ci_low"] < 0.75 and 0.85 < a["ci_high"] < 0.9, a)

    def test_all_success_ci_degenerate(self):
        a = paired.bootstrap_rate_ci([1] * 50)
        self.assertEqual((a["ci_low"], a["ci_high"]), (1.0, 1.0))

    def test_paired_difference_and_discordant(self):
        ids = ["c%03d" % i for i in range(100)]
        a = {i: 1 if k < 70 else 0 for k, i in enumerate(ids)}
        b = {i: 1 if k < 85 else 0 for k, i in enumerate(ids)}
        r = paired.paired_compare(a, b, label_a="base", label_b="lora")
        self.assertAlmostEqual(r["difference"], 0.15)
        self.assertEqual(r["discordant"], {"only_base_correct": 0, "only_lora_correct": 15})
        self.assertGreater(r["ci_low"], 0)

    def test_identical_systems_zero_width(self):
        a = {str(i): i % 2 for i in range(40)}
        r = paired.paired_compare(a, dict(a))
        self.assertEqual((r["difference"], r["ci_low"], r["ci_high"]), (0, 0, 0))

    def test_mutation_mismatched_ids_refused(self):
        a = {"x": 1, "y": 0}
        with self.assertRaises(paired.PairingError):
            paired.paired_compare(a, {"x": 1, "z": 0})
        with self.assertRaises(paired.PairingError):
            paired.paired_compare({}, {})
        with self.assertRaises(paired.PairingError):
            paired.paired_compare({"x": 2}, {"x": 1})

    def test_bpb_ci(self):
        docs = [(math.log(2) * 10, 10)] * 30 + [(math.log(2) * 30, 10)] * 10
        r = paired.bootstrap_bpb_ci(docs, seed=7)
        self.assertAlmostEqual(r["bpb"], 1.5)
        self.assertLess(r["ci_low"], 1.5)
        self.assertGreater(r["ci_high"], 1.5)
        with self.assertRaises(ValueError):
            paired.bootstrap_bpb_ci([(1.0, 0)])

    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            paired.bootstrap_rate_ci([1, 0], n_resamples=10)
        with self.assertRaises(ValueError):
            paired.bootstrap_rate_ci([1, 0], level=0.3)
        with self.assertRaises(ValueError):
            paired.bootstrap_rate_ci([])


if __name__ == "__main__":
    unittest.main()
