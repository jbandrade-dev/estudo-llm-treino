"""Clopper–Pearson unilateral exato 95%: formas fechadas, fronteiras dos alvos do ADR-0003 e referência independente."""

import math
import unittest
from fractions import Fraction

from harness.eval.statistical import clopper_pearson as cp

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # _reference em discover -s tests e -s tests/science/...

from _reference import ref_lower_bound, ref_max_failures, ref_meets, tail_successes


class ClosedFormTests(unittest.TestCase):
    def test_all_successes_is_alpha_root(self):
        for n in (1, 7, 100, 117, 132, 600, 951, 1200):
            self.assertAlmostEqual(cp.lower_bound(n, n), 0.05 ** (1 / n), places=14, msg=n)
            self.assertAlmostEqual(cp.failure_upper_bound(n, n), 1 - 0.05 ** (1 / n), places=14, msg=n)

    def test_zero_successes_is_zero(self):
        for n in (1, 10, 1200):
            self.assertEqual(cp.lower_bound(0, n), 0.0)
            self.assertEqual(cp.failure_upper_bound(0, n), 1.0)
            self.assertFalse(cp.meets_target(0, n, "0.5"))

    def test_n1_k1(self):
        self.assertAlmostEqual(cp.lower_bound(1, 1), 0.05, places=15)

    def test_lower_bound_solves_tail_equation(self):
        # P(X >= k | L) = alpha, avaliado pela rota de referência (lado dos acertos)
        for k, n in ((1, 2), (3, 5), (9, 10), (95, 100), (590, 600)):
            lb = cp.lower_bound(k, n)
            self.assertAlmostEqual(float(tail_successes(k, n, Fraction(lb))), 0.05, places=9, msg=(k, n))

    def test_upper_tail_exact_matches_reference(self):
        for k, n, p in ((0, 5, "1/3"), (5, 5, "1/3"), (3, 9, "7/10"), (50, 60, "0.9"), (1, 1, "0.995")):
            self.assertEqual(cp.upper_tail_exact(k, n, Fraction(p)), tail_successes(k, n, Fraction(p)), (k, n, p))


class AdrNumbersTests(unittest.TestCase):
    """Números do ADR-0003 e da referência preparatória da issue (comentário de 29/11, base d5000af)."""

    def test_full_test_max_failures(self):
        self.assertEqual(cp.max_failures(1200, "0.995"), 1)   # JSON
        self.assertEqual(cp.max_failures(1200, "0.99"), 6)    # ação
        self.assertEqual(cp.max_failures(951, "0.98"), 11)    # args / equivalência

    def test_boundaries_one_in_one_out(self):
        for n, target, f in ((1200, "0.995", 1), (1200, "0.99", 6), (951, "0.98", 11)):
            self.assertTrue(cp.meets_target(n - f, n, target), (n, target, f))
            self.assertFalse(cp.meets_target(n - f - 1, n, target), (n, target, f + 1))
            self.assertGreaterEqual(cp.lower_bound(n - f, n), float(Fraction(target)))
            self.assertLess(cp.lower_bound(n - f - 1, n), float(Fraction(target)))

    def test_smoke_100_insufficient_for_99(self):
        self.assertFalse(cp.meets_target(100, 100, "0.99"))
        self.assertEqual(cp.max_failures(100, "0.99"), -1)
        self.assertAlmostEqual(100 * cp.lower_bound(100, 100), 97.0487, places=3)

    def test_600_zero_failures_meets_995(self):
        self.assertTrue(cp.meets_target(600, 600, "0.995"))
        self.assertFalse(cp.meets_target(599, 600, "0.995"))
        self.assertEqual(cp.max_failures(600, "0.995"), 0)

    def test_classes_ask_reject_never_reach_99(self):
        self.assertAlmostEqual(100 * cp.lower_bound(117, 117), 97.47, places=2)
        self.assertAlmostEqual(100 * cp.lower_bound(132, 132), 97.76, places=2)
        self.assertFalse(cp.meets_target(117, 117, "0.99"))
        self.assertFalse(cp.meets_target(132, 132, "0.99"))

    def test_min_n_zero_failures(self):
        self.assertEqual(cp.min_n_zero_failures("0.995"), 598)
        self.assertEqual(cp.min_n_zero_failures("0.99"), 299)
        self.assertEqual(cp.min_n_zero_failures("0.98"), 149)
        self.assertEqual(cp.min_n_zero_failures(Fraction(1, 2), Fraction(1, 4)), 2)  # igualdade t^n = alfa passa
        self.assertEqual(cp.min_n_zero_failures(Fraction(1, 2), Fraction(1, 4) - Fraction(1, 10 ** 9)), 3)
        for t in ("0.995", "0.99", "0.98", "0.5", "0.9"):
            n = cp.min_n_zero_failures(t)
            self.assertTrue(cp.meets_target(n, n, t), t)
            self.assertFalse(cp.meets_target(n - 1, n - 1, t), t)

    def test_one_sided_not_two_sided(self):
        # Bilateral 95% (alfa 2,5% por lado) admitiria 5 falhas de ação, não 6: o default tem de ser unilateral 5%.
        self.assertEqual(cp.max_failures(1200, "0.99", alpha="0.025"), 5)
        self.assertEqual(cp.ALPHA, Fraction(1, 20))


class ReferenceAgreementTests(unittest.TestCase):
    def test_bound_sweep_small_n(self):
        for n in (1, 2, 5, 13, 40):
            for k in range(0, n + 1):
                ref = float(ref_lower_bound(k, n))
                self.assertAlmostEqual(cp.lower_bound(k, n), ref, places=10, msg=(k, n))

    def test_bound_near_full_test(self):
        for n in (600, 951, 1200):
            for f in (0, 1, 2, 6, 7, 11, 12):
                ref = float(ref_lower_bound(n - f, n, bits=40))
                self.assertAlmostEqual(cp.lower_bound(n - f, n), ref, delta=2e-11, msg=(n, f))

    def test_decision_sweep(self):
        for n in (10, 37, 150, 300):
            for t in ("0.5", "0.9", "0.98", "0.99"):
                for k in range(max(0, n - 12), n + 1):
                    self.assertEqual(cp.meets_target(k, n, t), ref_meets(k, n, t), (k, n, t))

    def test_max_failures_reference(self):
        for n, t in ((1200, "0.995"), (1200, "0.99"), (951, "0.98"), (600, "0.995"), (100, "0.99"), (300, "0.98")):
            self.assertEqual(cp.max_failures(n, t), ref_max_failures(n, t), (n, t))

    def test_float_bound_consistent_with_exact_decision(self):
        for n in (149, 299, 598, 951, 1200):
            for f in range(0, 15):
                lb = cp.lower_bound(n - f, n)
                for t in ("0.98", "0.99", "0.995"):
                    tf = float(Fraction(t))
                    if abs(lb - tf) > 1e-12:
                        self.assertEqual(cp.meets_target(n - f, n, t), lb >= tf, (n, f, t))

    def test_monotone(self):
        prev = -1.0
        for k in range(0, 201):
            lb = cp.lower_bound(k, 200)
            self.assertGreater(lb, prev) if k else self.assertEqual(lb, 0.0)
            prev = lb
        self.assertGreater(cp.lower_bound(500, 500), cp.lower_bound(499, 499))


class ExactBoundaryTests(unittest.TestCase):
    def test_equality_passes(self):
        # P(X >= 1 | n = 1, p) = p: com alvo = alfa a cauda é exatamente alfa e L = alvo, logo passa.
        self.assertTrue(cp.meets_target(1, 1, Fraction(1, 20)))
        self.assertFalse(cp.meets_target(1, 1, Fraction(1, 20) + Fraction(1, 10 ** 30)))
        # n=2, k=2: L = sqrt(alfa); alvo racional p com p^2 = alfa exige alfa quadrado perfeito
        self.assertTrue(cp.meets_target(2, 2, Fraction(1, 4), alpha=Fraction(1, 16)))
        self.assertFalse(cp.meets_target(2, 2, Fraction(1, 4) + Fraction(1, 10 ** 20), alpha=Fraction(1, 16)))

    def test_float_target_refused(self):
        with self.assertRaises(cp.StatError):
            cp.meets_target(10, 10, 0.995)
        with self.assertRaises(cp.StatError):
            cp.max_failures(10, 0.9)

    def test_invalid_inputs(self):
        for k, n in ((-1, 5), (6, 5), (1, -1)):
            with self.assertRaises(cp.StatError):
                cp.lower_bound(k, n)
        with self.assertRaises(cp.StatError):
            cp.lower_bound(0, 0)
        with self.assertRaises(cp.StatError):
            cp.lower_bound(True, 3)
        with self.assertRaises(cp.StatError):
            cp.lower_bound(2.0, 3)
        for t in ("0", "1", "1.5", "-0.1", "abc"):
            with self.assertRaises(cp.StatError):
                cp.meets_target(5, 5, t)
        self.assertFalse(cp.meets_target(0, 0, "0.5"))


if __name__ == "__main__":
    unittest.main()
