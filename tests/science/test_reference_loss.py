"""Referência independente de NLL t+1 e BPB contra valores em forma fechada."""

import math
import unittest

from harness.eval import reference as ref

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # _helpers em discover -s tests e -s tests/science

from _helpers import pre_shifted, random_batch


class ClosedFormTests(unittest.TestCase):
    def test_uniform_logits_give_log_vocab_per_token(self):
        logits = [[0.0] * 4 for _ in range(5)]
        s, n = ref.causal_nll(logits, [1, 2, 3, 0, 1])
        self.assertEqual(n, 4)  # labels[0] nunca é pontuado
        self.assertAlmostEqual(s, 4 * math.log(4), places=12)

    def test_known_distribution_t_plus_one(self):
        # p = [1/6, 2/6, 3/6] em toda posição; posição t pontua labels[t+1].
        row = [math.log(1), math.log(2), math.log(3)]
        s, n = ref.causal_nll([row, row, row], [-100, 0, 2])
        self.assertEqual(n, 2)
        self.assertAlmostEqual(s, math.log(6) + math.log(2), places=12)

    def test_label_mutation_same_position_changes_loss(self):
        row = [math.log(1), math.log(2), math.log(3)]
        good, _ = ref.causal_nll([row, row], [-100, 2])
        bad, _ = ref.causal_nll([row, row], [-100, 0])
        self.assertAlmostEqual(good, math.log(2), places=12)
        self.assertAlmostEqual(bad, math.log(6), places=12)

    def test_ignore_index_and_all_masked(self):
        s, n = ref.causal_nll([[0.0, 0.0]] * 3, [-100, -100, -100])
        self.assertEqual((s, n), (0.0, 0))
        with self.assertRaises(ref.ReferenceInputError):
            ref.batch_mean_nll([[[0.0, 0.0]] * 3], [[-100, -100, -100]])

    def test_double_shift_differs(self):
        _, labels, logits = random_batch()
        good, _ = ref.batch_mean_nll(logits, labels)
        bad, _ = ref.batch_mean_nll(logits, [pre_shifted(l) for l in labels])
        self.assertGreater(abs(good - bad), 1e-3)

    def test_token_mean_not_mean_of_means(self):
        row = [0.0, 0.0]
        s_short, n_short = ref.causal_nll([row, row], [0, 1])  # 1 token
        long_logits = [[0.0, 5.0]] * 5
        s_long, n_long = ref.causal_nll(long_logits, [0, 1, 1, 1, 1])  # 4 tokens
        mean, n = ref.batch_mean_nll([[row, row], long_logits], [[0, 1], [0, 1, 1, 1, 1]])
        self.assertEqual(n, 5)
        self.assertAlmostEqual(mean, (s_short + s_long) / 5, places=12)
        self.assertNotAlmostEqual(mean, (s_short / n_short + s_long / n_long) / 2, places=6)

    def test_rejects_bad_input(self):
        with self.assertRaises(ref.ReferenceInputError):
            ref.causal_nll([[0.0, 0.0]], [0, 1])
        with self.assertRaises(ref.ReferenceInputError):
            ref.causal_nll([[0.0, 0.0], [0.0, 0.0]], [0, 7])
        with self.assertRaises(ref.ReferenceInputError):
            ref.causal_nll([[float("nan"), 0.0], [0.0, 0.0]], [0, 1])


class BpbTests(unittest.TestCase):
    def test_bpb_closed_form(self):
        # 8 bytes, NLL total 8*ln2 nats => exatamente 1 bit por byte.
        self.assertAlmostEqual(ref.bits_per_byte(8 * math.log(2), 8), 1.0, places=12)

    def test_utf8_bytes_counts_accents_and_no_normalization(self):
        self.assertEqual(ref.utf8_bytes("mão"), 4)
        self.assertEqual(ref.utf8_bytes("a\r\nb"), 4)
        self.assertNotEqual(ref.utf8_bytes("é"), ref.utf8_bytes("é"))  # NFD x NFC: sem normalizar

    def test_corpus_is_ratio_of_sums(self):
        out = ref.corpus_bpb([(math.log(2) * 2, "ab"), (math.log(2) * 6, "cd")])
        self.assertEqual(out["bytes"], 4)
        self.assertAlmostEqual(out["bpb"], 2.0, places=12)

    def test_rejects_zero_bytes(self):
        with self.assertRaises(ref.ReferenceInputError):
            ref.bits_per_byte(1.0, 0)


if __name__ == "__main__":
    unittest.main()
