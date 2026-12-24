"""Testes sem torch da #19 (06C): schedule, lotes, janelas de avaliação, baselines, BPB, orçamento, dados e
relatórios commitados. Rodam no CI (que não tem torch).

  PYTHONPATH=.:experiments/06-transformer python -m unittest discover -s experiments/06-transformer/train/tests -v
"""
import json
import math
import sys
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
for p in (str(REPO), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from harness.compute.budget import JOB_SCHEMA  # noqa: E402
from harness.eval.reference import bits_per_byte  # noqa: E402
from model.config import PRESETS, count_params  # noqa: E402
from model.data_utils import ByteTokenizer  # noqa: E402
from train import baselines, batching, bpb, budget, schedule  # noqa: E402
from train.memory import static_train_bytes  # noqa: E402

REPORTS = EXP / "reports"


class ScheduleTest(unittest.TestCase):
    def test_warmup_peak_and_floor(self):
        lrs = [schedule.lr_at(s, 1.0, 10, 100, 0.1) for s in range(120)]
        self.assertAlmostEqual(lrs[0], 0.1)
        self.assertAlmostEqual(lrs[9], 1.0)
        self.assertAlmostEqual(lrs[10], 1.0)
        self.assertAlmostEqual(lrs[100], 0.1)
        self.assertAlmostEqual(lrs[119], 0.1)
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(lrs[10:], lrs[11:])))

    def test_invalid(self):
        for args in [(-1, 1.0, 1, 10), (0, 1.0, 1, 0), (0, -1.0, 1, 10)]:
            with self.assertRaises(ValueError):
                schedule.lr_at(*args)
        with self.assertRaises(ValueError):
            schedule.lr_at(0, 1.0, 1, 10, 1.5)


class BatchingTest(unittest.TestCase):
    def setUp(self):
        self.docs = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]
        self.stream = batching.build_stream(self.docs, eos_id=2)

    def test_stream_has_eos_after_each_doc(self):
        self.assertEqual(self.stream.dtype, np.uint16)
        self.assertEqual(self.stream.tolist(), [5, 6, 7, 2, 8, 9, 2, 10, 11, 12, 13, 2])

    def test_offsets_are_a_function_of_seed_and_step(self):
        a = batching.sample_offsets(3, 7, 1000, 16, 8)
        b = batching.sample_offsets(3, 7, 1000, 16, 8)
        c = batching.sample_offsets(3, 8, 1000, 16, 8)
        d = batching.sample_offsets(4, 7, 1000, 16, 8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(a, d))
        self.assertTrue(((a >= 0) & (a <= 1000 - 16 - 1)).all())

    def test_offsets_cover_last_window(self):
        offs = batching.sample_offsets(0, 0, 10, 8, 200)
        self.assertEqual(set(offs.tolist()), {0, 1})
        with self.assertRaises(ValueError):
            batching.sample_offsets(0, 0, 9, 8, 1)

    def test_batch_targets_are_next_tokens(self):
        stream = batching.build_stream([list(range(3, 200))], eos_id=2)
        idx, tgt = batching.make_batch(stream, 0, 5, 16, 4)
        self.assertEqual(idx.shape, (4, 16))
        np.testing.assert_array_equal(idx[:, 1:], tgt[:, :-1])
        np.testing.assert_array_equal(tgt, idx + 1)  # fluxo consecutivo

    def test_eval_windows_predict_each_token_once(self):
        docs = [list(range(3, 3 + n)) for n in (1, 4, 5, 9, 12)]
        for T in (1, 2, 4, 5, 16):
            wins = batching.eval_windows(docs, bos_id=1, seq_len=T)
            for d, ids in enumerate(docs):
                seq = [1] + ids
                tg = [t for dd, _, tgt in wins if dd == d for t in tgt]
                self.assertEqual(tg, ids)
            for d, inp, tgt in wins:
                self.assertEqual(len(inp), len(tgt))
                self.assertLessEqual(len(inp), T)
                seq = [1] + docs[d]
                start = seq.index(inp[0]) if inp[0] != 1 else 0
                self.assertEqual(seq[start:start + len(inp)], inp)
                self.assertEqual(seq[start + 1:start + 1 + len(tgt)], tgt)
                self.assertNotIn(1, tgt)

    def test_pad_windows(self):
        wins = batching.eval_windows([[5, 6, 7], [8]], bos_id=1, seq_len=4)
        idx, tgt, docs = batching.pad_windows(wins, pad_id=0)
        self.assertEqual(idx.tolist(), [[1, 5, 6], [1, 0, 0]])
        self.assertEqual(tgt.tolist(), [[5, 6, 7], [8, -100, -100]])
        self.assertEqual(docs.tolist(), [0, 1])


class BaselinesTest(unittest.TestCase):
    def setUp(self):
        self.V = 20
        rng = np.random.default_rng(0)
        self.stream = rng.integers(3, 12, size=500)

    def test_uniform(self):
        self.assertAlmostEqual(baselines.UniformLM(self.V).doc_nll([3, 4, 5]), 3 * math.log(self.V))

    def test_unigram_is_normalized_and_matches_counts(self):
        u = baselines.UnigramLM(self.stream, self.V, alpha=1.0)
        self.assertAlmostEqual(u.prob.sum(), 1.0)
        c = np.bincount(self.stream, minlength=self.V)
        self.assertAlmostEqual(u.prob[5], (c[5] + 1) / (500 + self.V))
        self.assertAlmostEqual(u.doc_nll([5, 5]), -2 * math.log(u.prob[5]))
        self.assertEqual(u.doc_nll([]), 0.0)

    def test_bigram_rows_sum_to_one_and_bos_backs_off(self):
        b = baselines.BigramLM(self.stream, self.V, k=3.0)
        for prev in (1, 4, 7, 19):
            total = sum(math.exp(-(b.doc_nll([prev, w], bos_id=1) - b.doc_nll([prev], bos_id=1)))
                        for w in range(self.V))
            self.assertAlmostEqual(total, 1.0, places=9)
        self.assertAlmostEqual(b.doc_nll([7], bos_id=1), -math.log(b.unigram.prob[7]))

    def test_bigram_matches_formula(self):
        s = np.array([3, 4, 3, 4, 3, 5])
        b = baselines.BigramLM(s, 8, k=2.0)
        u = b.unigram.prob
        p = (2 + 2.0 * u[4]) / (3 + 2.0)  # c(3,4)=2, c(3)=3
        self.assertAlmostEqual(b.doc_nll([3, 4], bos_id=1) - b.doc_nll([3], bos_id=1), -math.log(p))

    def test_bigram_beats_unigram_on_structured_text(self):
        tok = ByteTokenizer()
        text = "a viga de aço suporta a carga. " * 50
        s = batching.build_stream([tok.encode(text)], tok.eos_id)
        u = baselines.UnigramLM(s, tok.vocab_size)
        b = baselines.BigramLM(s, tok.vocab_size, unigram=u)
        doc = tok.encode("a viga de aço suporta a carga.")
        self.assertLess(b.doc_nll(doc), u.doc_nll(doc))


class BpbTest(unittest.TestCase):
    def test_corpus_bpb_is_ratio_of_sums(self):
        r = bpb.corpus_bpb([10.0, 20.0], [100, 50], n_resamples=200)
        self.assertAlmostEqual(r["bpb"], 30.0 / (math.log(2) * 150))
        self.assertEqual(r["bytes"], 150)
        self.assertLessEqual(r["ci_low"], r["bpb"])
        self.assertGreaterEqual(r["ci_high"], r["bpb"])

    def test_paired_difference(self):
        a, b, nb = [10.0, 12.0, 8.0], [9.0, 11.0, 9.0], [40, 50, 30]
        r = bpb.paired_bpb(a, b, nb, label_a="base", label_b="model", n_resamples=300)
        self.assertAlmostEqual(r["difference"], bits_per_byte(29.0, 120) - bits_per_byte(30.0, 120))
        self.assertAlmostEqual(r["bpb_base"], bits_per_byte(30.0, 120))
        self.assertEqual(r["docs_where_model_better"], 2)
        self.assertLessEqual(r["ci_low"], r["ci_high"])

    def test_identical_systems_have_zero_interval(self):
        r = bpb.paired_bpb([3.0, 4.0], [3.0, 4.0], [10, 20], n_resamples=100)
        self.assertEqual((r["difference"], r["ci_low"], r["ci_high"]), (0.0, 0.0, 0.0))

    def test_pairing_errors(self):
        with self.assertRaises(bpb.PairingError):
            bpb.paired_bpb([1.0], [1.0, 2.0], [5, 5])
        with self.assertRaises(bpb.PairingError):
            bpb.paired_bpb([1.0], [1.0], [0])
        with self.assertRaises(bpb.PairingError):
            bpb.corpus_bpb([], [])


class BudgetTest(unittest.TestCase):
    AUTH = {"source": "teste unitário da #19", "gpu_authorized": False, "max_steps": 100, "max_tokens": 10000,
            "max_seconds": 60, "max_retries": 0, "max_cost": 0}

    def test_allow_returns_job_limits(self):
        job = budget.make_job(device="cpu", mode="train", steps=10, tokens_per_step=100, seconds=30)
        self.assertEqual(job["schema_version"], JOB_SCHEMA)
        lim = budget.require_allow(job, self.AUTH)
        self.assertEqual((lim.max_steps, lim.max_tokens, lim.max_seconds), (10, 1000, 30.0))

    def test_refusals(self):
        cases = [
            (budget.make_job(device="cpu", mode="train", steps=101, tokens_per_step=1, seconds=1), "E_OVER_BUDGET"),
            (budget.make_job(device="cpu", mode="train", steps=10, tokens_per_step=2000, seconds=1), "E_OVER_BUDGET"),
            (budget.make_job(device="cuda", mode="train", steps=1, tokens_per_step=1, seconds=1),
             "E_GPU_NOT_AUTHORIZED"),
        ]
        for job, code in cases:
            with self.assertRaises(budget.BudgetRefused) as cm:
                budget.require_allow(job, self.AUTH)
            self.assertIn(code, [e["code"] for e in cm.exception.decision["errors"]])
        with self.assertRaises(budget.BudgetRefused):
            budget.require_allow(budget.make_job(device="cpu", mode="train", steps=1, tokens_per_step=1, seconds=1),
                                 dict(self.AUTH, max_cost=0.01))

    def test_committed_cpu_authorization(self):
        auth = budget.load_authorization(REPORTS / "authorization_cpu.json")
        self.assertIs(auth["gpu_authorized"], False)
        self.assertEqual(auth["max_cost"], 0)
        self.assertIn("#19", auth["source"])


class MemoryTest(unittest.TestCase):
    def test_static_bytes(self):
        for name in ("s5m", "m15m", "l30m"):
            r = static_train_bytes(PRESETS[name])
            self.assertEqual(r["params"], count_params(PRESETS[name]))
            self.assertEqual(r["total_bytes"], 16 * r["params"])
            self.assertEqual(r["adamw_bytes"], 8 * r["params"])  # dois estados (m, v) em fp32
            self.assertEqual(r["total_bytes"], r["weights_bytes"] + r["grads_bytes"] + r["adamw_bytes"])


class DataTest(unittest.TestCase):
    """Usa só o corpus técnico (pequeno) para manter o CI rápido."""

    @classmethod
    def setUpClass(cls):
        from train import data
        cls.data = data
        cls.tok = ByteTokenizer()
        cls.val = data.load_split("technical", "val", cls.tok)

    def test_split_loaded_through_contract(self):
        self.assertEqual(len(self.val.texts), 180)
        self.assertEqual(self.val.n_tokens, self.val.n_bytes)  # ByteTokenizer: 1 token por byte
        self.assertEqual(len(self.val.sha256), 64)

    def test_training_stream_refuses_non_train(self):
        with self.assertRaises(ValueError):
            self.data.training_docs([self.val])

    def test_holdout_needs_evaluate_purpose(self):
        from harness.data.access import HoldoutAccessError
        with self.assertRaises(HoldoutAccessError):
            self.data.load_split("technical", "test", self.tok, purpose="train")


class CommittedReportsTest(unittest.TestCase):
    """Os relatórios versionados são coerentes entre si (BPB recalculável, custo 0, sem GPU)."""

    def reports(self):
        return sorted(p for p in REPORTS.glob("06c_*.json") if p.name != "06c_profile_cpu.json")

    def test_pretrain_reports_are_consistent(self):
        for path in self.reports():
            with self.subTest(report=path.name):
                r = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(r["schema_version"], "06c_pretrain_report/1")
                self.assertEqual(r["budget"]["cost"], 0)
                self.assertIs(r["budget"]["gpu_authorized"], False)
                self.assertEqual(r["model"]["params"], count_params(PRESETS[r["model"]["preset"]]))
                for run in r["runs_this_invocation"]:
                    self.assertFalse(run["budget_exceeded"])
                    self.assertLessEqual(run["cumulative"]["steps"], r["budget"]["limits"]["max_steps"])
                    self.assertLessEqual(run["cumulative"]["tokens"], r["budget"]["limits"]["max_tokens"])
                for key, ev in r["evaluation"].items():
                    for name, s in ev["bpb"].items():
                        self.assertAlmostEqual(s["bpb"], bits_per_byte(s["sum_nll_nats"], s["bytes"]), places=12)
                        self.assertEqual(s["bytes"], ev["bytes"])
                    self.assertAlmostEqual(ev["bpb"]["uniform"]["bpb"],
                                           ev["tokens"] * math.log(8192) / (math.log(2) * ev["bytes"]), places=9)
                    for base, cmp in ev["paired_vs_model"].items():
                        self.assertAlmostEqual(cmp["difference"],
                                               ev["bpb"]["model"]["bpb"] - ev["bpb"][base]["bpb"], places=12)

    def test_profile_report(self):
        path = REPORTS / "06c_profile_cpu.json"
        if not path.exists():
            self.skipTest("perfil ainda não gerado")
        r = json.loads(path.read_text(encoding="utf-8"))
        for row in r["presets"]:
            self.assertEqual(row["params"], count_params(PRESETS[row["preset"]]))
            # step_seconds_median é arredondado a 4 casas no relatório
            expected = row["tokens_per_step"] / row["step_seconds_median"]
            self.assertLess(abs(row["tokens_per_second_median"] - expected) / expected, 1e-3)


if __name__ == "__main__":
    unittest.main()
