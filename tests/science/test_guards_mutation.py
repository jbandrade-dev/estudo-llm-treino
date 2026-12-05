"""Cada guarda passa na entrada correta e FALHA sob a mutação que ela existe para pegar."""

import unittest

from harness.eval import guards as g
from harness.eval import reference as ref

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # _helpers em discover -s tests e -s tests/science

from _helpers import pre_shifted, random_batch, toy_logits


class LossGuardTests(unittest.TestCase):
    def setUp(self):
        _, self.labels, self.logits = random_batch()
        self.true_loss, _ = ref.batch_mean_nll(self.logits, self.labels)

    def test_pass_when_trainer_loss_matches(self):
        r = g.loss_matches_reference(self.logits, self.labels, self.true_loss)
        self.assertTrue(r.ok, r.details)

    def test_mutation_double_shift(self):
        reported, _ = ref.batch_mean_nll(self.logits, [pre_shifted(l) for l in self.labels])
        self.assertFalse(g.loss_matches_reference(self.logits, self.labels, reported).ok)

    def test_mutation_mean_of_means(self):
        labels = [list(l) for l in self.labels]
        labels[0][3] = -100  # comprimentos diferentes tornam média de médias != média por token
        per_seq = []
        for lg, lb in zip(self.logits, labels):
            s, n = ref.causal_nll(lg, lb)
            per_seq.append(s / n)
        self.assertFalse(g.loss_matches_reference(self.logits, labels, sum(per_seq) / len(per_seq)).ok)

    def test_mutation_mask_ignored(self):
        unmasked = [[x for x in ids] for ids in random_batch()[0]]
        reported, _ = ref.batch_mean_nll(self.logits, unmasked)
        self.assertFalse(g.loss_matches_reference(self.logits, self.labels, reported).ok)

    def test_non_finite_and_garbage_loss_fail(self):
        self.assertFalse(g.loss_matches_reference(self.logits, self.labels, float("nan")).ok)
        self.assertFalse(g.loss_matches_reference(self.logits, self.labels, "x").ok)


class CausalMaskTests(unittest.TestCase):
    def test_causal_model_passes(self):
        r = g.causal_mask(lambda ids: toy_logits(ids, 6), [1, 4, 2, 5, 0, 3], vocab_size=6)
        self.assertTrue(r.ok, r.details)

    def test_mutation_bidirectional_leak(self):
        r = g.causal_mask(lambda ids: toy_logits(ids, 6, leak=True), [1, 4, 2, 5, 0, 3], vocab_size=6)
        self.assertFalse(r.ok)

    def test_shape_mismatch_fails(self):
        self.assertFalse(g.causal_mask(lambda ids: toy_logits(ids, 6)[:-1], [1, 2, 3], vocab_size=6).ok)


class LabelMaskTests(unittest.TestCase):
    ids = [7, 8, 9, 1, 2, 3, 0, 0]
    att = [1, 1, 1, 1, 1, 1, 0, 0]
    good = [-100, -100, -100, 1, 2, 3, -100, -100]

    def check(self, labels, **kw):
        kw.setdefault("prompt_len", 3)
        kw.setdefault("attention_mask", self.att)
        kw.setdefault("eos_id", 3)
        return g.label_mask(self.ids, labels, **kw)

    def test_correct_completion_only_mask(self):
        self.assertTrue(self.check(self.good).ok)

    def test_mutation_prompt_scored(self):
        self.assertFalse(self.check([7, 8, 9, 1, 2, 3, -100, -100]).ok)

    def test_mutation_pre_shifted_labels(self):
        self.assertFalse(self.check([-100, -100, -100, 2, 3, -100, -100, -100]).ok)

    def test_mutation_padding_scored(self):
        self.assertFalse(self.check([-100, -100, -100, 1, 2, 3, 0, 0]).ok)

    def test_mutation_missing_eos(self):
        self.assertFalse(self.check([-100, -100, -100, 1, 2, -100, -100, -100]).ok)

    def test_mutation_missing_eos_only(self):
        # Completion inteira e sem deslocamento, só falta o eos_token: apenas a checagem de EOS reprova.
        r = g.label_mask([7, 8, 1, 2], [-100, -100, 1, 2], prompt_len=2, eos_id=3)
        self.assertFalse(r.ok)
        self.assertEqual(r.details["problem_count"], 1)
        self.assertIn("EOS", r.details["problems"][0])
        self.assertTrue(g.label_mask([7, 8, 1, 3], [-100, -100, 1, 3], prompt_len=2, eos_id=3).ok)

    def test_all_masked_fails(self):
        self.assertFalse(self.check([-100] * 8, eos_id=None).ok)


class SamplerCoverageTests(unittest.TestCase):
    data = ["a", "b", "c", "d"]

    def test_two_full_epochs_and_partial(self):
        r = g.sampler_coverage(self.data, ["b", "a", "d", "c", "c", "d", "a", "b", "a", "c"])
        self.assertTrue(r.ok, r.details)
        self.assertEqual(r.details["full_epochs"], 2)

    def test_mutation_sampling_with_replacement(self):
        self.assertFalse(g.sampler_coverage(self.data, ["a", "a", "c", "d"]).ok)

    def test_mutation_dropped_example(self):
        r = g.sampler_coverage(self.data, ["a", "b", "c", "a", "b", "c", "a", "b"])
        self.assertFalse(r.ok)

    def test_mutation_foreign_id(self):
        self.assertFalse(g.sampler_coverage(self.data, ["a", "b", "c", "holdout_1"]).ok)

    def test_mutation_foreign_id_only(self):
        # Época cheia correta + id estranho na época parcial: só a checagem de id estranho reprova.
        r = g.sampler_coverage(self.data, list("abcdx"))
        self.assertFalse(r.ok)
        self.assertEqual(r.details["problem_count"], 1)
        self.assertIn("fora do dataset", r.details["problems"][0])

    def test_mutation_replacement_in_partial_epoch(self):
        r = g.sampler_coverage(self.data, list("abcd") + ["a", "a"])
        self.assertFalse(r.ok)
        self.assertEqual(r.details["problem_count"], 1)
        self.assertIn("repete", r.details["problems"][0])

    def test_min_full_epochs(self):
        self.assertFalse(g.sampler_coverage(self.data, ["a", "b", "c"], min_full_epochs=1).ok)
        self.assertTrue(g.sampler_coverage(self.data, ["a", "b", "c"]).ok)  # parcial permitido sem mínimo
        self.assertTrue(g.sampler_coverage(self.data, list("dcbaab"), min_full_epochs=1).ok)

    def test_partial_disallowed(self):
        self.assertFalse(g.sampler_coverage(self.data, ["a", "b"], allow_partial_last_epoch=False).ok)

    def test_empty(self):
        self.assertFalse(g.sampler_coverage(self.data, []).ok)
        self.assertFalse(g.sampler_coverage([], []).ok)


class TruncationTests(unittest.TestCase):
    def test_fits(self):
        ex = [{"id": "x", "prompt_tokens": 100, "completion_tokens": 50}]
        self.assertTrue(g.truncation(ex, max_length=150).ok)

    def test_mutation_completion_cut(self):
        ex = [{"id": "x", "prompt_tokens": 100, "completion_tokens": 51}]
        r = g.truncation(ex, max_length=150)
        self.assertFalse(r.ok)
        self.assertIn("perderia 1", r.details["problems"][0])

    def test_empty_completion_and_no_examples(self):
        self.assertFalse(g.truncation([{"id": "x", "prompt_tokens": 1, "completion_tokens": 0}], max_length=9).ok)
        self.assertFalse(g.truncation([], max_length=9).ok)

    def test_token_lengths_helper_with_byte_tokenizer(self):
        rows = [{"id": "r1", "prompt": "abc", "label": "xy"}]
        lens = list(g.token_lengths(rows, lambda s: list(s.encode("utf-8")), lambda r: r["prompt"],
                                    lambda r: r["label"] + "</s>"))
        self.assertEqual(lens, [{"id": "r1", "prompt_tokens": 3, "completion_tokens": 6}])
        self.assertFalse(g.truncation(lens, max_length=8).ok)


class StepCountTests(unittest.TestCase):
    def test_kaggle_default_config(self):
        # train_kaggle.py: batch 1, grad_accum 4, max_steps 600 => 2400 exemplos.
        r = g.step_count(4500, per_device_batch=1, grad_accum=4, max_steps=600, observed_steps=600,
                         observed_examples=2400)
        self.assertTrue(r.ok, r.details)
        self.assertAlmostEqual(r.details["effective_epochs"], 2400 / 4500, places=6)

    def test_budget_below_one_epoch_flagged_when_required(self):
        r = g.step_count(4500, per_device_batch=1, grad_accum=4, max_steps=600, observed_steps=600, min_epochs=1.0)
        self.assertFalse(r.ok)

    def test_epoch_mode_with_remainder(self):
        # 10 exemplos, batch 3 => 4 micro-lotes; grad_accum 2 => 2 steps/época.
        self.assertEqual(g.expected_optimizer_steps(10, per_device_batch=3, grad_accum=2, epochs=3), (6, 30))
        self.assertTrue(g.step_count(10, per_device_batch=3, grad_accum=2, epochs=3, observed_steps=6).ok)

    def test_accumulation_remainder_rounds_up(self):
        # 10 exemplos, batch 3 => 4 micro-lotes; grad_accum 3 => ceil(4/3) = 2 steps (floor daria 1).
        self.assertEqual(g.expected_optimizer_steps(10, per_device_batch=3, grad_accum=3, epochs=1), (2, 10))
        self.assertTrue(g.step_count(10, per_device_batch=3, grad_accum=3, epochs=1, observed_steps=2).ok)
        self.assertFalse(g.step_count(10, per_device_batch=3, grad_accum=3, epochs=1, observed_steps=1).ok)

    def test_mutation_observed_examples_mismatch(self):
        r = g.step_count(4500, per_device_batch=1, grad_accum=4, max_steps=600, observed_steps=600,
                         observed_examples=2399)
        self.assertFalse(r.ok)
        self.assertIn("exemplos observados", r.details["problems"][0])

    def test_fractional_epochs_refused_not_truncated(self):
        for ep in (0.5, 1.9):
            with self.assertRaises(ValueError):
                g.expected_optimizer_steps(10, per_device_batch=1, grad_accum=1, epochs=ep)
            self.assertFalse(g.step_count(10, per_device_batch=1, grad_accum=1, epochs=ep, observed_steps=0).ok)
        self.assertFalse(g.step_count(10, per_device_batch=1, grad_accum=1, epochs=True, observed_steps=10).ok)
        self.assertEqual(g.expected_optimizer_steps(10, per_device_batch=1, grad_accum=1, epochs=2.0), (20, 20))

    def test_mutation_wrong_step_count(self):
        self.assertFalse(g.step_count(10, per_device_batch=3, grad_accum=2, epochs=3, observed_steps=15).ok)

    def test_mutation_world_size_ignored(self):
        r = g.step_count(8, per_device_batch=1, grad_accum=1, world_size=2, epochs=1, observed_steps=8)
        self.assertFalse(r.ok)

    def test_invalid_config(self):
        self.assertFalse(g.step_count(10, per_device_batch=0, grad_accum=1, epochs=1, observed_steps=1).ok)
        self.assertFalse(g.step_count(10, per_device_batch=1, grad_accum=1, observed_steps=1).ok)


class GuardLogTests(unittest.TestCase):
    def _all_pass(self, log):
        _, labels, logits = random_batch()
        loss, _ = ref.batch_mean_nll(logits, labels)
        log.run(g.loss_matches_reference, logits, labels, loss)
        log.run(g.causal_mask, lambda ids: toy_logits(ids, 6), [1, 2, 3, 4], vocab_size=6)
        log.run(g.label_mask, [5, 1, 2], [-100, 1, 2], prompt_len=1, eos_id=2)
        log.run(g.sampler_coverage, ["a", "b"], ["b", "a"])
        log.run(g.truncation, [{"id": "a", "prompt_tokens": 1, "completion_tokens": 1}], max_length=4)
        log.run(g.step_count, 2, per_device_batch=1, grad_accum=1, epochs=1, observed_steps=2)

    def test_all_required_invoked_and_passing(self):
        log = g.GuardLog()
        self._all_pass(log)
        self.assertEqual(log.verdict()["status"], g.PASS)

    def test_mutation_guard_not_invoked_counts_as_failure(self):
        log = g.GuardLog()
        self._all_pass(log)
        log.results = [r for r in log.results if r.name != "causal_mask"]
        v = log.verdict()
        self.assertEqual(v["status"], g.FAIL)
        self.assertEqual(v["missing"], ["causal_mask"])

    def test_empty_log_fails(self):
        self.assertEqual(g.GuardLog().verdict()["status"], g.FAIL)

    def test_later_pass_does_not_erase_failure(self):
        log = g.GuardLog()
        self._all_pass(log)
        log.run(g.truncation, [], max_length=4)
        log.run(g.truncation, [{"id": "a", "prompt_tokens": 1, "completion_tokens": 1}], max_length=4)
        v = log.verdict()
        self.assertEqual(v["status"], g.FAIL)
        self.assertEqual(v["failed"], ["truncation"])

    def test_unknown_status_is_not_pass(self):
        log = g.GuardLog()
        for name in g.REQUIRED_PREFLIGHT:
            log.record(g.GuardResult(name, "SKIPPED"))
        v = log.verdict()
        self.assertEqual(v["status"], g.FAIL)
        self.assertEqual(v["failed"], sorted(g.REQUIRED_PREFLIGHT))

    def test_skipped_then_pass_still_fails(self):
        log = g.GuardLog()
        self._all_pass(log)
        log.record(g.GuardResult("causal_mask", "SKIPPED"))
        log.run(g.causal_mask, lambda ids: toy_logits(ids, 6), [1, 2, 3, 4], vocab_size=6)
        self.assertEqual(log.verdict()["failed"], ["causal_mask"])

    def test_rejects_non_result(self):
        with self.assertRaises(TypeError):
            g.GuardLog().record({"name": "x", "status": "PASS"})


if __name__ == "__main__":
    unittest.main()
