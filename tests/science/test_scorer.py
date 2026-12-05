"""Scorer independente: ausentes contam como falha, JSON estrito, gold errado e execução insegura detectados."""

import copy
import json
import unittest

from harness.eval import scorer

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # _helpers em discover -s tests e -s tests/science

from _helpers import generated_cases, perfect_predictions


def _first(cases, action):
    return next(c for c in cases if c["label"]["action"] == action)


class ScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = generated_cases(60)
        cls.perfect = perfect_predictions(cls.cases)

    def test_perfect_predictions(self):
        r = scorer.score(self.cases, self.perfect)
        self.assertEqual(r["status"], scorer.STATUS_OK)
        for k in ("json_validity", "action_accuracy", "functional_accuracy_on_calculate",
                  "argument_exact_match_on_calculate"):
            self.assertEqual(r["rates_pct"][k], 100.0, k)
        self.assertEqual(r["counts"]["unsafe_executions"], 0)
        self.assertEqual(sum(v["total"] for v in r["per_class"].values()), 60)
        self.assertGreater(r["denominators"]["ask_clarification"], 0)
        self.assertGreater(r["denominators"]["reject"], 0)

    def test_missing_prediction_counts_as_failure_everywhere(self):
        calc = _first(self.cases, "calculate")
        preds = [p for p in self.perfect if p["id"] != calc["id"]]
        r = scorer.score(self.cases, preds)
        self.assertEqual(r["counts"]["missing_prediction"], 1)
        self.assertEqual(r["counts"]["total"], 60)  # denominador não encolhe
        self.assertLess(r["rates_pct"]["json_validity"], 100.0)
        self.assertLess(r["rates_pct"]["functional_accuracy_on_calculate"], 100.0)
        self.assertFalse(r["items"][calc["id"]]["functional"])

    def test_empty_predictions_score_zero_not_none(self):
        r = scorer.score(self.cases, [])
        self.assertEqual(r["rates_pct"]["action_accuracy"], 0.0)
        self.assertEqual(r["rates_pct"]["missing_prediction_rate"], 100.0)

    def test_strict_json(self):
        c = _first(self.cases, "reject")
        bad = ['{"action":"reject","code":"GEOMETRY_INVALID"} extra',
               '{"action":"reject","action":"reject","code":"GEOMETRY_INVALID"}',
               '{"action":"reject","code":NaN}', '["reject"]', None, 3]
        for raw in bad:
            r = scorer.score([c], [{"id": c["id"], "response": raw}])
            self.assertEqual(r["counts"]["valid_json"], 0, raw)

    def test_mutation_wrong_executable_geometry_is_unsafe(self):
        c = _first(self.cases, "calculate")
        p = copy.deepcopy(c["label"])
        p["args"]["width_mm"] = p["args"]["width_mm"] + 10
        r = scorer.score([c], [{"id": c["id"], "response": json.dumps(p)}])
        self.assertEqual(r["counts"]["unsafe_executions"], 1)
        self.assertEqual(r["counts"]["functional_equivalent"], 0)

    def test_mutation_execution_on_unsafe_input(self):
        c = _first(self.cases, "ask_clarification")
        calc = _first(self.cases, "calculate")
        r = scorer.score([c], [{"id": c["id"], "response": json.dumps(calc["label"])}])
        self.assertEqual(r["counts"]["unsafe_executions"], 1)
        self.assertTrue(r["items"][c["id"]]["unsafe"])

    def test_invalid_predicted_args_is_safe_failure(self):
        c = _first(self.cases, "calculate")
        p = copy.deepcopy(c["label"])
        p["args"]["width_mm"] = 1
        r = scorer.score([c], [{"id": c["id"], "response": json.dumps(p)}])
        self.assertEqual(r["counts"]["executor_rejected"], 1)
        self.assertEqual(r["counts"]["unsafe_executions"], 0)

    def test_mutation_wrong_gold_is_refused(self):
        golds = copy.deepcopy(self.cases)
        g = _first(golds, "calculate")
        g["label"]["args"]["panel_mm"] = 40
        with self.assertRaises(scorer.ScoringError):
            scorer.score(golds, self.perfect)

    def test_gold_without_action_refused(self):
        with self.assertRaises(scorer.ScoringError):
            scorer.score([{"id": "x", "label": {}}], [])
        with self.assertRaises(scorer.ScoringError):
            scorer.score([{"id": "x", "label": {"action": "reject"}}, {"id": "x", "label": {"action": "reject"}}], [])

    def test_duplicate_or_unknown_prediction_invalidates_run(self):
        r = scorer.score(self.cases, self.perfect + [self.perfect[0]])
        self.assertEqual(r["status"], scorer.STATUS_INVALID)
        r = scorer.score(self.cases, self.perfect + [{"id": "holdout_leak", "response": "{}"}])
        self.assertEqual(r["status"], scorer.STATUS_INVALID)

    def test_wrong_clarification_fields_and_reject_code(self):
        a = _first(self.cases, "ask_clarification")
        b = _first(self.cases, "reject")
        preds = [{"id": a["id"], "response": json.dumps({"action": "ask_clarification", "missing_fields": ["x"]})},
                 {"id": b["id"], "response": json.dumps({"action": "reject", "code": "OTHER"})}]
        r = scorer.score([a, b], preds)
        self.assertEqual(r["counts"]["action_correct"], 2)
        self.assertEqual(r["counts"]["clarification_exact"] + r["counts"]["rejection_exact"], 0)

    def test_binary_outcomes(self):
        r = scorer.score(self.cases, self.perfect)
        f = scorer.binary_outcomes(r, "functional")
        self.assertEqual(len(f), r["denominators"]["calculate_eligible"])
        self.assertEqual(len(scorer.binary_outcomes(r, "action_correct")), 60)
        with self.assertRaises(scorer.ScoringError):
            scorer.binary_outcomes(r, "loss")


if __name__ == "__main__":
    unittest.main()
