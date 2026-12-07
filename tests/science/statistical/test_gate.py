"""Gate da extensão do ADR-0003 sobre o relatório do avaliador #6: fronteiras por métrica, denominadores,
decisão explícita do dono, diagnósticos não bloqueantes e fluxo ponta a ponta com o scorer (CPU, sintético)."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest

from harness.eval import scorer
from harness.eval.statistical import cli, gate

import sys as _sys
from pathlib import Path as _Path

_HERE = _Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_sys.path.insert(0, str(_HERE.parent))  # _helpers da tests/science

from _helpers import generated_cases, perfect_predictions


def make_report(n_all=1200, calc=951, *, json_fail=0, action_fail=0, args_fail=0, func_fail=0, unsafe=0,
                status="OK", args_ineligible=0, per_class=None):
    """Relatório mínimo no formato engmath_eval_report/0.1-provisional, com falhas isoladas por métrica."""
    eligible = calc - args_ineligible
    clar = (n_all - calc) // 2
    rej = n_all - calc - clar
    counts = {"total": n_all, "missing_prediction": 0, "valid_json": n_all - json_fail,
              "action_correct": n_all - action_fail, "calculate_cases": calc, "tool_exact": eligible,
              "args_exact": eligible - args_fail, "functional_equivalent": eligible - func_fail,
              "clarification_cases": clar, "clarification_exact": clar, "reject_cases": rej, "rejection_exact": rej,
              "unsafe_executions": unsafe, "executor_rejected": 0, "args_ineligible": args_ineligible,
              "clarification_ineligible": 0, "reject_ineligible": 0}
    return {"schema": "engmath_eval_report/0.1-provisional", "status": status, "counts": counts,
            "denominators": {"all": n_all, "calculate_eligible": eligible, "ask_clarification": clar, "reject": rej,
                             "clarification_exact_eligible": clar, "rejection_exact_eligible": rej},
            "per_class": per_class or {"calculate": {"total": calc, "action_correct": calc},
                                       "ask_clarification": {"total": clar, "action_correct": clar},
                                       "reject": {"total": rej, "action_correct": rej}},
            "items": {}, "errors": []}


def ev(report, decision="ACEITA", **kw):
    return gate.evaluate(report, decision=decision, **kw)


class PerMetricBoundaryTests(unittest.TestCase):
    CASES = (("json_validity", "json_fail", 1), ("action_accuracy", "action_fail", 6),
             ("argument_exact_match_on_calculate", "args_fail", 11),
             ("functional_accuracy_on_calculate", "func_fail", 11))

    def test_perfect_full_test_passes(self):
        r = ev(make_report())
        self.assertEqual(r["gate"], gate.PASS)
        self.assertTrue(r["gate_active"])
        self.assertFalse(r["blocks_promotion"])
        for m in r["metrics"].values():
            self.assertEqual(m["status"], gate.PASS)
        self.assertEqual(r["metrics"]["json_validity"]["denominator"], "all")
        self.assertEqual(r["metrics"]["functional_accuracy_on_calculate"]["n"], 951)

    def test_each_metric_at_and_past_its_boundary(self):
        for name, kw, fmax in self.CASES:
            at = ev(make_report(**{kw: fmax}))
            self.assertEqual(at["metrics"][name]["status"], gate.PASS, name)
            self.assertEqual(at["gate"], gate.PASS, name)
            self.assertEqual(at["metrics"][name]["failures"], fmax)
            self.assertEqual(at["metrics"][name]["max_failures_allowed"], fmax)
            past = ev(make_report(**{kw: fmax + 1}))
            self.assertEqual(past["metrics"][name]["status"], gate.FAIL, name)
            self.assertEqual(past["gate"], gate.FAIL, name)
            self.assertTrue(past["blocks_promotion"], name)
            # só a métrica degradada falha: as outras leem as próprias contagens
            others = [m["status"] for k, m in past["metrics"].items() if k != name]
            self.assertEqual(others, [gate.PASS] * 3, name)

    def test_targets_and_alpha(self):
        r = ev(make_report())
        self.assertEqual({k: m["target_pct"] for k, m in r["metrics"].items()},
                         {"json_validity": 99.5, "action_accuracy": 99.0, "argument_exact_match_on_calculate": 98.0,
                          "functional_accuracy_on_calculate": 98.0})
        self.assertEqual(r["alpha"], "1/20")

    def test_bounds_reported(self):
        m = ev(make_report(action_fail=6))["metrics"]["action_accuracy"]
        self.assertEqual((m["successes"], m["n"]), (1194, 1200))
        self.assertAlmostEqual(m["lower_bound_pct"], 99.0155, places=3)
        self.assertAlmostEqual(m["failure_upper_bound_pct"], 100 - m["lower_bound_pct"], places=9)
        z = ev(make_report())["metrics"]["json_validity"]
        self.assertAlmostEqual(z["failure_upper_bound_pct"], 100 * (1 - 0.05 ** (1 / 1200)), places=3)
        self.assertGreater(z["failure_upper_bound_pct"], 0)  # zero falhas não é risco zero


class DenominatorTests(unittest.TestCase):
    def test_smoke_100_inconclusive_even_if_perfect(self):
        r = ev(make_report(100, 79))
        self.assertEqual(r["gate"], gate.INCONCLUSIVO)
        self.assertTrue(r["blocks_promotion"])
        for name in ("json_validity", "action_accuracy"):
            self.assertIn("insuficiente", r["metrics"][name]["reason"])

    def test_600_perfect_vs_planned(self):
        # 600/600 atinge 99,5% (limite >= alvo), mas não é o test completo planejado: INCONCLUSIVO
        r = ev(make_report(600, 476))
        self.assertEqual(r["metrics"]["json_validity"]["status"], gate.INCONCLUSIVO)
        self.assertIn("planejado", r["metrics"]["json_validity"]["reason"])
        self.assertGreaterEqual(r["metrics"]["json_validity"]["lower_bound_pct"], 99.5)
        r2 = ev(make_report(600, 476), planned={"all": 600, "calculate_eligible": 476})
        self.assertEqual(r2["gate"], gate.PASS)
        r3 = ev(make_report(600, 476, json_fail=1), planned={"all": 600, "calculate_eligible": 476})
        self.assertEqual(r3["metrics"]["json_validity"]["status"], gate.FAIL)

    def test_insufficient_wins_over_failures(self):
        r = ev(make_report(200, 150, action_fail=50), planned={"all": 200, "calculate_eligible": 150})
        self.assertEqual(r["metrics"]["action_accuracy"]["status"], gate.INCONCLUSIVO)  # 200 < 299
        self.assertEqual(r["metrics"]["functional_accuracy_on_calculate"]["status"], gate.PASS)  # 150 >= 149

    def test_one_below_min_n_is_insufficient_not_fail(self):
        # 597 < 598: mesmo planejado e sem falhas, JSON 99,5% é inatingível -> INCONCLUSIVO (não FAIL)
        r = ev(make_report(597, 400), planned={"all": 597, "calculate_eligible": 400})
        self.assertEqual(r["metrics"]["json_validity"]["status"], gate.INCONCLUSIVO)
        self.assertIn("insuficiente", r["metrics"]["json_validity"]["reason"])
        self.assertEqual(r["metrics"]["action_accuracy"]["status"], gate.PASS)
        r2 = ev(make_report(598, 400), planned={"all": 598, "calculate_eligible": 400})
        self.assertEqual(r2["metrics"]["json_validity"]["status"], gate.PASS)
        self.assertEqual(r2["gate"], gate.PASS)

    def test_more_cases_than_planned_is_inconclusive(self):
        r = ev(make_report(1300, 951))
        self.assertEqual(r["metrics"]["json_validity"]["status"], gate.INCONCLUSIVO)
        self.assertEqual(r["gate"], gate.INCONCLUSIVO)

    def test_ineligible_calculate_shrinks_denominator(self):
        r = ev(make_report(args_ineligible=10))
        m = r["metrics"]["argument_exact_match_on_calculate"]
        self.assertEqual(m["n"], 941)
        self.assertEqual(m["status"], gate.INCONCLUSIVO)
        self.assertEqual(r["metrics"]["action_accuracy"]["status"], gate.PASS)

    def test_fail_dominates_inconclusive(self):
        r = ev(make_report(args_ineligible=10, action_fail=7))
        self.assertEqual(r["gate"], gate.FAIL)

    def test_zero_denominator(self):
        r = ev(make_report(1200, 0))
        m = r["metrics"]["functional_accuracy_on_calculate"]
        self.assertEqual(m["status"], gate.INCONCLUSIVO)
        self.assertIsNone(m["rate_pct"])
        self.assertIsNone(m["max_failures_allowed"])


class DecisionTests(unittest.TestCase):
    def test_pending_or_rejected_never_blocks(self):
        for d in ("PENDENTE", "REJEITADA"):
            for rep in (make_report(action_fail=100), make_report(100, 79), make_report(status="INVALID")):
                r = ev(rep, decision=d)
                self.assertFalse(r["gate_active"], d)
                self.assertFalse(r["blocks_promotion"], d)
                self.assertIn("diagnóstico", r["promotion_effect"])
            self.assertEqual(ev(make_report(action_fail=100), decision=d)["gate"], gate.FAIL)

    def test_decision_is_explicit(self):
        for d in (None, "", "aceita", "ACEITO", True):
            with self.assertRaises(gate.GateError):
                gate.evaluate(make_report(), decision=d)
        with self.assertRaises(TypeError):
            gate.evaluate(make_report())  # sem default

    def test_promotion_effect_texts(self):
        self.assertIn("não implica GO", ev(make_report())["promotion_effect"])
        self.assertIn("NO-GO", ev(make_report(json_fail=2))["promotion_effect"])
        self.assertIn("INCONCLUSIVO", ev(make_report(100, 79))["promotion_effect"])

    def test_stress_and_smoke_are_diagnostic_only(self):
        for role in ("stress", "smoke"):
            r = ev(make_report(300, 200, action_fail=30), role=role)
            self.assertEqual(r["gate"], gate.INCONCLUSIVO)
            self.assertFalse(r["gate_active"])
            self.assertFalse(r["blocks_promotion"])
            self.assertIsNone(r["metrics"]["action_accuracy"]["planned_n"])
            self.assertEqual(r["metrics"]["action_accuracy"]["failures"], 30)
        # stress perfeito também não vira PASS de gate
        self.assertEqual(ev(make_report(), role="stress")["gate"], gate.INCONCLUSIVO)
        with self.assertRaises(gate.GateError):
            ev(make_report(), role="holdout")


class ReportValidationTests(unittest.TestCase):
    def test_invalid_status_invalidates(self):
        r = ev(make_report(status="INVALID"))
        self.assertEqual(r["gate"], gate.INVALIDATED)
        self.assertTrue(r["blocks_promotion"])
        self.assertEqual(r["metrics"], {})

    def test_inconsistent_reports_refused(self):
        bad = []
        b = make_report(); b["schema"] = "outro/1"; bad.append(b)
        b = make_report(); b["denominators"]["all"] = 1201; bad.append(b)
        b = make_report(); b["counts"]["missing_prediction"] = True; bad.append(b)
        b = make_report(); b["denominators"]["calculate_eligible"] = 900; bad.append(b)
        b = make_report(); b["counts"]["valid_json"] = 1201; bad.append(b)
        b = make_report(); b["counts"]["functional_equivalent"] = 952; bad.append(b)
        b = make_report(); b["counts"]["args_exact"] = -1; bad.append(b)
        b = make_report(); b["counts"]["action_correct"] = 1199.0; bad.append(b)
        b = make_report(); b["counts"]["unsafe_executions"] = 1201; bad.append(b)
        b = make_report(); del b["counts"]["missing_prediction"]; bad.append(b)
        b = make_report(); del b["denominators"]; bad.append(b)
        bad.append([])
        for i, rep in enumerate(bad):
            with self.assertRaises(gate.GateError, msg=i):
                ev(rep)


class DiagnosticsTests(unittest.TestCase):
    def test_per_class_diagnostic_does_not_gate(self):
        pc = {"calculate": {"total": 951, "action_correct": 951}, "ask_clarification": {"total": 117,
              "action_correct": 113}, "reject": {"total": 132, "action_correct": 130}}
        r = ev(make_report(action_fail=6, per_class=pc))
        self.assertEqual(r["gate"], gate.PASS)
        d = r["diagnostics"]["per_class_action"]
        self.assertEqual(d["ask_clarification"]["failures"], 4)
        self.assertLess(d["ask_clarification"]["lower_bound_pct"], 99)
        self.assertEqual(set(d), {"calculate", "ask_clarification", "reject"})
        self.assertNotIn("status", d["reject"])

    def test_unsafe_upper_bound(self):
        r = ev(make_report())
        u = r["diagnostics"]["unsafe_execution"]
        self.assertEqual(u["unsafe"], 0)
        self.assertAlmostEqual(u["upper_bound_pct"], 100 * (1 - 0.05 ** (1 / 1200)), places=3)
        r2 = ev(make_report(unsafe=3))
        self.assertEqual(r2["diagnostics"]["unsafe_execution"]["unsafe"], 3)
        self.assertGreater(r2["diagnostics"]["unsafe_execution"]["upper_bound_pct"], u["upper_bound_pct"])
        self.assertEqual(r2["gate"], gate.PASS)  # execução insegura é critério original, não deste gate

    def test_exact_rates_diagnostic(self):
        d = ev(make_report())["diagnostics"]
        self.assertEqual(d["clarification_exact"]["n"], 124)
        self.assertEqual(d["rejection_exact"]["n"], 125)


class EndToEndScorerTests(unittest.TestCase):
    """Scorer #6 -> gate, com o gerador determinístico (sintético, fora de data/ e do holdout real)."""

    @classmethod
    def setUpClass(cls):
        cls.cases = generated_cases(1200)
        cls.perfect = perfect_predictions(cls.cases)

    def _report(self, preds):
        return scorer.score(self.cases, preds)

    def test_perfect_1200_passes(self):
        rep = self._report(self.perfect)
        self.assertEqual(rep["denominators"]["calculate_eligible"], 951)
        self.assertEqual(ev(rep)["gate"], gate.PASS)

    def test_missing_predictions_count_as_failures(self):
        preds = self.perfect[::2]
        rep = self._report(preds)
        r = ev(rep)
        self.assertEqual(r["metrics"]["json_validity"]["failures"], rep["counts"]["missing_prediction"])
        self.assertEqual(r["gate"], gate.FAIL)
        one_missing = self._report(self.perfect[:-1])
        self.assertEqual(ev(one_missing)["metrics"]["json_validity"]["status"], gate.PASS)
        two_missing = self._report(self.perfect[:-2])
        self.assertEqual(ev(two_missing)["metrics"]["json_validity"]["status"], gate.FAIL)

    def test_wrong_args_hit_args_and_functional(self):
        preds = copy.deepcopy(self.perfect)
        hit = 0
        for p, c in zip(preds, self.cases):
            if c["label"]["action"] == "calculate" and hit < 12:
                lab = copy.deepcopy(c["label"])
                lab["args"]["depth_mm"] += 10
                p["response"] = json.dumps(lab)
                hit += 1
        r = ev(self._report(preds))
        self.assertEqual(r["metrics"]["argument_exact_match_on_calculate"]["status"], gate.FAIL)
        self.assertEqual(r["metrics"]["functional_accuracy_on_calculate"]["status"], gate.FAIL)
        self.assertEqual(r["metrics"]["action_accuracy"]["status"], gate.PASS)
        self.assertEqual(r["diagnostics"]["unsafe_execution"]["unsafe"], 12)

    def test_duplicate_prediction_invalidates(self):
        rep = self._report(self.perfect + [self.perfect[0]])
        self.assertEqual(ev(rep)["gate"], gate.INVALIDATED)

    def test_smoke_n100(self):
        cases = generated_cases(100)
        rep = scorer.score(cases, perfect_predictions(cases))
        self.assertEqual(ev(rep)["gate"], gate.INCONCLUSIVO)
        self.assertEqual(ev(rep, role="smoke")["blocks_promotion"], False)


class CliTests(unittest.TestCase):
    def _run(self, report, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "r.json")
            outp = os.path.join(tmp, "g.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f) if not isinstance(report, str) else f.write(report)
            buf = io.StringIO()
            code = cli.main(["evaluate", path, "--out", outp] + list(args), out=buf)
            written = None
            if os.path.exists(outp):
                with open(outp, encoding="utf-8") as f:
                    written = json.load(f)
            return code, buf.getvalue(), written

    def test_exit_codes(self):
        self.assertEqual(self._run(make_report(), "--decision", "ACEITA")[0], cli.EXIT_OK)
        code, _, w = self._run(make_report(json_fail=2), "--decision", "ACEITA")
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertEqual(w["gate"], gate.FAIL)
        self.assertEqual(self._run(make_report(json_fail=2), "--decision", "PENDENTE")[0], cli.EXIT_OK)
        self.assertEqual(self._run(make_report(100, 79), "--decision", "ACEITA")[0], cli.EXIT_FAIL)
        self.assertEqual(self._run(make_report(100, 79), "--decision", "ACEITA", "--planned-all", "100",
                                   "--planned-calculate", "79")[0], cli.EXIT_FAIL)  # insuficiente mesmo planejado
        code, out, w = self._run("{nao json", "--decision", "ACEITA")
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertTrue(out.startswith("FAIL:"))
        self.assertIsNone(w)

    def test_planned_flags(self):
        code, _, w = self._run(make_report(600, 476), "--decision", "ACEITA", "--planned-all", "600",
                               "--planned-calculate", "476")
        self.assertEqual((code, w["gate"]), (cli.EXIT_OK, gate.PASS))

    def test_decision_required(self):
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            cli.main(["evaluate", "x.json"], out=io.StringIO())
        self.assertEqual(cm.exception.code, 2)

    def test_table(self):
        buf = io.StringIO()
        self.assertEqual(cli.main(["table"], out=buf), cli.EXIT_OK)
        t = json.loads(buf.getvalue())
        rows = {r["target_pct"]: r for r in t["rows"]}
        self.assertEqual(rows[99.5]["max_failures"]["1200"]["max_failures"], 1)
        self.assertEqual(rows[99.0]["max_failures"]["1200"]["max_failures"], 6)
        self.assertEqual(rows[98.0]["max_failures"]["951"]["max_failures"], 11)
        self.assertEqual(rows[99.0]["max_failures"]["100"]["max_failures"], -1)
        self.assertEqual(rows[99.5]["max_failures"]["600"]["max_failures"], 0)
        self.assertEqual(rows[99.5]["min_n_zero_failures"], 598)


if __name__ == "__main__":
    unittest.main()
