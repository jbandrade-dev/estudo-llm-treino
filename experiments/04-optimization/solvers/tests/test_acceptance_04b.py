"""Testes de aceitação da issue #16 (04B): heurísticas e solver de nesting.

Escritos por sessão independente do executor (contrato em
ACCEPTANCE_CONTRACT_04B.md). Caixa-preta sobre ``nesting_solvers.solve`` e
sobre o relatório de benchmark. Nenhum veredito do solver é aceito sem passar
de novo pelo validador geométrico independente da #15.

Rodar (raiz do repositório):
  python -m unittest discover -s experiments/04-optimization/solvers/tests -v
"""
import copy
import dataclasses
import importlib
import json
import random
import sys
import time
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]  # experiments/04-optimization
for p in (str(EXP / "reference"), str(EXP / "solvers")):
    if p not in sys.path:
        sys.path.insert(0, p)

from nesting_validator import (  # noqa: E402
    check_problem_necessary_conditions,
    load_json_exact,
    parse_problem,
    parse_solution,
    validate_payload,
    validate_problem_spec,
    validate_solution,
)

FIXTURES = EXP / "reference" / "fixtures"
REPORT = EXP / "reports" / "04b_benchmark.json"
REQUIRED_METHODS = ("first_fit", "guillotine", "exact")
HEURISTICS = ("first_fit", "guillotine")
ACCEPTED = {"OPTIMAL", "FEASIBLE"}
NOT_ACCEPTED = {"INFEASIBLE", "UNKNOWN"}
FIXTURE_LIMIT_S = 10.0


def _api():
    return importlib.import_module("nesting_solvers")


def _fixtures(prefix):
    out = []
    for path in sorted(FIXTURES.glob(f"{prefix}_*.json")):
        data = load_json_exact(path)
        out.append((path.stem, data))
    return out


def _solve(problem, method, **kw):
    kw.setdefault("time_limit_s", FIXTURE_LIMIT_S)
    kw.setdefault("seed", 3407)
    return _api().solve(problem, method, **kw)


def _random_problem(rng, n_parts, *, guillotine):
    trim = rng.choice([0, 5, 10])
    kerf = rng.choice([0, 3, 4])
    sheet = {"sheet_id": "s", "width": 1200, "height": 900, "grain": rng.choice(["none", "x"]), "kerf": kerf,
             "trim": {"left": trim, "right": trim, "top": trim, "bottom": trim},
             "guillotine_required": guillotine, "quantity": 0}
    if guillotine and rng.random() < 0.5:
        sheet["max_guillotine_stages"] = rng.choice([3, 4, 6])
    parts, units = [], 0
    for i in range(n_parts):
        q = rng.randint(1, 2)
        units += q
        parts.append({"part_id": f"p{i}", "width": rng.randint(8, 50) * 10, "height": rng.randint(8, 40) * 10,
                      "quantity": q, "allow_rotation": rng.random() < 0.6,
                      "grain": rng.choice(["none", "x"]) if sheet["grain"] == "x" else "none"})
    sheet["quantity"] = units  # uma peça por chapa é sempre viável: toda instância tem solução
    return {"problem_id": f"rand_{rng.randint(0, 10**9)}", "unit": "mm", "sheets": [sheet], "parts": parts}


class Checks(unittest.TestCase):
    def assert_result_contract(self, problem, result, label=""):
        """Invariantes de todo SolveResult, conferidos com o validador independente."""
        self.assertIn(result.status, ACCEPTED | NOT_ACCEPTED, label)
        self.assertIsInstance(result.timed_out, bool)
        self.assertIsInstance(result.fallback_used, bool)
        self.assertGreaterEqual(result.elapsed_s, 0.0)
        if result.solution is None:
            self.assertTrue(result.lower_bound_sheets is None or result.lower_bound_sheets >= 0, label)
            self.assertIn(result.status, NOT_ACCEPTED, label)
            self.assertIsNone(result.sheets_used, label)
            return None
        self.assertIn(result.status, ACCEPTED, label)
        self.assertIs(type(result.lower_bound_sheets), int, label)
        self.assertGreaterEqual(result.lower_bound_sheets, 1, label)
        report = validate_solution(problem, result.solution)
        self.assertEqual([v.code.value for v in report.violations], [], label)
        self.assertTrue(report.is_valid, label)
        self.assertEqual(result.sheets_used, report.metrics.sheets_used, label)
        self.assertGreaterEqual(report.metrics.sheets_used, 1, label)
        self.assertLessEqual(result.lower_bound_sheets, report.metrics.sheets_used, label)
        if result.gross_waste_mm2 is not None:
            self.assertEqual(Decimal(str(result.gross_waste_mm2)), report.metrics.gross_waste_area_mm2, label)
        return report


class ApiSurface(Checks):
    def test_methods(self):
        api = _api()
        for m in REQUIRED_METHODS:
            self.assertIn(m, api.METHODS)
        problem = parse_problem(_fixtures("feasible")[0][1]["problem"])
        with self.assertRaises((ValueError, KeyError)):
            api.solve(problem, "nao_existe", time_limit_s=1.0, seed=0)

    def test_result_serializes(self):
        problem = parse_problem(_fixtures("feasible")[0][1]["problem"])
        r = _solve(problem, "exact")
        d = r.to_dict()
        json.dumps(d, default=str)
        self.assertEqual(d["status"], r.status)
        self.assertEqual(d["method"], "exact")


class FeasibleFixtures(Checks):
    def test_exact_always_returns_a_valid_layout(self):
        for fid, data in _fixtures("feasible"):
            problem = parse_problem(data["problem"])
            reference = validate_payload(data["problem"], data["solution"])
            self.assertTrue(reference.is_valid, fid)
            r = _solve(problem, "exact")
            with self.subTest(fixture=fid):
                report = self.assert_result_contract(problem, r, fid)
                self.assertIsNotNone(report, f"{fid}: exact (com fallback) tem de achar layout")
                self.assertLessEqual(r.lower_bound_sheets, reference.metrics.sheets_used)
                if r.status == "OPTIMAL":
                    self.assertLessEqual(report.metrics.sheets_used, reference.metrics.sheets_used)
                    self.assertFalse(r.timed_out)

    def test_heuristics_only_return_valid_layouts(self):
        solved = 0
        for fid, data in _fixtures("feasible"):
            problem = parse_problem(data["problem"])
            reference = validate_payload(data["problem"], data["solution"])
            for method in HEURISTICS:
                r = _solve(problem, method)
                with self.subTest(fixture=fid, method=method):
                    report = self.assert_result_contract(problem, r, f"{fid}/{method}")
                    self.assertNotEqual(r.status, "INFEASIBLE", "heurística não prova inviabilidade")
                    if r.lower_bound_sheets is not None:
                        self.assertLessEqual(r.lower_bound_sheets, reference.metrics.sheets_used)
                    solved += report is not None
        self.assertGreaterEqual(solved, 4, "as heurísticas têm de resolver parte das fixtures viáveis")

    def test_optimal_is_never_beaten(self):
        for fid, data in _fixtures("feasible"):
            problem = parse_problem(data["problem"])
            results = {m: _solve(problem, m) for m in REQUIRED_METHODS}
            sheets = {m: r.sheets_used for m, r in results.items() if r.solution is not None}
            lower = max(r.lower_bound_sheets for r in results.values() if r.lower_bound_sheets is not None)
            with self.subTest(fixture=fid):
                self.assertLessEqual(lower, min(sheets.values()))
                if results["exact"].status == "OPTIMAL":
                    self.assertEqual(sheets["exact"], min(sheets.values()))


class ImpossibleFixtures(Checks):
    def test_no_method_accepts_an_impossible_problem(self):
        for fid, data in _fixtures("impossible"):
            problem = parse_problem(data["problem"])
            self.assertEqual(validate_problem_spec(problem), [], fid)
            provable_by_necessary = bool(check_problem_necessary_conditions(problem))
            for method in REQUIRED_METHODS:
                r = _solve(problem, method)
                with self.subTest(fixture=fid, method=method):
                    self.assertIsNone(r.solution, "layout aceito para problema impossível")
                    self.assertIn(r.status, NOT_ACCEPTED)
                    self.assert_result_contract(problem, r)
                    if method == "exact":
                        self.assertEqual(r.status, "INFEASIBLE", "busca exata completa tem de provar")
                        self.assertFalse(r.timed_out)
                    elif r.status == "INFEASIBLE":
                        self.assertTrue(provable_by_necessary, "heurística declarou inviável sem prova")

    def test_area_is_not_feasibility(self):
        """Em 3 das 6 fixtures a área cabe e as condições necessárias passam; ainda assim é impossível."""
        area_fits = [fid for fid, data in _fixtures("impossible")
                     if not check_problem_necessary_conditions(parse_problem(data["problem"]))]
        self.assertGreaterEqual(len(area_fits), 3)
        for fid, data in _fixtures("impossible"):
            if fid in area_fits:
                r = _solve(parse_problem(data["problem"]), "exact")
                self.assertEqual((r.status, r.solution), ("INFEASIBLE", None), fid)


class Robustness(Checks):
    def test_invalid_problem_is_rejected_without_exception(self):
        good = parse_problem(_fixtures("feasible")[0][1]["problem"])
        bad = dataclasses.replace(good, unit="mm")  # str no lugar de Unit: inválido pela #15
        self.assertNotEqual(validate_problem_spec(bad), [])
        for method in REQUIRED_METHODS:
            r = _solve(bad, method, time_limit_s=1.0)
            with self.subTest(method=method):
                self.assertEqual((r.status, r.solution), ("UNKNOWN", None))

    def test_deterministic_and_pure(self):
        for fid, data in _fixtures("feasible")[:3]:
            problem = parse_problem(data["problem"])
            snapshot = copy.deepcopy(problem)
            for method in REQUIRED_METHODS:
                a = _solve(problem, method, seed=7)
                b = _solve(problem, method, seed=7)
                with self.subTest(fixture=fid, method=method):
                    self.assertEqual(a.solution, b.solution)
                    self.assertEqual((a.status, a.sheets_used, a.lower_bound_sheets),
                                     (b.status, b.sheets_used, b.lower_bound_sheets))
            self.assertEqual(problem, snapshot, "solve não pode mutar o problema")

    def test_timeout_returns_feasible_fallback(self):
        rng = random.Random(1604)
        raw = _random_problem(rng, 40, guillotine=True)
        problem = parse_problem(raw)
        self.assertEqual(validate_problem_spec(problem), [])
        start = time.monotonic()
        r = _solve(problem, "exact", time_limit_s=0.2)
        wall = time.monotonic() - start
        self.assertLess(wall, 5.0, "orçamento de tempo estourado")
        report = self.assert_result_contract(problem, r)
        self.assertIsNotNone(report, "timeout tem de devolver fallback factível")
        if r.status != "OPTIMAL":
            self.assertEqual(r.status, "FEASIBLE")
            self.assertTrue(r.timed_out or r.fallback_used, "FEASIBLE sem prova exige timeout ou fallback")

    def test_time_limit_is_respected_by_every_method(self):
        rng = random.Random(1605)
        problem = parse_problem(_random_problem(rng, 25, guillotine=False))
        for method in REQUIRED_METHODS:
            start = time.monotonic()
            r = _solve(problem, method, time_limit_s=0.5)
            with self.subTest(method=method):
                self.assertLess(time.monotonic() - start, 5.0)
                self.assert_result_contract(problem, r)

    def test_seeded_random_instances(self):
        rng = random.Random(3407)
        exact_solved = heuristic_solved = 0
        for i in range(8):
            raw = _random_problem(rng, rng.randint(3, 6), guillotine=bool(i % 2))
            problem = parse_problem(raw)
            self.assertEqual(validate_problem_spec(problem), [], raw)
            results = {m: _solve(problem, m, time_limit_s=1.0) for m in REQUIRED_METHODS}
            sheets = []
            for method, r in results.items():
                with self.subTest(instance=i, method=method):
                    report = self.assert_result_contract(problem, r, json.dumps(raw))
                    self.assertNotEqual(r.status, "INFEASIBLE", "toda instância gerada é viável")
                    if report is not None:
                        sheets.append(report.metrics.sheets_used)
                        heuristic_solved += method in HEURISTICS
            self.assertIsNotNone(results["exact"].solution, json.dumps(raw))
            exact_solved += 1
            self.assertLessEqual(max(r.lower_bound_sheets for r in results.values() if r.solution is not None), min(sheets))
            if results["exact"].status == "OPTIMAL":
                self.assertEqual(results["exact"].sheets_used, min(sheets))
        self.assertEqual(exact_solved, 8)
        self.assertGreaterEqual(heuristic_solved, 8)


class BenchmarkReport(Checks):
    @classmethod
    def setUpClass(cls):
        if not REPORT.is_file():
            raise AssertionError("falta experiments/04-optimization/reports/04b_benchmark.json")
        cls.doc = load_json_exact(REPORT)

    def test_header_and_same_budget(self):
        d = self.doc
        self.assertEqual(d["schema_version"], "engmath.04b.benchmark/1")
        self.assertGreater(Decimal(str(d["time_limit_s"])), 0)
        for m in REQUIRED_METHODS:
            self.assertIn(m, d["methods"])
        ids = [i["instance_id"] for i in d["instances"]]
        self.assertEqual(len(ids), len(set(ids)))
        for i in d["instances"]:
            self.assertEqual(set(i["results"]), set(d["methods"]), i["instance_id"])

    def test_covers_all_feasible_and_impossible_fixtures_unchanged(self):
        by_id = {i["instance_id"]: i for i in self.doc["instances"]}
        for prefix in ("feasible", "impossible"):
            for fid, data in _fixtures(prefix):
                with self.subTest(fixture=fid):
                    self.assertIn(fid, by_id)
                    self.assertEqual(parse_problem(by_id[fid]["problem"]), parse_problem(data["problem"]))
        self.assertGreater(len(by_id), 11, "inclua instâncias geradas além das fixtures")

    def test_every_reported_layout_revalidates(self):
        limit = float(self.doc["time_limit_s"])
        for inst in self.doc["instances"]:
            problem = parse_problem(inst["problem"])
            best = None
            for method, res in inst["results"].items():
                with self.subTest(instance=inst["instance_id"], method=method):
                    self.assertIn(res["status"], ACCEPTED | NOT_ACCEPTED)
                    self.assertLessEqual(float(res["elapsed_s"]), limit * 1.5 + 2.0, "mesmo orçamento para todos")
                    if res["solution"] is None:
                        self.assertIn(res["status"], NOT_ACCEPTED)
                        self.assertIsNone(res["sheets_used"])
                        self.assertIsNone(res["gap"])
                        continue
                    self.assertIn(res["status"], ACCEPTED)
                    parse_solution(res["solution"])
                    report = validate_payload(inst["problem"], res["solution"])
                    self.assertEqual(report.error_codes, [])
                    self.assertEqual(res["sheets_used"], report.metrics.sheets_used)
                    self.assertEqual(Decimal(str(res["gross_waste_mm2"])), report.metrics.gross_waste_area_mm2)
                    lb = res["lower_bound_sheets"]
                    self.assertLessEqual(lb, report.metrics.sheets_used)
                    gap = Fraction(Decimal(str(res["gap"])))
                    self.assertGreaterEqual(gap, 0)
                    self.assertEqual(gap == 0, lb == report.metrics.sheets_used)
                    best = report.metrics.sheets_used if best is None else min(best, report.metrics.sheets_used)
            for method, res in inst["results"].items():
                if best is not None:
                    if res["lower_bound_sheets"] is not None:
                        self.assertLessEqual(res["lower_bound_sheets"], best, inst["instance_id"])
                    if res["status"] == "OPTIMAL":
                        self.assertEqual(res["sheets_used"], best, inst["instance_id"])

    def test_impossible_fixtures_are_never_accepted_in_report(self):
        by_id = {i["instance_id"]: i for i in self.doc["instances"]}
        for fid, _ in _fixtures("impossible"):
            for method, res in by_id[fid]["results"].items():
                with self.subTest(fixture=fid, method=method):
                    self.assertIsNone(res["solution"])
                    self.assertIn(res["status"], NOT_ACCEPTED)
            exact = by_id[fid]["results"]["exact"]
            self.assertTrue(exact["status"] == "INFEASIBLE" or exact["timed_out"], fid)

    def test_validator_version_is_recorded(self):
        from nesting_validator import PROVISIONAL_CONTRACT_VERSION
        self.assertEqual(self.doc["validator_contract_version"], PROVISIONAL_CONTRACT_VERSION)


if __name__ == "__main__":
    unittest.main()
