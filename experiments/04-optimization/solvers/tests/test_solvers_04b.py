"""Executor tests for the #16 nesting solvers (CPU, stdlib only)."""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

SOLVERS_DIR = Path(__file__).resolve().parents[1]
REFERENCE_DIR = SOLVERS_DIR.parent / "reference"
REPORTS_DIR = SOLVERS_DIR.parent / "reports"
for _p in (SOLVERS_DIR, REFERENCE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nesting_solvers import EXACT_MAX_ITEMS, METHODS, solution_to_dict, solve  # noqa: E402
from nesting_solvers.exact import min_guillotine_stages  # noqa: E402
from nesting_solvers.instances import generate_instance  # noqa: E402
from nesting_validator import (  # noqa: E402
    Grain,
    PartSpec,
    Placement,
    ProblemSpec,
    SheetLayout,
    SheetSpec,
    SolutionSpec,
    TrimBorders,
    Unit,
    load_json_exact,
    parse_problem,
    parse_solution,
    validate_payload,
    validate_solution,
)

FIXTURES = REFERENCE_DIR / "fixtures"
D = Decimal


def _fixture(name):
    raw = load_json_exact(FIXTURES / name)
    return raw, parse_problem(raw["problem"])


def _assert_invariants(tc, problem, r):
    tc.assertIn(r.status, ("OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN"))
    if r.solution is not None:
        rep = validate_solution(problem, r.solution)
        tc.assertTrue(rep.is_valid, rep.error_codes)
        tc.assertEqual(rep.violations, ())
        tc.assertIn(r.status, ("OPTIMAL", "FEASIBLE"))
        tc.assertEqual(r.sheets_used, rep.metrics.sheets_used)
        tc.assertEqual(r.gross_waste_mm2, rep.metrics.gross_waste_area_mm2)
        if r.lower_bound_sheets is not None:
            tc.assertLessEqual(r.lower_bound_sheets, r.sheets_used)
    else:
        tc.assertIn(r.status, ("INFEASIBLE", "UNKNOWN"))
    if r.status == "INFEASIBLE":
        tc.assertEqual(r.method, "exact")
        tc.assertFalse(r.timed_out)
        tc.assertIsNotNone(r.infeasibility_proof)


class TestFixtures(unittest.TestCase):
    def test_feasible_fixtures_solved_by_exact(self):
        for f in sorted(FIXTURES.glob("feasible_*.json")):
            raw, problem = _fixture(f.name)
            ref = parse_solution(raw["solution"])
            r = solve(problem, "exact", time_limit_s=20)
            with self.subTest(f.name):
                _assert_invariants(self, problem, r)
                self.assertIsNotNone(r.solution)
                self.assertEqual(r.status, "OPTIMAL")
                self.assertLessEqual(r.sheets_used, len(ref.sheets))

    def test_impossible_fixtures(self):
        for f in sorted(FIXTURES.glob("impossible_*.json")):
            raw, problem = _fixture(f.name)
            for m in METHODS:
                r = solve(problem, m, time_limit_s=20)
                with self.subTest(f.name, method=m):
                    _assert_invariants(self, problem, r)
                    self.assertIsNone(r.solution)
                    if m == "exact":
                        self.assertEqual(r.status, "INFEASIBLE")
                    else:
                        self.assertEqual(r.status, "UNKNOWN")

    def test_heuristics_on_feasible_fixtures(self):
        for f in sorted(FIXTURES.glob("feasible_*.json")):
            raw, problem = _fixture(f.name)
            for m in ("first_fit", "guillotine"):
                with self.subTest(f.name, method=m):
                    _assert_invariants(self, problem, solve(problem, m, time_limit_s=5))

    def test_pinwheel_guillotine_needs_exact_or_guillotine(self):
        # feasible_03 is a non-guillotine pinwheel sheet; the guillotine heuristic solves it anyway
        raw, problem = _fixture("feasible_03_non_guillotine_pinwheel_cnc.json")
        self.assertIsNotNone(solve(problem, "guillotine", time_limit_s=5).solution)


class TestGuillotinePruning(unittest.TestCase):
    def test_stage_function_matches_validator_on_accepted_layouts(self):
        checked = 0
        for seed in range(12):
            problem = generate_instance(seed, "medium")
            sheet_map = problem.sheet_map()
            for m in ("first_fit", "guillotine"):
                r = solve(problem, m, time_limit_s=5)
                if r.solution is None:
                    continue
                stages = r.report.metrics.guillotine_stages_by_sheet
                part_map = problem.part_map()
                for layout in r.solution.sheets:
                    spec = sheet_map[layout.sheet_id]
                    if not spec.guillotine_required:
                        continue
                    rects = []
                    for p in layout.placements:
                        part = part_map[p.part_id]
                        w, h = (part.height_mm, part.width_mm) if p.rotation_deg in (90, 270) else (part.width_mm, part.height_mm)
                        rects.append((p.x_mm, p.y_mm, p.x_mm + w, p.y_mm + h))
                    self.assertEqual(min_guillotine_stages(rects, spec.kerf_mm), stages[layout.sheet_instance_id])
                    checked += 1
        self.assertGreater(checked, 10)

    def test_stage_function_rejects_pinwheel(self):
        raw = load_json_exact(FIXTURES / "invalid_08_guillotine_pinwheel.json")
        problem = parse_problem(raw["problem"])
        sol = parse_solution(raw["solution"])
        part_map = problem.part_map()
        layout = sol.sheets[0]
        rects = []
        for p in layout.placements:
            part = part_map[p.part_id]
            w, h = (part.height_mm, part.width_mm) if p.rotation_deg in (90, 270) else (part.width_mm, part.height_mm)
            rects.append((p.x_mm, p.y_mm, p.x_mm + w, p.y_mm + h))
        self.assertIsNone(min_guillotine_stages(rects, problem.sheets[0].kerf_mm))

    def test_pruning_does_not_change_exact_result(self):
        compared = 0
        for seed in range(10):
            problem = generate_instance(seed, "tiny")
            a = solve(problem, "exact", time_limit_s=10)
            b = solve(problem, "exact", time_limit_s=10, _exact_guillotine_pruning=False)
            if a.timed_out or b.timed_out:
                continue
            compared += 1
            with self.subTest(problem.problem_id):
                self.assertEqual(a.status, b.status)
                self.assertEqual(a.sheets_used, b.sheets_used)
                if a.report is not None:
                    self.assertEqual(a.report.metrics.total_sheet_area_mm2, b.report.metrics.total_sheet_area_mm2)
        self.assertGreaterEqual(compared, 6)


def _brute_force_one_sheet(problem: ProblemSpec, step: Decimal) -> bool:
    """Independent oracle: does any layout on ONE sheet on a `step` grid pass the validator?

    Exhaustive over grid positions and allowed rotations; only for tiny cases.
    """
    sheet = problem.sheets[0]
    items = [(p, k) for p in problem.parts for k in range(p.quantity)]
    xs = []
    x = sheet.usable_x0
    while x < sheet.usable_x1:
        xs.append(x)
        x += step
    ys = []
    y = sheet.usable_y0
    while y < sheet.usable_y1:
        ys.append(y)
        y += step
    choices = []
    for part, k in items:
        opts = []
        for rot in ((0, 90) if part.allow_rotation else (0,)):
            w, h = (part.height_mm, part.width_mm) if rot == 90 else (part.width_mm, part.height_mm)
            for xx in xs:
                if xx + w > sheet.usable_x1:
                    continue
                for yy in ys:
                    if yy + h > sheet.usable_y1:
                        continue
                    opts.append(Placement(f"{part.part_id}#{k + 1}", part.part_id, xx, yy, rot))
        choices.append(opts)

    def rect(pl):
        part = problem.part_map()[pl.part_id]
        w, h = (part.height_mm, part.width_mm) if pl.rotation_deg == 90 else (part.width_mm, part.height_mm)
        return pl.x_mm, pl.y_mm, pl.x_mm + w, pl.y_mm + h

    k = sheet.kerf_mm

    def rec(i, chosen):
        if i == len(choices):
            sol = SolutionSpec(Unit.MM, (SheetLayout("S1", sheet.sheet_id, tuple(chosen)),), "brute")
            return validate_solution(problem, sol).is_valid
        for pl in choices[i]:
            a = rect(pl)
            ok = True
            for other in chosen:
                b = rect(other)
                if max(max(a[0] - b[2], b[0] - a[2]), max(a[1] - b[3], b[1] - a[3])) < k:
                    ok = False
                    break
            if ok and rec(i + 1, chosen + [pl]):
                return True
        return False

    return rec(0, [])


class TestExactAgainstBruteForce(unittest.TestCase):
    """Exact one-sheet verdicts agree with an exhaustive grid search."""

    def _cases(self):
        sheets = [
            dict(w=60, h=40, kerf=0, guil=True, stages=None),
            dict(w=60, h=40, kerf=10, guil=False, stages=None),
            dict(w=50, h=50, kerf=0, guil=True, stages=2),
            dict(w=70, h=30, kerf=10, guil=True, stages=None),
        ]
        part_sets = [
            [(30, 20, 2, True), (20, 20, 1, True)],
            [(40, 20, 1, False), (20, 30, 2, True)],
            [(30, 30, 1, True), (20, 20, 2, False)],
            [(20, 10, 3, True), (30, 20, 1, True)],
            [(30, 20, 2, True), (20, 30, 1, False)],
        ]
        for si, s in enumerate(sheets):
            for pi, ps in enumerate(part_sets):
                sheet = SheetSpec("s", D(s["w"]), D(s["h"]), Grain.NONE, D(s["kerf"]), TrimBorders(),
                                  s["guil"], s["stages"], 1)
                parts = tuple(
                    PartSpec(f"p{j}", D(w), D(h), q, rot, Grain.NONE) for j, (w, h, q, rot) in enumerate(ps)
                )
                yield f"s{si}p{pi}", ProblemSpec(Unit.MM, (sheet,), parts, f"bf_{si}_{pi}")

    def test_agreement(self):
        n_feasible = n_infeasible = 0
        for name, problem in self._cases():
            r = solve(problem, "exact", time_limit_s=20)
            self.assertFalse(r.timed_out, name)
            brute = _brute_force_one_sheet(problem, D(10))
            with self.subTest(name):
                _assert_invariants(self, problem, r)
                self.assertEqual(r.status == "OPTIMAL", brute)
                self.assertEqual(r.status == "INFEASIBLE", not brute)
            n_feasible += brute
            n_infeasible += not brute
        self.assertGreater(n_feasible, 3)
        self.assertGreater(n_infeasible, 3)


class TestRobustness(unittest.TestCase):
    def test_random_instances_never_accept_invalid(self):
        for cls, n in (("tiny", 8), ("small", 6), ("medium", 4), ("large", 2)):
            for seed in range(n):
                problem = generate_instance(seed, cls)
                for m in METHODS:
                    r = solve(problem, m, time_limit_s=0.5)
                    with self.subTest(problem.problem_id, method=m):
                        _assert_invariants(self, problem, r)

    def test_exact_timeout_falls_back(self):
        problem = generate_instance(1, "small")  # needs >1 s to prove
        r = solve(problem, "exact", time_limit_s=0.2)
        self.assertLess(r.elapsed_s, 5)
        self.assertTrue(r.timed_out or r.status == "OPTIMAL")
        self.assertIsNotNone(r.solution)
        _assert_invariants(self, problem, r)

    def test_large_instance_uses_heuristic_fallback(self):
        problem = generate_instance(0, "large")
        self.assertGreater(sum(p.quantity for p in problem.parts), EXACT_MAX_ITEMS)
        r = solve(problem, "exact", time_limit_s=0.2)
        self.assertIsNotNone(r.solution)
        self.assertTrue(r.fallback_used)
        _assert_invariants(self, problem, r)

    def test_invalid_problem_unknown(self):
        problem = ProblemSpec("mm", (SheetSpec("s", D(10), D(10)),), (PartSpec("p", D(5), D(5)),))
        for m in METHODS:
            r = solve(problem, m, time_limit_s=1)
            self.assertEqual(r.status, "UNKNOWN")
            self.assertIsNone(r.solution)
            self.assertTrue(r.problem_violations)

    def test_bad_arguments(self):
        _, problem = _fixture("feasible_01_basic_guillotine_kerf.json")
        with self.assertRaises(ValueError):
            solve(problem, "nope")
        with self.assertRaises(ValueError):
            solve(problem, "exact", time_limit_s=0)

    def test_deterministic(self):
        problem = generate_instance(3, "medium")
        for m in METHODS:
            a = solve(problem, m, time_limit_s=1, seed=7)
            b = solve(problem, m, time_limit_s=1, seed=7)
            self.assertEqual(a.solution, b.solution)

    def test_solution_dict_roundtrip(self):
        raw, problem = _fixture("feasible_04_unit_conversion_cm_and_in.json")
        r = solve(problem, "guillotine", time_limit_s=2)
        rep = validate_payload(raw["problem"], solution_to_dict(r.solution))
        self.assertTrue(rep.is_valid, rep.error_codes)

    def test_area_bound_is_not_feasibility(self):
        # impossible_01: area LB says 1 sheet, yet no layout exists
        _, problem = _fixture("impossible_01_area_fits_geometry_fails.json")
        r = solve(problem, "exact", time_limit_s=5)
        self.assertEqual(r.lower_bound_sheets, 1)
        self.assertEqual(r.status, "INFEASIBLE")
        self.assertEqual(r.infeasibility_proof, "exhaustive_search")


class TestBenchmark(unittest.TestCase):
    def test_cli_small_suite(self):
        import benchmark  # solvers/benchmark.py

        with tempfile.TemporaryDirectory() as td:
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                rc = benchmark.main(["--time-limit", "0.3", "--out", td, "--suite", json.dumps({"tiny": 1})])
            self.assertEqual(rc, 0)
            rep = json.loads((Path(td) / "04b_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["schema_version"], "engmath.04b.benchmark/1")
            self.assertEqual(len(rep["instances"]), 12)

    def test_committed_report(self):
        path = REPORTS_DIR / "04b_benchmark.json"
        if not path.exists():
            self.skipTest("report not generated yet")
        rep = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], "engmath.04b.benchmark/1")
        self.assertEqual(rep["methods"], list(METHODS))
        self.assertEqual(rep["validator_contract_version"], "0.2.0-provisional")
        self.assertTrue(rep["validator_git_sha"])
        ids = {i["instance_id"] for i in rep["instances"]}
        for f in FIXTURES.glob("*.json"):
            if f.name.startswith(("feasible_", "impossible_")):
                self.assertIn(f.stem, ids)
        for inst in rep["instances"]:
            for m in METHODS:
                r = inst["results"][m]
                if r["solution"] is None:
                    self.assertIn(r["status"], ("INFEASIBLE", "UNKNOWN"))
                    continue
                v = validate_payload(inst["problem"], r["solution"])
                with self.subTest(inst["instance_id"], method=m):
                    self.assertTrue(v.is_valid, v.error_codes)
                    self.assertEqual(r["sheets_used"], v.metrics.sheets_used)
                    self.assertEqual(Decimal(r["gross_waste_mm2"]), v.metrics.gross_waste_area_mm2)
                    if inst.get("expected_problem_feasible") is False:
                        self.fail("solution recorded for an impossible fixture")


if __name__ == "__main__":
    unittest.main()
