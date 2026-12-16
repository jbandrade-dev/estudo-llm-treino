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


def _sheet(sid, w, h, kerf=0, trim=0, guil=True, stages=None, qty=1, grain=Grain.NONE):
    t = D(trim)
    return SheetSpec(sid, D(w), D(h), grain, D(kerf), TrimBorders(t, t, t, t), guil, stages, qty)


def _parts(spec):
    return tuple(PartSpec(f"p{j}", D(w), D(h), 1, rot, Grain.NONE) for j, (w, h, rot) in enumerate(spec))


# Instances where only the exact search finds the 1-sheet layout (review R1 of PR #52,
# revisoes/PR52-contraprova-kerf.py).  The heuristic incumbent cannot mask the B&B here,
# so they pin the kerf rule in `_fits` and the kerf in the normal positions.
KERF_CASES = [
    (98, 119, 4, True, 1, [(29, 80, True), (26, 107, True), (73, 28, True), (67, 21, True), (16, 20, True)]),
    (75, 92, 3, True, 1, [(20, 32, False), (67, 45, True), (42, 25, True), (14, 22, False), (14, 26, True)]),
    (100, 85, 3, False, 1, [(41, 73, True), (12, 65, True), (58, 21, True), (31, 29, True)]),
    (119, 78, 4, False, 2, [(89, 35, False), (2, 4, True), (20, 63, False), (112, 5, False), (5, 10, True)]),
]


def _kerf_problem(n, stages=None):
    w, h, k, g, q, ps = KERF_CASES[n]
    return ProblemSpec(Unit.MM, (_sheet("A", w, h, k, 0, g, stages, q),), _parts(ps), f"kerf_{n}")


class TestExactRegressionR1(unittest.TestCase):
    """Regressions from review R1 of PR #52 (B1, N1, N2)."""

    def test_only_exact_finds_one_sheet_with_kerf(self):
        for n in range(len(KERF_CASES)):
            problem = _kerf_problem(n)
            heur = [solve(problem, m, time_limit_s=10).sheets_used for m in ("first_fit", "guillotine")]
            r = solve(problem, "exact", time_limit_s=60)
            with self.subTest(case=n):
                self.assertTrue(all(x is None or x > 1 for x in heur), heur)
                _assert_invariants(self, problem, r)
                self.assertEqual(r.status, "OPTIMAL")
                self.assertEqual(r.sheets_used, 1)
                self.assertFalse(r.fallback_used)
                self.assertTrue(r.stats["exact_improved_heuristic"])

    def test_stage_limit_equal_to_required_is_allowed(self):
        for n in (0, 1):
            free = solve(_kerf_problem(n), "exact", time_limit_s=60)
            self.assertEqual(free.sheets_used, 1)
            needed = next(iter(free.report.metrics.guillotine_stages_by_sheet.values()))
            self.assertGreaterEqual(needed, 2)
            problem = _kerf_problem(n, stages=needed)
            r = solve(problem, "exact", time_limit_s=60)
            with self.subTest(case=n, stages=needed):
                _assert_invariants(self, problem, r)
                self.assertEqual(r.status, "OPTIMAL")
                self.assertEqual(r.sheets_used, 1)

    def test_parts_exactly_one_kerf_apart(self):
        # 2 parts of 48 + kerf 4 = 100 exactly: only fits with a gap equal to the kerf
        for guil in (True, False):
            problem = ProblemSpec(Unit.MM, (_sheet("A", 100, 30, kerf=4, guil=guil, stages=1),),
                                  (PartSpec("p", D(48), D(30), 2, False, Grain.NONE),), "kerf_exact")
            for m in METHODS:
                r = solve(problem, m, time_limit_s=10)
                with self.subTest(guil=guil, method=m):
                    _assert_invariants(self, problem, r)
                    self.assertEqual((r.status, r.sheets_used), ("OPTIMAL", 1))

    def test_unlimited_stock_needs_two_sheets(self):
        problem = ProblemSpec(Unit.MM, (_sheet("A", 110, 110, kerf=3, trim=5, stages=2, qty=None),),
                              (PartSpec("p", D(100), D(100), 2, False, Grain.NONE),), "unlimited")
        for m in METHODS:
            r = solve(problem, m, time_limit_s=10)
            with self.subTest(method=m):
                _assert_invariants(self, problem, r)
                self.assertEqual((r.status, r.sheets_used), ("OPTIMAL", 2))

    def test_part_width_equal_to_usable_width(self):
        problem = ProblemSpec(Unit.MM, (_sheet("A", 110, 110, kerf=3, trim=5, stages=2),),
                              (PartSpec("p", D(100), D(40), 1, False, Grain.NONE),), "full_width")
        for m in METHODS:
            r = solve(problem, m, time_limit_s=10)
            with self.subTest(method=m):
                _assert_invariants(self, problem, r)
                self.assertEqual((r.status, r.sheets_used), ("OPTIMAL", 1))

    def test_two_sheet_types_secondary_objective(self):
        # LB is 1 sheet; heuristics open the largest sheet, which is not area-optimal.
        problem = ProblemSpec(Unit.MM, (_sheet("big", 100, 100), _sheet("small", 60, 60)),
                              (PartSpec("p", D(50), D(50), 1, True, Grain.NONE),), "two_types")
        for m in ("first_fit", "guillotine"):
            r = solve(problem, m, time_limit_s=5)
            with self.subTest(method=m):
                _assert_invariants(self, problem, r)
                self.assertEqual((r.status, r.sheets_used), ("FEASIBLE", 1))
                self.assertEqual(r.solution.sheets[0].sheet_id, "big")
        r = solve(problem, "exact", time_limit_s=10)
        _assert_invariants(self, problem, r)
        self.assertEqual((r.status, r.sheets_used), ("OPTIMAL", 1))
        self.assertEqual(r.solution.sheets[0].sheet_id, "small")
        self.assertEqual(r.report.metrics.total_sheet_area_mm2, D(3600))
        self.assertFalse(r.fallback_used)
        self.assertTrue(r.stats["exact_improved_heuristic"])

    def test_gap_formula(self):
        # area LB says 1 sheet, geometry needs 2: gap = (2 - 1) / 2
        problem = ProblemSpec(Unit.MM, (_sheet("A", 100, 100, qty=None),),
                              (PartSpec("p", D(60), D(60), 2, True, Grain.NONE),), "gap")
        r = solve(problem, "exact", time_limit_s=10)
        self.assertEqual((r.status, r.sheets_used, r.lower_bound_sheets), ("OPTIMAL", 2, 1))
        self.assertEqual(r.gap, D("0.5"))
        self.assertEqual(r.to_dict()["gap"], "0.5")

    def test_exact_max_items_boundary(self):
        def problem(n):
            return ProblemSpec(Unit.MM, (_sheet("A", 1000, 1000, qty=None),),
                               (PartSpec("p", D(100), D(100), n, False, Grain.NONE),), f"n{n}")
        at = solve(problem(EXACT_MAX_ITEMS), "exact", time_limit_s=10)
        self.assertNotIn("exact_skipped", at.stats)
        self.assertEqual(at.status, "OPTIMAL")
        over = solve(problem(EXACT_MAX_ITEMS + 1), "exact", time_limit_s=10)
        self.assertIn("exact_skipped", over.stats)
        self.assertTrue(over.fallback_used)

    def test_timeout_flags(self):
        # small/2: the heuristic layout is the best known and the exact search
        # cannot prove or beat it in 0.3 s, so the result is the heuristic fallback.
        problem = generate_instance(2, "small")
        r = solve(problem, "exact", time_limit_s=0.3)
        _assert_invariants(self, problem, r)
        self.assertTrue(r.timed_out)
        self.assertFalse(r.stats["exact_improved_heuristic"])
        self.assertTrue(r.fallback_used)
        self.assertEqual(r.status, "FEASIBLE")
        self.assertLess(r.elapsed_s, 5)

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
