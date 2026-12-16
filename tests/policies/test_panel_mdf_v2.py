"""Executor tests for PANEL_MDF_V2 (issue #23).

The oracle below is independent of the implementation: it works in
fractions.Fraction, and builds each part as ceil((U - i) / n) units, a closed
form that equals the "leftover to the leftmost parts" rule without using
divmod or the module's helpers.
"""
import copy
import sys
from pathlib import Path
import itertools
import unittest
from decimal import Decimal
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engmath.engine import calculate_cabinet
from engmath.policies.panel_mdf_v2 import (
    POLICY_VERSION, RESOLUTION_MM, TOLERANCE_MM, ValidationError,
    calculate_cabinet_v2, split_even, to_units,
)

RES = Fraction(1, 2)
SPEC = {
    "width_mm": 1000, "height_mm": 2000, "depth_mm": 500, "panel_mm": 18,
    "assembly": "entre_laterais", "back_mm": 3, "dividers": 2,
    "shelves_per_bay": 2, "doors": 3, "gap_mm": 3,
    "panel_cost_m2": 150, "back_cost_m2": 50, "edge_cost_m": 7, "waste_pct": 10,
}


def oracle_split(total, n):
    units = Fraction(total) / RES
    assert units.denominator == 1
    u = units.numerator
    return [(-(-(u - i) // n)) * RES for i in range(n)]  # ceil((u - i) / n)


def F(s):
    return Fraction(str(s))


class SplitEvenTests(unittest.TestCase):
    def test_anchor_1000mm_two_dividers(self):
        bays = split_even(Decimal(1000) - 4 * 18, 3)
        self.assertEqual(bays, [Decimal("309.5"), Decimal("309.5"), Decimal("309.0")])
        self.assertEqual(sum(bays), Decimal(928))

    def test_matches_independent_oracle(self):
        for u in range(1, 1200):
            total = Fraction(u) * RES
            for n in range(1, 6):
                if u < n:
                    with self.assertRaises(ValidationError):
                        split_even(Decimal(total.numerator) / total.denominator, n)
                    continue
                got = [F(x) for x in split_even(Decimal(total.numerator) / total.denominator, n)]
                self.assertEqual(got, oracle_split(total, n), (u, n))
                self.assertEqual(sum(got), total)
                self.assertLessEqual(max(got) - min(got), RES)
                self.assertEqual(got, sorted(got, reverse=True))  # leftovers on the left

    def test_rejects_off_grid_and_bad_n(self):
        for bad in ("100.2", "0.25", "nan", "inf"):
            with self.assertRaises(ValidationError):
                split_even(bad, 2)
        for n in (0, -1, True, 2.0, "2"):
            with self.assertRaises(ValidationError):
                split_even(100, n)

    def test_to_units(self):
        self.assertEqual(to_units("18"), 36)
        self.assertEqual(to_units(Decimal("0.5")), 1)
        with self.assertRaises(ValidationError):
            to_units("18.3")


class CabinetV2Tests(unittest.TestCase):
    def test_anchor_case(self):
        r = calculate_cabinet_v2(SPEC)
        self.assertEqual(r["policy"], POLICY_VERSION)
        self.assertEqual(r["dimensions"]["bays_mm"], ["309.5", "309.5", "309"])
        self.assertEqual(r["dimensions"]["door_widths_mm"], ["329.5", "329.5", "329"])
        shelves = [(p["qty"], p["length_mm"]) for p in r["pieces"] if p["part"] == "prateleira"]
        self.assertEqual(shelves, [(4, "305.5"), (2, "305")])
        doors = [(p["qty"], p["length_mm"], p["width_mm"]) for p in r["pieces"]
                 if p["part"] == "porta_sobreposta"]
        self.assertEqual(doors, [(2, "1994", "329.5"), (1, "1994", "329")])
        self.assertEqual(r["resolution_mm"], "0.5")
        self.assertEqual(r["tolerance_mm"], "0.5")
        self.assertTrue(any("Não autoriza fabricação" in w for w in r["scope_warnings"]))

    def test_rejects_off_grid_inputs_instead_of_rounding(self):
        for k, v in (("width_mm", "1000.3"), ("gap_mm", "2.75"), ("depth_mm", "500.1")):
            with self.assertRaises(ValidationError):
                calculate_cabinet_v2(dict(SPEC, **{k: v}))

    def test_v1_rejections_preserved(self):
        for bad in ({"width_mm": 250}, {"dividers": 4}, {"extra": 1}):
            with self.assertRaises(ValidationError):
                calculate_cabinet_v2(dict(SPEC, **bad))
        with self.assertRaises(ValidationError):
            calculate_cabinet_v2({k: v for k, v in SPEC.items() if k != "gap_mm"})

    def test_v1_unchanged_and_input_not_mutated(self):
        before = calculate_cabinet(SPEC)
        spec = copy.deepcopy(SPEC)
        calculate_cabinet_v2(spec)
        self.assertEqual(spec, SPEC)
        self.assertEqual(calculate_cabinet(SPEC), before)
        self.assertEqual(before["policy"], "PANEL_MDF_V1")

    def test_deterministic(self):
        self.assertEqual(calculate_cabinet_v2(SPEC), calculate_cabinet_v2(SPEC))

    def test_invariants_over_grid(self):
        checked = 0
        for W, t, n_div, doors, gap, asm in itertools.product(
                ("700", "1000", "1000.5", "1201", "1799.5", "2400"), (15, 18, 25),
                range(0, 4), range(0, 5), ("2", "3", "4.5"),
                ("entre_laterais", "tampo_sobre_laterais")):
            spec = dict(SPEC, width_mm=W, panel_mm=t, dividers=n_div, doors=doors,
                        gap_mm=gap, assembly=asm)
            try:
                v1 = calculate_cabinet(spec)
            except ValidationError:
                with self.assertRaises(ValidationError):
                    calculate_cabinet_v2(spec)
                continue
            r = calculate_cabinet_v2(spec)
            checked += 1
            Wf, tf, gf = F(W), F(t), F(gap)
            bays = [F(b) for b in r["dimensions"]["bays_mm"]]
            self.assertEqual(bays, oracle_split(Wf - (n_div + 2) * tf, n_div + 1))
            self.assertEqual(sum(bays) + (n_div + 2) * tf, Wf)
            self.assertLessEqual(abs(bays[0] - F(v1["dimensions"]["opening_width_mm"])), RES)
            self.assertLessEqual(abs(bays[-1] - F(v1["dimensions"]["opening_width_mm"])), RES)
            leaves = [F(d) for d in r["dimensions"]["door_widths_mm"]]
            self.assertEqual(len(leaves), doors)
            if doors:
                self.assertEqual(sum(leaves) + gf * (doors + 1), Wf)
                self.assertEqual(leaves, oracle_split(Wf - gf * (doors + 1), doors))
            shelves = sum(p["qty"] for p in r["pieces"] if p["part"] == "prateleira")
            self.assertEqual(shelves, (n_div + 1) * SPEC["shelves_per_bay"])
            for p in r["pieces"]:
                for k in ("length_mm", "width_mm"):
                    self.assertEqual((F(p[k]) / RES).denominator, 1, (spec, p))
                    self.assertGreater(F(p[k]), 0)
            self.assertEqual(r["totals"]["pieces"], v1["totals"]["pieces"])
            self.assertEqual(sum(p["qty"] for p in r["pieces"]), r["totals"]["pieces"])
        self.assertGreater(checked, 300)

    def test_constants(self):
        self.assertEqual(RESOLUTION_MM, Decimal("0.5"))
        self.assertEqual(TOLERANCE_MM, Decimal("0.5"))


if __name__ == "__main__":
    unittest.main()
