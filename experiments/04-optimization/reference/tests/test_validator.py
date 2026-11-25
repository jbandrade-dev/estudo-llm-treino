"""Comprehensive stdlib unittest suite for the reference nesting validator."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any

REFERENCE_DIR = Path(__file__).resolve().parents[1]
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

from nesting_validator import (
    PROVISIONAL_CONTRACT_VERSION,
    PROVISIONAL_FORMAT_STATUS,
    ContractValidationError,
    Unit,
    ViolationCode,
    check_problem_necessary_conditions,
    cli,
    format_decimal,
    load_json_exact,
    parse_problem,
    parse_solution,
    to_mm,
    validate_fixture_dict,
    validate_payload,
    validate_problem_spec,
    validate_solution,
)


def _base_problem(
    *,
    unit: str = "mm",
    sheet_overrides: dict[str, Any] | None = None,
    parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sheet: dict[str, Any] = {
        "sheet_id": "s1",
        "width": 1000,
        "height": 600,
        "grain": "none",
        "kerf": 0,
        "trim": {"left": 0, "right": 0, "top": 0, "bottom": 0},
        "guillotine_required": True,
        "quantity": 1,
    }
    if sheet_overrides:
        sheet.update(sheet_overrides)
    default_parts = parts or [
        {
            "part_id": "p_a",
            "width": 400,
            "height": 300,
            "quantity": 1,
            "allow_rotation": True,
            "grain": "none",
        }
    ]
    return {
        "problem_id": "test_prob",
        "unit": unit,
        "sheets": [sheet],
        "parts": default_parts,
    }


def _base_solution(
    placements: list[dict[str, Any]],
    *,
    unit: str = "mm",
    sheet_id: str = "s1",
    cuts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sheet_layout: dict[str, Any] = {
        "sheet_instance_id": "sheet_1",
        "sheet_id": sheet_id,
        "placements": placements,
    }
    if cuts is not None:
        sheet_layout["cuts"] = cuts
    return {
        "solution_id": "test_sol",
        "unit": unit,
        "sheets": [sheet_layout],
    }


class TestUnitsAndDecimalDeterminism(unittest.TestCase):
    """Verify exact Decimal arithmetic, unit conversions, and contract parsing."""

    def test_exact_unit_conversions_to_mm(self) -> None:
        self.assertEqual(to_mm(Decimal("12.5"), Unit.MM), Decimal("12.5"))
        self.assertEqual(to_mm(Decimal("12.5"), Unit.CM), Decimal("125.0"))
        self.assertEqual(to_mm(Decimal("1.25"), Unit.M), Decimal("1250.00"))
        self.assertEqual(to_mm(Decimal("10"), Unit.IN), Decimal("254.0"))

    def test_format_decimal_clean_no_scientific_notation(self) -> None:
        self.assertEqual(format_decimal(Decimal("0.00")), "0")
        self.assertEqual(format_decimal(Decimal("-0.0")), "0")
        self.assertEqual(format_decimal(Decimal("1000.00")), "1000")
        self.assertEqual(format_decimal(Decimal("120.50")), "120.5")
        self.assertEqual(format_decimal(Decimal("0.0000001")), "0.0000001")

    def test_decimal_avoids_binary_float_drift_via_json_exact(self) -> None:
        # 0.1 + 0.2 == 0.3 exactly in Decimal (whereas binary float gives 0.30000000000000004).
        fixture_json = json.dumps(
            {
                "problem": {
                    "problem_id": "decimal_01_02_03",
                    "unit": "mm",
                    "sheets": [
                        {
                            "sheet_id": "s1",
                            "width": 10,
                            "height": 10,
                            "kerf": 0.2,
                            "guillotine_required": True,
                            "quantity": 1,
                        }
                    ],
                    "parts": [
                        {
                            "part_id": "strip",
                            "width": 0.1,
                            "height": 1,
                            "quantity": 2,
                            "allow_rotation": False,
                        }
                    ],
                },
                "solution": {
                    "solution_id": "sol_exact",
                    "unit": "mm",
                    "sheets": [
                        {
                            "sheet_instance_id": "sheet_1",
                            "sheet_id": "s1",
                            "placements": [
                                {"placement_id": "p1", "part_id": "strip", "x": 0, "y": 0},
                                {"placement_id": "p2", "part_id": "strip", "x": 0.3, "y": 0},
                            ],
                        }
                    ],
                },
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "decimal_trap.json"
            path.write_text(fixture_json, encoding="utf-8")
            loaded = load_json_exact(path)
            self.assertIsInstance(loaded["problem"]["sheets"][0]["kerf"], Decimal)
            self.assertIsInstance(loaded["solution"]["sheets"][0]["placements"][1]["x"], Decimal)
            report = validate_fixture_dict(loaded)
            self.assertTrue(report.is_valid, report.to_dict())
            self.assertEqual(report.error_codes, [])

            # Micro-violation by 1e-12 mm must be detected (no epsilon tolerance).
            loaded["solution"]["sheets"][0]["placements"][1]["x"] = Decimal("0.299999999999")
            report_bad = validate_fixture_dict(loaded)
            self.assertFalse(report_bad.is_valid)
            self.assertEqual(report_bad.error_codes, [ViolationCode.KERF_VIOLATION.value])

    def test_mixed_inches_cm_and_mm_exact_validation(self) -> None:
        # Sheet in inches: 40x20 in = 1016x508 mm; kerf 0.1 in = 2.54 mm; trim 0.5 in = 12.7 mm.
        # Part 1 in inches: 10x10 in = 254x254 mm. Part 2 overridden in cm: 20x10 cm = 200x100 mm.
        problem = {
            "problem_id": "mixed_units",
            "unit": "in",
            "sheets": [
                {
                    "sheet_id": "s_in",
                    "width": 40,
                    "height": 20,
                    "kerf": "0.1",
                    "trim": {"left": "0.5", "right": "0.5", "top": "0.5", "bottom": "0.5"},
                    "guillotine_required": True,
                    "quantity": 1,
                }
            ],
            "parts": [
                {"part_id": "p_in", "width": 10, "height": 10, "quantity": 1},
                {"part_id": "p_cm", "unit": "cm", "width": 20, "height": 10, "quantity": 1},
            ],
        }
        # p_in: [12.7, 12.7, 266.7, 266.7]; + 2.54 kerf -> x = 269.24
        solution = _base_solution(
            [
                {"placement_id": "a", "part_id": "p_in", "x": "12.7", "y": "12.7"},
                {"placement_id": "b", "part_id": "p_cm", "x": "269.24", "y": "12.7"},
            ],
            unit="mm",
            sheet_id="s_in",
        )
        report = validate_payload(problem, solution)
        self.assertTrue(report.is_valid, report.to_dict())

        # Shift by 0.0001 mm into kerf band -> KERF_VIOLATION.
        solution["sheets"][0]["placements"][1]["x"] = "269.2399"
        report_bad = validate_payload(problem, solution)
        self.assertFalse(report_bad.is_valid)
        self.assertEqual(report_bad.error_codes, [ViolationCode.KERF_VIOLATION.value])

    def test_invalid_units_and_non_finite_or_boolean_values_rejected(self) -> None:
        problem_bad_unit = _base_problem(unit="ft")
        sol = _base_solution([{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}])
        rep = validate_payload(problem_bad_unit, sol)
        self.assertFalse(rep.is_valid)
        self.assertEqual(rep.error_codes, [ViolationCode.INVALID_UNIT.value])

        problem_missing_unit = _base_problem()
        del problem_missing_unit["unit"]
        rep_missing = validate_payload(problem_missing_unit, sol)
        self.assertFalse(rep_missing.is_valid)
        self.assertEqual(rep_missing.error_codes, [ViolationCode.INVALID_UNIT.value])

        for bad_num in ("NaN", "Infinity", "-Infinity", float("inf"), True, False, None, ""):
            prob = _base_problem(sheet_overrides={"width": bad_num})
            rep_num = validate_payload(prob, sol)
            self.assertFalse(rep_num.is_valid)
            self.assertIn(ViolationCode.INVALID_DIMENSIONS.value, rep_num.error_codes)

    def test_deterministic_repeated_validation_output(self) -> None:
        problem = _base_problem(
            sheet_overrides={"kerf": 4, "trim": {"left": 10, "right": 10, "top": 10, "bottom": 10}},
            parts=[{"part_id": "p_a", "width": 300, "height": 200, "quantity": 2}],
        )
        solution = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p_a", "x": 10, "y": 10},
                {"placement_id": "p2", "part_id": "p_a", "x": 314, "y": 10},
            ]
        )
        first = json.dumps(validate_payload(problem, solution).to_dict(), sort_keys=True)
        second = json.dumps(validate_payload(problem, solution).to_dict(), sort_keys=True)
        self.assertEqual(first, second)
        parsed = json.loads(first)
        self.assertEqual(parsed["contract_version"], PROVISIONAL_CONTRACT_VERSION)
        self.assertEqual(parsed["format_status"], PROVISIONAL_FORMAT_STATUS)


class TestGeometryBoundsAndTrim(unittest.TestCase):
    """Test positive/negative geometry, overlap, sheet bounds, and trim borders."""

    def test_exact_zero_kerf_tiling_100_percent_utilization(self) -> None:
        problem = _base_problem(
            sheet_overrides={"width": 800, "height": 400, "kerf": 0},
            parts=[{"part_id": "half", "width": 400, "height": 400, "quantity": 2}],
        )
        solution = _base_solution(
            [
                {"placement_id": "p1", "part_id": "half", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "half", "x": 400, "y": 0},
            ]
        )
        report = validate_payload(problem, solution)
        self.assertTrue(report.is_valid, report.to_dict())
        self.assertEqual(report.metrics.gross_utilization_ratio, Decimal("1"))
        self.assertEqual(report.metrics.usable_utilization_ratio, Decimal("1"))
        self.assertEqual(report.metrics.gross_waste_area_mm2, Decimal("0"))
        self.assertEqual(report.metrics.guillotine_stages_by_sheet, {"sheet_1": 1})

    def test_overlap_detection_and_exact_overlap_area(self) -> None:
        problem = _base_problem(
            parts=[{"part_id": "p", "width": 400, "height": 300, "quantity": 2}]
        )
        solution = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 350, "y": 100},
            ]
        )
        report = validate_payload(problem, solution)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.error_codes, [ViolationCode.OVERLAP.value])
        self.assertEqual(report.violations[0].details["overlap_area_mm2"], Decimal("10000"))

        # Micro-overlap by 0.001 mm must still be caught.
        solution["sheets"][0]["placements"][1] = {
            "placement_id": "p2",
            "part_id": "p",
            "x": "399.999",
            "y": 0,
        }
        report_micro = validate_payload(problem, solution)
        self.assertFalse(report_micro.is_valid)
        self.assertEqual(report_micro.error_codes, [ViolationCode.OVERLAP.value])

    def test_out_of_bounds_all_four_edges(self) -> None:
        problem = _base_problem(sheet_overrides={"width": 1000, "height": 600})
        bad_positions = [
            ("-0.001", 0),
            (0, "-1"),
            ("600.001", 0),
            (0, "300.001"),
        ]
        for x, y in bad_positions:
            with self.subTest(x=x, y=y):
                sol = _base_solution([{"placement_id": "p1", "part_id": "p_a", "x": x, "y": y}])
                report = validate_payload(problem, sol)
                self.assertFalse(report.is_valid)
                self.assertEqual(report.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])

    def test_trim_borders_violation_vs_exact_fit(self) -> None:
        problem = _base_problem(
            sheet_overrides={
                "width": 1000,
                "height": 600,
                "trim": {"left": 10, "right": 20, "top": 15, "bottom": 5},
            },
            parts=[{"part_id": "p", "width": 970, "height": 580, "quantity": 1}],
        )
        # Usable box is [10, 5, 980, 585] -> 970x580 fits exactly at (10, 5).
        sol_ok = _base_solution([{"placement_id": "p1", "part_id": "p", "x": 10, "y": 5}])
        self.assertTrue(validate_payload(problem, sol_ok).is_valid)

        # Encroaching on left, bottom, right, or top trim (still inside raw 1000x600 sheet).
        for x, y in [(9, 5), (10, 4), (11, 5), (10, 6)]:
            with self.subTest(x=x, y=y):
                sol_bad = _base_solution([{"placement_id": "p1", "part_id": "p", "x": x, "y": y}])
                report = validate_payload(problem, sol_bad)
                self.assertFalse(report.is_valid)
                self.assertEqual(report.error_codes, [ViolationCode.BORDER_VIOLATION.value])

    def test_invalid_problem_dimensions_and_trim(self) -> None:
        # Trim consumes entire sheet width.
        prob_zero_usable = _base_problem(
            sheet_overrides={"width": 100, "trim": {"left": 50, "right": 50, "top": 0, "bottom": 0}}
        )
        self.assertIn(
            ViolationCode.INVALID_DIMENSIONS,
            [v.code for v in validate_problem_spec(parse_problem(prob_zero_usable))],
        )

        # Negative kerf.
        prob_neg_kerf = _base_problem(sheet_overrides={"kerf": -1})
        self.assertIn(
            ViolationCode.INVALID_DIMENSIONS,
            [v.code for v in validate_problem_spec(parse_problem(prob_neg_kerf))],
        )


class TestKerfRotationAndGrain(unittest.TestCase):
    """Test kerf spacing, discrete orthogonal rotations, and grain compatibility."""

    def test_kerf_exact_boundary_and_corner_touch(self) -> None:
        problem = _base_problem(
            sheet_overrides={"kerf": 4, "guillotine_required": False},
            parts=[{"part_id": "p", "width": 300, "height": 200, "quantity": 2}],
        )
        # Facing X gap == 4 -> valid.
        sol_ok = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 304, "y": 0},
            ]
        )
        self.assertTrue(validate_payload(problem, sol_ok).is_valid)

        # Diagonal corner with gap_x = 4, gap_y = 0 -> max(4, 0) >= 4 -> valid.
        sol_diag_ok = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 304, "y": 200},
            ]
        )
        self.assertTrue(validate_payload(problem, sol_diag_ok).is_valid)

        # Diagonal corner touch (gap_x = 0, gap_y = 0) -> KERF_VIOLATION.
        sol_corner_bad = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 300, "y": 200},
            ]
        )
        rep_corner = validate_payload(problem, sol_corner_bad)
        self.assertFalse(rep_corner.is_valid)
        self.assertEqual(rep_corner.error_codes, [ViolationCode.KERF_VIOLATION.value])

        # Facing gap 3.999 < 4 -> KERF_VIOLATION.
        sol_near = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": "303.999", "y": 0},
            ]
        )
        rep_near = validate_payload(problem, sol_near)
        self.assertFalse(rep_near.is_valid)
        self.assertEqual(rep_near.error_codes, [ViolationCode.KERF_VIOLATION.value])

    def test_rotation_angles_permissions_and_legacy_rotated_flag(self) -> None:
        problem = _base_problem(
            parts=[
                {
                    "part_id": "rot_ok",
                    "width": 200,
                    "height": 100,
                    "quantity": 1,
                    "allow_rotation": True,
                }
            ]
        )
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                sol = _base_solution(
                    [{"placement_id": "p1", "part_id": "rot_ok", "x": 0, "y": 0, "rotation_deg": angle}]
                )
                self.assertTrue(validate_payload(problem, sol).is_valid)

        # Legacy boolean flag "rotated": true maps to 90 deg.
        sol_flag = _base_solution(
            [{"placement_id": "p1", "part_id": "rot_ok", "x": 0, "y": 0, "rotated": True}]
        )
        parsed_sol = parse_solution(sol_flag)
        self.assertEqual(parsed_sol.sheets[0].placements[0].rotation_deg, 90)
        self.assertTrue(validate_payload(problem, sol_flag).is_valid)

        # Invalid angles (45, -90, 360, 90.5).
        for bad_angle in (45, -90, 360, Decimal("90.5")):
            with self.subTest(bad_angle=bad_angle):
                sol = _base_solution(
                    [
                        {
                            "placement_id": "p1",
                            "part_id": "rot_ok",
                            "x": 0,
                            "y": 0,
                            "rotation_deg": bad_angle,
                        }
                    ]
                )
                rep = validate_payload(problem, sol)
                self.assertFalse(rep.is_valid)
                self.assertEqual(rep.error_codes, [ViolationCode.INVALID_ROTATION_ANGLE.value])

        # allow_rotation=False rejects 90, 180, 270.
        problem_fixed = _base_problem(
            parts=[
                {
                    "part_id": "fixed",
                    "width": 200,
                    "height": 100,
                    "quantity": 1,
                    "allow_rotation": False,
                }
            ]
        )
        for angle in (90, 180, 270):
            with self.subTest(fixed_angle=angle):
                sol = _base_solution(
                    [{"placement_id": "p1", "part_id": "fixed", "x": 0, "y": 0, "rotation_deg": angle}]
                )
                rep = validate_payload(problem_fixed, sol)
                self.assertFalse(rep.is_valid)
                self.assertEqual(rep.error_codes, [ViolationCode.ROTATION_FORBIDDEN.value])

    def test_grain_alignment_matrix_and_invalid_grain(self) -> None:
        cases = [
            # (sheet_grain, part_grain, angle, expected_valid)
            ("none", "x", 90, True),
            ("x", "none", 90, True),
            ("x", "x", 0, True),
            ("x", "x", 180, True),
            ("x", "x", 90, False),
            ("x", "x", 270, False),
            ("x", "y", 0, False),
            ("x", "y", 180, False),
            ("x", "y", 90, True),
            ("x", "y", 270, True),
            ("y", "x", 90, True),
            ("y", "x", 0, False),
        ]
        for s_grain, p_grain, angle, expected in cases:
            with self.subTest(sheet_grain=s_grain, part_grain=p_grain, angle=angle):
                prob = _base_problem(
                    sheet_overrides={"grain": s_grain},
                    parts=[
                        {
                            "part_id": "gpart",
                            "width": 200,
                            "height": 100,
                            "quantity": 1,
                            "allow_rotation": True,
                            "grain": p_grain,
                        }
                    ],
                )
                sol = _base_solution(
                    [{"placement_id": "p1", "part_id": "gpart", "x": 0, "y": 0, "rotation_deg": angle}]
                )
                rep = validate_payload(prob, sol)
                self.assertEqual(rep.is_valid, expected)
                if not expected:
                    self.assertEqual(rep.error_codes, [ViolationCode.GRAIN_MISMATCH.value])

        prob_bad_grain = _base_problem(sheet_overrides={"grain": "diagonal"})
        sol_any = _base_solution([{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}])
        rep_bad = validate_payload(prob_bad_grain, sol_any)
        self.assertFalse(rep_bad.is_valid)
        self.assertEqual(rep_bad.error_codes, [ViolationCode.INVALID_GRAIN.value])


class TestDemandStockAndContractIntegrity(unittest.TestCase):
    """Test demand reconciliation, stock limits, unknown IDs, and duplicates."""

    def test_missing_excess_unknown_and_empty_solution(self) -> None:
        problem = _base_problem(
            parts=[
                {"part_id": "p1", "width": 200, "height": 200, "quantity": 2},
                {"part_id": "p2", "width": 200, "height": 200, "quantity": 1},
            ]
        )
        # Empty sheets list -> MISSING_PART for both parts.
        empty_sol = {"solution_id": "empty", "unit": "mm", "sheets": []}
        rep_empty = validate_payload(problem, empty_sol)
        self.assertFalse(rep_empty.is_valid)
        self.assertEqual(rep_empty.error_codes, [ViolationCode.MISSING_PART.value])
        self.assertEqual(len(rep_empty.violations), 2)

        # Unknown sheet and unknown part.
        sol_unknown = {
            "solution_id": "unk",
            "unit": "mm",
            "sheets": [
                {
                    "sheet_instance_id": "si_1",
                    "sheet_id": "nonexistent_sheet",
                    "placements": [],
                },
                {
                    "sheet_instance_id": "si_2",
                    "sheet_id": "s1",
                    "placements": [
                        {"placement_id": "a", "part_id": "ghost_part", "x": 0, "y": 0},
                        {"placement_id": "b", "part_id": "p1", "x": 0, "y": 0},
                        {"placement_id": "c", "part_id": "p1", "x": 200, "y": 0},
                        {"placement_id": "d", "part_id": "p2", "x": 400, "y": 0},
                        {"placement_id": "e", "part_id": "p2", "x": 600, "y": 0},
                    ],
                },
            ],
        }
        rep_unk = validate_payload(problem, sol_unknown)
        self.assertFalse(rep_unk.is_valid)
        self.assertEqual(
            rep_unk.error_codes,
            [
                ViolationCode.EXCESS_PART.value,
                ViolationCode.UNKNOWN_PART.value,
                ViolationCode.UNKNOWN_SHEET.value,
            ],
        )

    def test_stock_limit_and_unlimited_stock(self) -> None:
        problem_limited = _base_problem(
            sheet_overrides={"quantity": 1},
            parts=[{"part_id": "p", "width": 200, "height": 200, "quantity": 2}],
        )
        sol_two_sheets = {
            "solution_id": "two",
            "unit": "mm",
            "sheets": [
                {
                    "sheet_instance_id": "s_a",
                    "sheet_id": "s1",
                    "placements": [{"placement_id": "p1", "part_id": "p", "x": 0, "y": 0}],
                },
                {
                    "sheet_instance_id": "s_b",
                    "sheet_id": "s1",
                    "placements": [{"placement_id": "p2", "part_id": "p", "x": 0, "y": 0}],
                },
            ],
        }
        rep_lim = validate_payload(problem_limited, sol_two_sheets)
        self.assertFalse(rep_lim.is_valid)
        self.assertEqual(rep_lim.error_codes, [ViolationCode.SHEET_STOCK_EXCEEDED.value])

        problem_unlimited = _base_problem(
            sheet_overrides={"quantity": None},
            parts=[{"part_id": "p", "width": 200, "height": 200, "quantity": 2}],
        )
        rep_unlim = validate_payload(problem_unlimited, sol_two_sheets)
        self.assertTrue(rep_unlim.is_valid, rep_unlim.to_dict())

    def test_duplicate_ids_rejected(self) -> None:
        prob_dup = _base_problem()
        prob_dup["sheets"].append(dict(prob_dup["sheets"][0]))
        with self.assertRaises(ContractValidationError) as ctx:
            parse_problem(prob_dup)
        self.assertEqual(
            [v.code for v in ctx.exception.violations],
            [ViolationCode.INVALID_CONTRACT],
        )

        sol_dup = _base_solution(
            [
                {"placement_id": "dup", "part_id": "p_a", "x": 0, "y": 0},
                {"placement_id": "dup", "part_id": "p_a", "x": 500, "y": 0},
            ]
        )
        with self.assertRaises(ContractValidationError) as ctx_sol:
            parse_solution(sol_dup)
        self.assertEqual(
            [v.code for v in ctx_sol.exception.violations],
            [ViolationCode.INVALID_CONTRACT],
        )


class TestGuillotineAndExplicitCuts(unittest.TestCase):
    """Test implicit guillotine separability, stage limits, and explicit cut simulation."""

    def test_implicit_guillotine_chooses_optimal_starting_orientation(self) -> None:
        # Layout takes 3 stages if starting Vertical, but only 2 stages if starting Horizontal.
        problem = _base_problem(
            sheet_overrides={"width": 200, "height": 200, "max_guillotine_stages": 2},
            parts=[
                {"part_id": "q", "width": 100, "height": 100, "quantity": 3},
                {"part_id": "half", "width": 50, "height": 100, "quantity": 2},
            ],
        )
        solution = _base_solution(
            [
                {"placement_id": "bl", "part_id": "q", "x": 0, "y": 0},
                {"placement_id": "br", "part_id": "q", "x": 100, "y": 0},
                {"placement_id": "tl", "part_id": "q", "x": 0, "y": 100},
                {"placement_id": "tr_a", "part_id": "half", "x": 100, "y": 100},
                {"placement_id": "tr_b", "part_id": "half", "x": 150, "y": 100},
            ]
        )
        report = validate_payload(problem, solution)
        self.assertTrue(report.is_valid, report.to_dict())
        self.assertEqual(report.metrics.guillotine_stages_by_sheet, {"sheet_1": 2})

    def test_explicit_cuts_valid_unambiguous_without_panel_box(self) -> None:
        problem = _base_problem(
            sheet_overrides={"width": 1000, "height": 500, "kerf": 4, "max_guillotine_stages": 1},
            parts=[{"part_id": "p", "width": 400, "height": 300, "quantity": 2}],
        )
        solution = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 404, "y": 0},
            ],
            cuts=[{"cut_id": "v1", "orientation": "vertical", "position": 400}],
        )
        report = validate_payload(problem, solution)
        self.assertTrue(report.is_valid, report.to_dict())
        self.assertEqual(report.metrics.guillotine_stages_by_sheet, {"sheet_1": 1})

    def test_explicit_cuts_ambiguous_cut_rejected(self) -> None:
        problem = _base_problem(
            sheet_overrides={"width": 1000, "height": 500, "kerf": 0},
            parts=[{"part_id": "p", "width": 500, "height": 250, "quantity": 2}],
        )
        # First cut splits into [0,0,500,500] and [500,0,1000,500].
        # Second horizontal cut at y=250 WITHOUT panel_box matches BOTH active panels -> ambiguous.
        solution = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 500, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 500, "y": 250},
            ],
            cuts=[
                {"cut_id": "v1", "orientation": "vertical", "position": 500},
                {"cut_id": "h_ambig", "orientation": "horizontal", "position": 250},
            ],
        )
        report = validate_payload(problem, solution)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.error_codes, [ViolationCode.INVALID_CUT.value])

    def test_explicit_cuts_out_of_panel_unseparated_and_stage_exceeded(self) -> None:
        problem = _base_problem(
            sheet_overrides={"width": 1000, "height": 500, "kerf": 4, "max_guillotine_stages": 1},
            parts=[{"part_id": "p", "width": 400, "height": 200, "quantity": 2}],
        )
        # Empty cuts list leaves 2 parts unseparated in leaf sub-panel -> INVALID_CUT.
        sol_empty_cuts = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 404, "y": 0},
            ],
            cuts=[],
        )
        rep_empty = validate_payload(problem, sol_empty_cuts)
        self.assertFalse(rep_empty.is_valid)
        self.assertEqual(rep_empty.error_codes, [ViolationCode.INVALID_CUT.value])

        # Out-of-panel cut position -> INVALID_CUT.
        sol_oob_cut = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 404, "y": 0},
            ],
            cuts=[
                {
                    "cut_id": "v_oob",
                    "orientation": "vertical",
                    "position": 998,
                    "panel_box": [0, 0, 1000, 500],
                }
            ],
        )
        rep_oob = validate_payload(problem, sol_oob_cut)
        self.assertFalse(rep_oob.is_valid)
        self.assertEqual(rep_oob.error_codes, [ViolationCode.INVALID_CUT.value])

        # Valid 2-stage explicit cut plan exceeding max_guillotine_stages=1 -> GUILLOTINE_STAGE_EXCEEDED.
        sol_2stage = _base_solution(
            [
                {"placement_id": "p1", "part_id": "p", "x": 0, "y": 0},
                {"placement_id": "p2", "part_id": "p", "x": 0, "y": 204},
            ],
            cuts=[
                {
                    "cut_id": "v_trim",
                    "orientation": "vertical",
                    "position": 400,
                    "panel_box": [0, 0, 1000, 500],
                },
                {
                    "cut_id": "h_split",
                    "orientation": "horizontal",
                    "position": 200,
                    "panel_box": [0, 0, 400, 500],
                },
            ],
        )
        rep_stage = validate_payload(problem, sol_2stage)
        self.assertFalse(rep_stage.is_valid)
        self.assertEqual(rep_stage.error_codes, [ViolationCode.GUILLOTINE_STAGE_EXCEEDED.value])

    def test_explicit_cuts_validated_even_when_guillotine_not_required(self) -> None:
        problem = _base_problem(
            sheet_overrides={"width": 1000, "height": 500, "kerf": 0, "guillotine_required": False},
            parts=[{"part_id": "p", "width": 400, "height": 300, "quantity": 1}],
        )
        # Cut slices through the interior of p1 at x=200.
        solution = _base_solution(
            [{"placement_id": "p1", "part_id": "p", "x": 0, "y": 0}],
            cuts=[{"cut_id": "bad_slice", "orientation": "vertical", "position": 200}],
        )
        report = validate_payload(problem, solution)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.error_codes, [ViolationCode.INVALID_CUT.value])

    def test_invalid_cut_orientation_and_malformed_panel_box(self) -> None:
        problem = _base_problem()
        sol_bad_ori = _base_solution(
            [{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}],
            cuts=[{"orientation": "diagonal", "position": 100}],
        )
        rep_ori = validate_payload(problem, sol_bad_ori)
        self.assertFalse(rep_ori.is_valid)
        self.assertEqual(rep_ori.error_codes, [ViolationCode.INVALID_CUT.value])

        sol_bad_box = _base_solution(
            [{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}],
            cuts=[{"orientation": "vertical", "position": 500, "panel_box": [0, 0, 1000]}],
        )
        rep_box = validate_payload(problem, sol_bad_box)
        self.assertFalse(rep_box.is_valid)
        self.assertEqual(rep_box.error_codes, [ViolationCode.INVALID_CUT.value])


class TestNecessaryConditionsAndCLI(unittest.TestCase):
    """Test necessary-only feasibility checks and CLI commands."""

    def test_necessary_conditions_detects_single_part_and_area_impossibilities(self) -> None:
        # Part exceeds raw sheet in all orientations -> OUT_OF_BOUNDS.
        prob_oob = parse_problem(
            _base_problem(
                sheet_overrides={"width": 500, "height": 500},
                parts=[{"part_id": "big", "width": 600, "height": 200, "quantity": 1}],
            )
        )
        self.assertEqual(
            [v.code for v in check_problem_necessary_conditions(prob_oob)],
            [ViolationCode.OUT_OF_BOUNDS],
        )

        # Part fits raw sheet at 0 deg, blocked by trim borders; 90 deg exceeds height -> BORDER_VIOLATION.
        prob_trim = parse_problem(
            _base_problem(
                sheet_overrides={
                    "width": 1000,
                    "height": 600,
                    "trim": {"left": 15, "right": 15, "top": 15, "bottom": 15},
                },
                parts=[
                    {
                        "part_id": "long",
                        "width": 980,
                        "height": 500,
                        "quantity": 1,
                        "allow_rotation": True,
                    }
                ],
            )
        )
        self.assertEqual(
            [v.code for v in check_problem_necessary_conditions(prob_trim)],
            [ViolationCode.BORDER_VIOLATION],
        )

        # Grain blocks the only fitting orientation -> GRAIN_MISMATCH.
        prob_grain = parse_problem(
            _base_problem(
                sheet_overrides={"width": 1000, "height": 500, "grain": "x"},
                parts=[
                    {
                        "part_id": "yg",
                        "width": 800,
                        "height": 400,
                        "quantity": 1,
                        "allow_rotation": True,
                        "grain": "y",
                    }
                ],
            )
        )
        self.assertEqual(
            [v.code for v in check_problem_necessary_conditions(prob_grain)],
            [ViolationCode.GRAIN_MISMATCH],
        )

        # Total part area exceeds finite stock -> SHEET_STOCK_EXCEEDED.
        prob_area = parse_problem(
            _base_problem(
                sheet_overrides={"width": 1000, "height": 500, "quantity": 1},
                parts=[{"part_id": "p", "width": 500, "height": 400, "quantity": 3}],
            )
        )
        self.assertEqual(
            [v.code for v in check_problem_necessary_conditions(prob_area)],
            [ViolationCode.SHEET_STOCK_EXCEEDED],
        )

        # Area fits & single part fits, yet geometrically impossible (two 600x600 on 1000x1000):
        # necessary-only check returns [] (demonstrating area is NOT proof of feasibility).
        prob_geom = parse_problem(
            _base_problem(
                sheet_overrides={"width": 1000, "height": 1000, "quantity": 1},
                parts=[{"part_id": "sq", "width": 600, "height": 600, "quantity": 2}],
            )
        )
        self.assertEqual(check_problem_necessary_conditions(prob_geom), [])

    def test_cli_validate_standalone_files(self) -> None:
        problem = _base_problem()
        sol_ok = _base_solution([{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}])
        sol_bad = _base_solution([{"placement_id": "p1", "part_id": "p_a", "x": 900, "y": 0}])
        with tempfile.TemporaryDirectory() as tmpdir:
            p_path = Path(tmpdir) / "problem.json"
            s_ok_path = Path(tmpdir) / "sol_ok.json"
            s_bad_path = Path(tmpdir) / "sol_bad.json"
            p_path.write_text(json.dumps(problem), encoding="utf-8")
            s_ok_path.write_text(json.dumps(sol_ok), encoding="utf-8")
            s_bad_path.write_text(json.dumps(sol_bad), encoding="utf-8")

            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                rc_ok = cli.main(["validate", "--problem", str(p_path), "--solution", str(s_ok_path)])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(json.loads(buf_ok.getvalue())["is_valid"])

            buf_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_bad):
                rc_bad = cli.main(["validate", "--problem", str(p_path), "--solution", str(s_bad_path)])
            self.assertEqual(rc_bad, 1)
            payload_bad = json.loads(buf_bad.getvalue())
            self.assertFalse(payload_bad["is_valid"])
            self.assertEqual(payload_bad["error_codes"], [ViolationCode.OUT_OF_BOUNDS.value])

    def test_validate_solution_direct_api(self) -> None:
        prob = parse_problem(_base_problem())
        sol = parse_solution(_base_solution([{"placement_id": "p1", "part_id": "p_a", "x": 0, "y": 0}]))
        report = validate_solution(prob, sol)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.metrics.sheets_used, 1)
        self.assertEqual(report.metrics.placements_count, 1)


if __name__ == "__main__":
    unittest.main()
