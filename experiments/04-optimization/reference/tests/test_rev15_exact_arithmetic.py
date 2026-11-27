"""REV15 adversarial regression, domain-bound, boundary, and ambient-context tests.

Covers:
- All five invalid accepted cases from REV15 (REV15-01a, REV15-01b, REV15-02,
  REV15-03, REV15-04) across hostile ambient `decimal.getcontext()` settings.
- Extreme finite overflow inputs (REV15-05) and domain caps (magnitude, scale,
  counts, pathological strings) rejected with structured errors and no crashes.
- Ambient context isolation and preservation (prec, rounding, Inexact/Rounded traps).
- Separated ratio metrics rounding policy vs. zero-rounding exact geometry & areas.
- Threshold boundary tests (exact vs. 1 quantum = 10^-32 mm below/above) for bounds,
  trim borders, overlap, kerf, explicit cuts, implicit guillotine, and area bounds.
- Unit-conversion equivalence across mm, cm, m, and in under varying ambient contexts.
- Invariance of all 24 provisional fixtures under hostile ambient contexts.
- Fail-closed direct API: invalid problems suppress secondary demand/stock/geometry
  diagnostics; non-enum, non-bool, and non-Decimal dataclass fields are rejected.
"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from decimal import (
    Decimal,
    Inexact,
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    ROUND_UP,
    Rounded,
    getcontext,
    localcontext,
)
from pathlib import Path
from typing import Any

REFERENCE_DIR = Path(__file__).resolve().parents[1]
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

from nesting_validator import (
    EXACT_GEOMETRY_PRECISION,
    MAX_GUILLOTINE_STAGES,
    MAX_ITEM_QUANTITY,
    MAX_LENGTH_MM,
    MAX_NUMERIC_STRING_LENGTH,
    MAX_SCALE_MM,
    RATIO_METRICS_PRECISION,
    ContractValidationError,
    CutOrientation,
    Grain,
    GuillotineCut,
    PartSpec,
    Placement,
    ProblemSpec,
    SheetLayout,
    SheetSpec,
    SolutionSpec,
    Unit,
    ViolationCode,
    check_problem_necessary_conditions,
    format_decimal,
    load_json_exact,
    parse_problem,
    to_mm,
    validate_fixture_dict,
    validate_fixture_file,
    validate_payload,
    validate_problem_spec,
    validate_solution,
)

FIXTURES_DIR = REFERENCE_DIR / "fixtures"

_AMBIENT_CONTEXTS: tuple[tuple[str, int, str, bool], ...] = (
    ("prec=2_floor_traps", 2, ROUND_FLOOR, True),
    ("prec=4_half_even", 4, ROUND_HALF_EVEN, False),
    ("prec=4_ceil_traps", 4, ROUND_CEILING, True),
    ("prec=6_up", 6, ROUND_UP, False),
    ("prec=28_default", 28, ROUND_HALF_EVEN, False),
    ("prec=28_down_traps", 28, ROUND_DOWN, True),
    ("prec=60_half_even", 60, ROUND_HALF_EVEN, False),
)


@contextlib.contextmanager
def _ambient_context(prec: int, rounding: str, trap_inexact: bool):
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = rounding
        ctx.traps[Inexact] = trap_inexact
        ctx.traps[Rounded] = trap_inexact
        yield ctx


def _problem(
    *,
    unit: str = "mm",
    sheet: dict[str, Any] | None = None,
    parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_sheet: dict[str, Any] = {
        "sheet_id": "s1",
        "width": 1000,
        "height": 500,
        "grain": "none",
        "kerf": 0,
        "trim": {"left": 0, "right": 0, "top": 0, "bottom": 0},
        "guillotine_required": True,
        "quantity": 1,
    }
    if sheet:
        base_sheet.update(sheet)
    base_parts = parts or [
        {
            "part_id": "p1",
            "width": 1000,
            "height": 500,
            "quantity": 1,
            "allow_rotation": False,
            "grain": "none",
        }
    ]
    return {
        "problem_id": "rev15_prob",
        "unit": unit,
        "sheets": [base_sheet],
        "parts": base_parts,
    }


def _solution(
    placements: list[dict[str, Any]],
    *,
    unit: str = "mm",
    sheet_id: str = "s1",
    cuts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "sheet_instance_id": "sheet_1",
        "sheet_id": sheet_id,
        "placements": placements,
    }
    if cuts is not None:
        layout["cuts"] = cuts
    return {
        "solution_id": "rev15_sol",
        "unit": unit,
        "sheets": [layout],
    }


class TestRev15BlockingFindings(unittest.TestCase):
    """Exact reproductions of all five REV15 invalid-accepted cases and overflow."""

    def test_rev15_01a_micro_shift_out_of_bounds_across_contexts(self) -> None:
        problem = _problem()
        solution = _solution(
            [
                {
                    "placement_id": "pl_1",
                    "part_id": "p1",
                    "x": "0.0000000000000000000000001",
                    "y": 0,
                }
            ]
        )
        baseline_json: str | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertFalse(report.is_valid, report.to_dict())
                self.assertEqual(report.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])
                self.assertEqual(
                    report.violations[0].details["placement_box_mm"][2],
                    Decimal("1000.0000000000000000000000001"),
                )
                serialized = json.dumps(report.to_dict(), sort_keys=True)
                if baseline_json is None:
                    baseline_json = serialized
                else:
                    self.assertEqual(serialized, baseline_json)

    def test_rev15_01b_micro_oversized_part_out_of_bounds_across_contexts(self) -> None:
        problem = _problem(
            parts=[
                {
                    "part_id": "p1",
                    "width": "1000.0000000000000000000000001",
                    "height": 500,
                    "quantity": 1,
                    "allow_rotation": False,
                    "grain": "none",
                }
            ]
        )
        solution = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        baseline_json: str | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertFalse(report.is_valid, report.to_dict())
                self.assertEqual(report.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])
                serialized = json.dumps(report.to_dict(), sort_keys=True)
                if baseline_json is None:
                    baseline_json = serialized
                else:
                    self.assertEqual(serialized, baseline_json)

    def test_rev15_02_micro_overlap_detected_across_contexts(self) -> None:
        problem = _problem(
            parts=[
                {
                    "part_id": "sq",
                    "width": 500,
                    "height": 500,
                    "quantity": 2,
                    "allow_rotation": False,
                    "grain": "none",
                }
            ]
        )
        solution = _solution(
            [
                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                {
                    "placement_id": "b",
                    "part_id": "sq",
                    "x": "499.99999999999999999999999999",
                    "y": 0,
                },
            ]
        )
        baseline_json: str | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertFalse(report.is_valid, report.to_dict())
                self.assertEqual(report.error_codes, [ViolationCode.OVERLAP.value])
                self.assertEqual(
                    report.violations[0].details["overlap_area_mm2"],
                    Decimal("5e-24"),
                )
                serialized = json.dumps(report.to_dict(), sort_keys=True)
                if baseline_json is None:
                    baseline_json = serialized
                else:
                    self.assertEqual(serialized, baseline_json)

    def test_rev15_03_micro_kerf_violation_detected_across_contexts(self) -> None:
        problem = _problem(
            sheet={"width": 1004, "height": 500, "kerf": 4},
            parts=[
                {
                    "part_id": "sq",
                    "width": 500,
                    "height": 500,
                    "quantity": 2,
                    "allow_rotation": False,
                    "grain": "none",
                }
            ],
        )
        solution = _solution(
            [
                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                {
                    "placement_id": "b",
                    "part_id": "sq",
                    "x": "503.99999999999999999999999999",
                    "y": 0,
                },
            ]
        )
        baseline_json: str | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertFalse(report.is_valid, report.to_dict())
                self.assertEqual(report.error_codes, [ViolationCode.KERF_VIOLATION.value])
                self.assertEqual(
                    report.violations[0].details["l_inf_gap_mm"],
                    Decimal("3.99999999999999999999999999"),
                )
                serialized = json.dumps(report.to_dict(), sort_keys=True)
                if baseline_json is None:
                    baseline_json = serialized
                else:
                    self.assertEqual(serialized, baseline_json)

    def test_rev15_04_ambient_low_precision_does_not_mask_out_of_bounds(self) -> None:
        problem = _problem()
        solution = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": "0.1", "y": 0}])
        baseline_json: str | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertFalse(report.is_valid, report.to_dict())
                self.assertEqual(report.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])
                self.assertEqual(
                    report.violations[0].details["placement_box_mm"][2],
                    Decimal("1000.1"),
                )
                serialized = json.dumps(report.to_dict(), sort_keys=True)
                if baseline_json is None:
                    baseline_json = serialized
                else:
                    self.assertEqual(serialized, baseline_json)

    def test_rev15_05_extreme_finite_overflow_rejected_without_crash(self) -> None:
        problem = _problem(sheet={"width": "1e999999", "height": "1e999999"})
        solution = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])

        # 1. Payload path (string literals)
        report = validate_payload(problem, solution)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])
        self.assertTrue(
            all(v.details.get("reason") == "OUT_OF_ARITHMETIC_DOMAIN" for v in report.violations)
        )

        # 2. JSON file path via load_json_exact (raw JSON float literal 1e999999)
        raw_json = (
            '{"problem":{"problem_id":"ovf","unit":"mm","sheets":[{"sheet_id":"s1",'
            '"width":1e999999,"height":1e999999}],"parts":[{"part_id":"p1","width":10,'
            '"height":10,"quantity":1}]},"solution":{"solution_id":"sol","unit":"mm",'
            '"sheets":[{"sheet_instance_id":"sheet_1","sheet_id":"s1","placements":'
            '[{"placement_id":"pl_1","part_id":"p1","x":0,"y":0}]}]}}'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "overflow.json"
            path.write_text(raw_json, encoding="utf-8")
            loaded = load_json_exact(path)
            report_json = validate_fixture_dict(loaded)
        self.assertFalse(report_json.is_valid)
        self.assertEqual(report_json.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        # 3. Direct dataclass construction bypassing parse_problem/parse_solution
        prob_direct = ProblemSpec(
            unit=Unit.MM,
            sheets=(
                SheetSpec(
                    sheet_id="s1",
                    width_mm=Decimal("1e999999"),
                    height_mm=Decimal("1e999999"),
                ),
            ),
            parts=(PartSpec(part_id="p1", width_mm=Decimal("10"), height_mm=Decimal("10")),),
        )
        sol_direct = SolutionSpec(
            unit=Unit.MM,
            sheets=(
                SheetLayout(
                    sheet_instance_id="sheet_1",
                    sheet_id="s1",
                    placements=(
                        Placement(
                            placement_id="pl_1",
                            part_id="p1",
                            x_mm=Decimal("0"),
                            y_mm=Decimal("0"),
                        ),
                    ),
                ),
            ),
        )
        self.assertEqual(
            sorted({v.code for v in validate_problem_spec(prob_direct)}),
            [ViolationCode.INVALID_DIMENSIONS],
        )
        self.assertEqual(
            sorted({v.code for v in check_problem_necessary_conditions(prob_direct)}),
            [ViolationCode.INVALID_DIMENSIONS],
        )
        report_direct = validate_solution(prob_direct, sol_direct)
        self.assertFalse(report_direct.is_valid)
        self.assertEqual(report_direct.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        # 4. Direct to_mm raises structured ContractValidationError (ValueError)
        with self.assertRaises(ContractValidationError) as err_ctx:
            to_mm(Decimal("1e999999"), Unit.MM)
        self.assertEqual(
            [v.code for v in err_ctx.exception.violations],
            [ViolationCode.INVALID_DIMENSIONS],
        )


class TestArithmeticDomainBoundsAndContextIsolation(unittest.TestCase):
    """Verify bounded domain enforcement, context preservation, and ratio metrics policy."""

    def test_domain_magnitude_scale_and_count_boundaries(self) -> None:
        # Exact maximum magnitude (10^9 mm) is accepted and exact.
        max_len_str = format_decimal(MAX_LENGTH_MM)
        prob_max = _problem(
            sheet={"width": max_len_str, "height": max_len_str},
            parts=[{"part_id": "p1", "width": max_len_str, "height": max_len_str, "quantity": 1}],
        )
        sol_max = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        with _ambient_context(4, ROUND_FLOOR, True):
            rep_max = validate_payload(prob_max, sol_max)
        self.assertTrue(rep_max.is_valid, rep_max.to_dict())
        self.assertEqual(rep_max.metrics.total_sheet_area_mm2, Decimal("1000000000000000000"))

        # 1 quantum above MAX_LENGTH_MM (10^9 + 10^-32 mm) is rejected cleanly.
        over_max = max_len_str + "." + ("0" * (MAX_SCALE_MM - 1)) + "1"
        rep_over = validate_payload(_problem(sheet={"width": over_max}), sol_max)
        self.assertFalse(rep_over.is_valid)
        self.assertEqual(rep_over.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        # Unit conversion exceeding MAX_LENGTH_MM: 10^6 m == 10^9 mm (ok), 10^6 + 1 m (rejected).
        prob_m_ok = _problem(
            unit="m",
            sheet={"width": 1000000, "height": 1},
            parts=[{"part_id": "p1", "width": 1000000, "height": 1, "quantity": 1}],
        )
        sol_m_ok = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}], unit="m")
        self.assertTrue(validate_payload(prob_m_ok, sol_m_ok).is_valid)

        prob_m_over = _problem(
            unit="m",
            sheet={"width": 1000001, "height": 1},
            parts=[{"part_id": "p1", "width": 1, "height": 1, "quantity": 1}],
        )
        rep_m_over = validate_payload(prob_m_over, sol_m_ok)
        self.assertFalse(rep_m_over.is_valid)
        self.assertEqual(rep_m_over.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        # Scale > MAX_SCALE_MM (10^-33 mm) rejected cleanly across sheet, placement, and cut.
        too_fine = "0." + ("0" * MAX_SCALE_MM) + "1"  # 33 fractional digits
        rep_fine_dim = validate_payload(_problem(sheet={"kerf": too_fine}), sol_max)
        self.assertFalse(rep_fine_dim.is_valid)
        self.assertEqual(rep_fine_dim.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        rep_fine_pos = validate_payload(
            _problem(),
            _solution([{"placement_id": "pl_1", "part_id": "p1", "x": too_fine, "y": 0}]),
        )
        self.assertFalse(rep_fine_pos.is_valid)
        self.assertEqual(rep_fine_pos.error_codes, [ViolationCode.INVALID_CONTRACT.value])

        rep_fine_cut = validate_payload(
            _problem(),
            _solution(
                [{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}],
                cuts=[{"orientation": "vertical", "position": too_fine}],
            ),
        )
        self.assertFalse(rep_fine_cut.is_valid)
        self.assertEqual(rep_fine_cut.error_codes, [ViolationCode.INVALID_CUT.value])

        # Extreme underflow, negative huge coordinates, huge Python int, pathological literal.
        for bad_val in (
            "1e-999999",
            "-1e999999",
            10**50,
            "0." + ("0" * (MAX_NUMERIC_STRING_LENGTH + 10)) + "1",
        ):
            with self.subTest(bad_val=str(bad_val)[:24]):
                rep_bad = validate_payload(_problem(sheet={"width": bad_val}), sol_max)
                self.assertFalse(rep_bad.is_valid)
                self.assertEqual(rep_bad.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        # Quantity and stage count domain caps.
        prob_qty_over = _problem(
            parts=[{"part_id": "p1", "width": 10, "height": 10, "quantity": MAX_ITEM_QUANTITY + 1}]
        )
        rep_qty_over = validate_payload(prob_qty_over, sol_max)
        self.assertFalse(rep_qty_over.is_valid)
        self.assertEqual(rep_qty_over.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        prob_qty_huge_dec = _problem(
            parts=[{"part_id": "p1", "width": 10, "height": 10, "quantity": Decimal("1e999999")}]
        )
        rep_qty_dec = validate_payload(prob_qty_huge_dec, sol_max)
        self.assertFalse(rep_qty_dec.is_valid)
        self.assertEqual(rep_qty_dec.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

        prob_stage_over = _problem(sheet={"max_guillotine_stages": MAX_GUILLOTINE_STAGES + 1})
        rep_stage_over = validate_payload(prob_stage_over, sol_max)
        self.assertFalse(rep_stage_over.is_valid)
        self.assertEqual(rep_stage_over.error_codes, [ViolationCode.INVALID_DIMENSIONS.value])

    def test_ambient_context_is_unmutated_and_format_decimal_is_isolated(self) -> None:
        problem = _problem()
        solution = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        with _ambient_context(4, ROUND_FLOOR, True):
            before = (
                getcontext().prec,
                getcontext().rounding,
                getcontext().traps[Inexact],
                getcontext().traps[Rounded],
            )
            report = validate_payload(problem, solution)
            self.assertTrue(report.is_valid)
            self.assertEqual(format_decimal(Decimal("12345.6789")), "12345.6789")
            self.assertEqual(
                format_decimal(Decimal("1000.0000000000000000000000001")),
                "1000.0000000000000000000000001",
            )
            self.assertEqual(
                to_mm(Decimal("1000.0000000000000000000000001"), Unit.MM),
                Decimal("1000.0000000000000000000000001"),
            )
            after = (
                getcontext().prec,
                getcontext().rounding,
                getcontext().traps[Inexact],
                getcontext().traps[Rounded],
            )
            self.assertEqual(before, after)

    def test_separate_ratio_metrics_rounding_policy_across_contexts(self) -> None:
        # Exact utilization is 1/3 (non-terminating decimal), waste is 2/3.
        problem = _problem(
            sheet={"width": 1000, "height": 300},
            parts=[{"part_id": "p1", "width": 1000, "height": 100, "quantity": 1}],
        )
        solution = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        expected_util = Decimal("0." + ("3" * RATIO_METRICS_PRECISION))
        expected_waste = Decimal("0." + ("6" * (RATIO_METRICS_PRECISION - 1)) + "7")

        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    report = validate_payload(problem, solution)
                self.assertTrue(report.is_valid, report.to_dict())
                self.assertEqual(report.metrics.total_sheet_area_mm2, Decimal("300000"))
                self.assertEqual(report.metrics.total_placed_part_area_mm2, Decimal("100000"))
                self.assertEqual(report.metrics.gross_waste_area_mm2, Decimal("200000"))
                self.assertEqual(report.metrics.gross_utilization_ratio, expected_util)
                self.assertEqual(report.metrics.usable_utilization_ratio, expected_util)
                self.assertEqual(report.metrics.gross_waste_ratio, expected_waste)
                self.assertEqual(report.metrics.usable_waste_ratio, expected_waste)

    def test_high_precision_area_near_domain_limits_and_necessary_conditions(self) -> None:
        # 41-digit dimensions -> exact 82-digit area (<< EXACT_GEOMETRY_PRECISION=120).
        self.assertGreaterEqual(EXACT_GEOMETRY_PRECISION, 120)
        edge = "999999999." + ("9" * MAX_SCALE_MM)
        prob_huge = _problem(
            sheet={"width": edge, "height": edge},
            parts=[{"part_id": "p1", "width": edge, "height": edge, "quantity": 1}],
        )
        sol_huge = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        with _ambient_context(4, ROUND_FLOOR, True):
            rep = validate_payload(prob_huge, sol_huge)
            nec = check_problem_necessary_conditions(parse_problem(prob_huge))
        self.assertTrue(rep.is_valid, rep.to_dict())
        self.assertEqual(rep.metrics.gross_waste_area_mm2, Decimal("0"))
        self.assertEqual(rep.metrics.gross_utilization_ratio, Decimal("1"))
        self.assertEqual(nec, [])

        # Necessary-condition area bound at 1 quantum over 100% area (500 + 10^-32) * 500 * 2 > 500000.
        part_over = "500." + ("0" * (MAX_SCALE_MM - 1)) + "1"
        prob_area_over = _problem(
            sheet={"width": 1000, "height": 500, "quantity": 1},
            parts=[{"part_id": "p1", "width": part_over, "height": 500, "quantity": 2}],
        )
        with _ambient_context(4, ROUND_FLOOR, True):
            nec_over = check_problem_necessary_conditions(parse_problem(prob_area_over))
        self.assertEqual([v.code for v in nec_over], [ViolationCode.SHEET_STOCK_EXCEEDED])


class TestQuantumThresholdsAndUnitEquivalence(unittest.TestCase):
    """Test exact vs. 1-quantum (10^-32 mm) boundaries and mm/cm/m/in equivalences."""

    def test_bounds_quantum_boundary_across_contexts(self) -> None:
        q = "0." + ("0" * (MAX_SCALE_MM - 1)) + "1"  # 10^-32 mm
        neg_q = "-" + q
        w_minus_q = "999." + ("9" * MAX_SCALE_MM)  # 1000 - 10^-32 mm

        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    # Exact fit at x=0 -> valid
                    rep_ok = validate_payload(
                        _problem(),
                        _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}]),
                    )
                    # +10^-32 over right edge -> OUT_OF_BOUNDS
                    rep_right = validate_payload(
                        _problem(),
                        _solution([{"placement_id": "pl_1", "part_id": "p1", "x": q, "y": 0}]),
                    )
                    # -10^-32 below left edge -> OUT_OF_BOUNDS
                    rep_left = validate_payload(
                        _problem(),
                        _solution([{"placement_id": "pl_1", "part_id": "p1", "x": neg_q, "y": 0}]),
                    )
                    # x = 10^-32 with width = 1000 - 10^-32 -> x1 == 1000 exact -> valid
                    rep_exact_sum = validate_payload(
                        _problem(
                            parts=[
                                {
                                    "part_id": "p1",
                                    "width": w_minus_q,
                                    "height": 500,
                                    "quantity": 1,
                                    "allow_rotation": False,
                                }
                            ]
                        ),
                        _solution([{"placement_id": "pl_1", "part_id": "p1", "x": q, "y": 0}]),
                    )
                self.assertTrue(rep_ok.is_valid)
                self.assertFalse(rep_right.is_valid)
                self.assertEqual(rep_right.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])
                self.assertFalse(rep_left.is_valid)
                self.assertEqual(rep_left.error_codes, [ViolationCode.OUT_OF_BOUNDS.value])
                self.assertTrue(rep_exact_sum.is_valid)

    def test_trim_borders_quantum_boundary_across_contexts(self) -> None:
        below_10 = "9." + ("9" * MAX_SCALE_MM)  # 10 - 10^-32
        above_10 = "10." + ("0" * (MAX_SCALE_MM - 1)) + "1"  # 10 + 10^-32
        problem = _problem(
            sheet={
                "width": 1000,
                "height": 500,
                "trim": {"left": 10, "right": 10, "top": 10, "bottom": 10},
            },
            parts=[
                {
                    "part_id": "p1",
                    "width": 980,
                    "height": 480,
                    "quantity": 1,
                    "allow_rotation": False,
                }
            ],
        )

        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    rep_ok = validate_payload(
                        problem,
                        _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 10, "y": 10}]),
                    )
                    bad_coords = [
                        (below_10, 10),
                        (above_10, 10),
                        (10, below_10),
                        (10, above_10),
                    ]
                    bad_reports = [
                        validate_payload(
                            problem,
                            _solution([{"placement_id": "pl_1", "part_id": "p1", "x": bx, "y": by}]),
                        )
                        for bx, by in bad_coords
                    ]
                self.assertTrue(rep_ok.is_valid)
                for rep_bad in bad_reports:
                    self.assertFalse(rep_bad.is_valid)
                    self.assertEqual(rep_bad.error_codes, [ViolationCode.BORDER_VIOLATION.value])

    def test_overlap_and_kerf_quantum_boundaries_across_contexts(self) -> None:
        below_500 = "499." + ("9" * MAX_SCALE_MM)  # 500 - 10^-32
        below_504 = "503." + ("9" * MAX_SCALE_MM)  # 504 - 10^-32
        above_504 = "504." + ("0" * (MAX_SCALE_MM - 1)) + "1"  # 504 + 10^-32
        above_1004 = "1004." + ("0" * (MAX_SCALE_MM - 1)) + "1"  # 1004 + 10^-32

        prob_ov = _problem(
            parts=[{"part_id": "sq", "width": 500, "height": 500, "quantity": 2}]
        )
        prob_kerf = _problem(
            sheet={"width": 1004, "height": 500, "kerf": 4},
            parts=[{"part_id": "sq", "width": 500, "height": 500, "quantity": 2}],
        )
        prob_kerf_wide = _problem(
            sheet={"width": above_1004, "height": 500, "kerf": 4},
            parts=[{"part_id": "sq", "width": 500, "height": 500, "quantity": 2}],
        )

        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    rep_touch_ok = validate_payload(
                        prob_ov,
                        _solution(
                            [
                                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                                {"placement_id": "b", "part_id": "sq", "x": 500, "y": 0},
                            ]
                        ),
                    )
                    rep_ov_bad = validate_payload(
                        prob_ov,
                        _solution(
                            [
                                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                                {"placement_id": "b", "part_id": "sq", "x": below_500, "y": 0},
                            ]
                        ),
                    )
                    rep_kerf_exact = validate_payload(
                        prob_kerf,
                        _solution(
                            [
                                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                                {"placement_id": "b", "part_id": "sq", "x": 504, "y": 0},
                            ]
                        ),
                    )
                    rep_kerf_below = validate_payload(
                        prob_kerf,
                        _solution(
                            [
                                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                                {"placement_id": "b", "part_id": "sq", "x": below_504, "y": 0},
                            ]
                        ),
                    )
                    rep_kerf_above = validate_payload(
                        prob_kerf_wide,
                        _solution(
                            [
                                {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
                                {"placement_id": "b", "part_id": "sq", "x": above_504, "y": 0},
                            ]
                        ),
                    )
                self.assertTrue(rep_touch_ok.is_valid)
                self.assertFalse(rep_ov_bad.is_valid)
                self.assertEqual(rep_ov_bad.error_codes, [ViolationCode.OVERLAP.value])
                self.assertEqual(
                    rep_ov_bad.violations[0].details["overlap_area_mm2"],
                    Decimal("5e-30"),
                )
                self.assertTrue(rep_kerf_exact.is_valid)
                self.assertFalse(rep_kerf_below.is_valid)
                self.assertEqual(rep_kerf_below.error_codes, [ViolationCode.KERF_VIOLATION.value])
                self.assertTrue(rep_kerf_above.is_valid)

    def test_explicit_cut_and_implicit_guillotine_quantum_boundaries(self) -> None:
        below_500 = "499." + ("9" * MAX_SCALE_MM)  # 500 - 10^-32
        above_500 = "500." + ("0" * (MAX_SCALE_MM - 1)) + "1"  # 500 + 10^-32

        prob_cut = _problem(
            sheet={"width": 1004, "height": 500, "kerf": 4, "max_guillotine_stages": 1},
            parts=[{"part_id": "sq", "width": 500, "height": 500, "quantity": 2}],
        )
        placements_cut = [
            {"placement_id": "a", "part_id": "sq", "x": 0, "y": 0},
            {"placement_id": "b", "part_id": "sq", "x": 504, "y": 0},
        ]

        # Micro-pinwheel: 4 rectangles of (500 + q) x (500 - q) with q = 10^-32 mm.
        # Disjoint and in-bounds, but projections overlap by 2q on both X and Y => non-guillotine.
        prob_pinwheel = _problem(
            sheet={"width": 1000, "height": 1000, "kerf": 0, "guillotine_required": True},
            parts=[
                {
                    "part_id": "arm",
                    "width": above_500,
                    "height": below_500,
                    "quantity": 4,
                    "allow_rotation": True,
                }
            ],
        )
        sol_pinwheel = _solution(
            [
                {"placement_id": "bot", "part_id": "arm", "x": 0, "y": 0, "rotation_deg": 0},
                {"placement_id": "rgt", "part_id": "arm", "x": above_500, "y": 0, "rotation_deg": 90},
                {
                    "placement_id": "top",
                    "part_id": "arm",
                    "x": below_500,
                    "y": above_500,
                    "rotation_deg": 0,
                },
                {"placement_id": "lft", "part_id": "arm", "x": 0, "y": below_500, "rotation_deg": 90},
            ]
        )

        # Contrast with exact 2x2 grid (q = 0): valid 2-stage guillotine.
        prob_grid = _problem(
            sheet={"width": 1000, "height": 1000, "kerf": 0, "guillotine_required": True},
            parts=[{"part_id": "sq", "width": 500, "height": 500, "quantity": 4}],
        )
        sol_grid = _solution(
            [
                {"placement_id": "bot", "part_id": "sq", "x": 0, "y": 0},
                {"placement_id": "rgt", "part_id": "sq", "x": 500, "y": 0},
                {"placement_id": "top", "part_id": "sq", "x": 500, "y": 500},
                {"placement_id": "lft", "part_id": "sq", "x": 0, "y": 500},
            ]
        )

        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            with self.subTest(context=label):
                with _ambient_context(prec, rounding, trap):
                    rep_cut_ok = validate_payload(
                        prob_cut,
                        _solution(
                            placements_cut,
                            cuts=[
                                {
                                    "cut_id": "v_exact",
                                    "orientation": "vertical",
                                    "position": 500,
                                    "panel_box": [0, 0, 1004, 500],
                                }
                            ],
                        ),
                    )
                    rep_cut_left = validate_payload(
                        prob_cut,
                        _solution(
                            placements_cut,
                            cuts=[
                                {
                                    "cut_id": "v_left",
                                    "orientation": "vertical",
                                    "position": below_500,
                                    "panel_box": [0, 0, 1004, 500],
                                }
                            ],
                        ),
                    )
                    rep_cut_right = validate_payload(
                        prob_cut,
                        _solution(
                            placements_cut,
                            cuts=[
                                {
                                    "cut_id": "v_right",
                                    "orientation": "vertical",
                                    "position": above_500,
                                    "panel_box": [0, 0, 1004, 500],
                                }
                            ],
                        ),
                    )
                    rep_pinwheel = validate_payload(prob_pinwheel, sol_pinwheel)
                    rep_grid = validate_payload(prob_grid, sol_grid)

                self.assertTrue(rep_cut_ok.is_valid)
                self.assertFalse(rep_cut_left.is_valid)
                self.assertEqual(rep_cut_left.error_codes, [ViolationCode.INVALID_CUT.value])
                self.assertFalse(rep_cut_right.is_valid)
                self.assertEqual(rep_cut_right.error_codes, [ViolationCode.INVALID_CUT.value])
                self.assertFalse(rep_pinwheel.is_valid)
                self.assertEqual(
                    rep_pinwheel.error_codes, [ViolationCode.GUILLOTINE_VIOLATION.value]
                )
                self.assertTrue(rep_grid.is_valid)
                self.assertEqual(rep_grid.metrics.guillotine_stages_by_sheet, {"sheet_1": 2})

    def test_unit_conversion_equivalence_mm_cm_m_in_and_quantum_shifts(self) -> None:
        # Identical physical instance: 40x20 in (1016x508 mm), trim 0.5 in (12.7 mm),
        # kerf 0.1 in (2.54 mm), two 10x10 in (254x254 mm) parts, explicit cut at 10.5 in (266.7 mm).
        cases: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
            "mm": (
                _problem(
                    unit="mm",
                    sheet={
                        "width": "1016",
                        "height": "508",
                        "kerf": "2.54",
                        "trim": {"left": "12.7", "right": "12.7", "top": "12.7", "bottom": "12.7"},
                    },
                    parts=[{"part_id": "p", "width": "254", "height": "254", "quantity": 2}],
                ),
                _solution(
                    [
                        {"placement_id": "a", "part_id": "p", "x": "12.7", "y": "12.7"},
                        {"placement_id": "b", "part_id": "p", "x": "269.24", "y": "12.7"},
                    ],
                    unit="mm",
                    cuts=[
                        {
                            "cut_id": "c1",
                            "orientation": "vertical",
                            "position": "266.7",
                            "panel_box": ["12.7", "12.7", "1003.3", "495.3"],
                        }
                    ],
                ),
            ),
            "cm": (
                _problem(
                    unit="cm",
                    sheet={
                        "width": "101.6",
                        "height": "50.8",
                        "kerf": "0.254",
                        "trim": {"left": "1.27", "right": "1.27", "top": "1.27", "bottom": "1.27"},
                    },
                    parts=[{"part_id": "p", "width": "25.4", "height": "25.4", "quantity": 2}],
                ),
                _solution(
                    [
                        {"placement_id": "a", "part_id": "p", "x": "1.27", "y": "1.27"},
                        {"placement_id": "b", "part_id": "p", "x": "26.924", "y": "1.27"},
                    ],
                    unit="cm",
                    cuts=[
                        {
                            "cut_id": "c1",
                            "orientation": "vertical",
                            "position": "26.67",
                            "panel_box": ["1.27", "1.27", "100.33", "49.53"],
                        }
                    ],
                ),
            ),
            "m": (
                _problem(
                    unit="m",
                    sheet={
                        "width": "1.016",
                        "height": "0.508",
                        "kerf": "0.00254",
                        "trim": {
                            "left": "0.0127",
                            "right": "0.0127",
                            "top": "0.0127",
                            "bottom": "0.0127",
                        },
                    },
                    parts=[{"part_id": "p", "width": "0.254", "height": "0.254", "quantity": 2}],
                ),
                _solution(
                    [
                        {"placement_id": "a", "part_id": "p", "x": "0.0127", "y": "0.0127"},
                        {"placement_id": "b", "part_id": "p", "x": "0.26924", "y": "0.0127"},
                    ],
                    unit="m",
                    cuts=[
                        {
                            "cut_id": "c1",
                            "orientation": "vertical",
                            "position": "0.2667",
                            "panel_box": ["0.0127", "0.0127", "1.0033", "0.4953"],
                        }
                    ],
                ),
            ),
            "in": (
                _problem(
                    unit="in",
                    sheet={
                        "width": "40",
                        "height": "20",
                        "kerf": "0.1",
                        "trim": {"left": "0.5", "right": "0.5", "top": "0.5", "bottom": "0.5"},
                    },
                    parts=[{"part_id": "p", "width": "10", "height": "10", "quantity": 2}],
                ),
                _solution(
                    [
                        {"placement_id": "a", "part_id": "p", "x": "0.5", "y": "0.5"},
                        {"placement_id": "b", "part_id": "p", "x": "10.6", "y": "0.5"},
                    ],
                    unit="in",
                    cuts=[
                        {
                            "cut_id": "c1",
                            "orientation": "vertical",
                            "position": "10.5",
                            "panel_box": ["0.5", "0.5", "39.5", "19.5"],
                        }
                    ],
                ),
            ),
        }

        baseline_metrics: dict[str, Any] | None = None
        for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
            for unit_name, (prob_u, sol_u) in cases.items():
                with self.subTest(context=label, unit=unit_name):
                    with _ambient_context(prec, rounding, trap):
                        report = validate_payload(prob_u, sol_u)
                    self.assertTrue(report.is_valid, report.to_dict())
                    metrics_dict = report.metrics.to_dict()
                    if baseline_metrics is None:
                        baseline_metrics = metrics_dict
                    else:
                        self.assertEqual(metrics_dict, baseline_metrics)

        # Quantum shift in cm: -10^-33 cm == -10^-32 mm (32 frac digits in mm -> KERF_VIOLATION)
        prob_cm, _ = cases["cm"]
        sol_cm_bad = _solution(
            [
                {"placement_id": "a", "part_id": "p", "x": "1.27", "y": "1.27"},
                {"placement_id": "b", "part_id": "p", "x": "26.923" + ("9" * 30), "y": "1.27"},
            ],
            unit="cm",
        )
        with _ambient_context(4, ROUND_FLOOR, True):
            rep_cm_bad = validate_payload(prob_cm, sol_cm_bad)
        self.assertFalse(rep_cm_bad.is_valid)
        self.assertEqual(rep_cm_bad.error_codes, [ViolationCode.KERF_VIOLATION.value])

        # Quantum shift in in: -10^-31 in == -2.54e-30 mm (32 frac digits in mm -> KERF_VIOLATION)
        prob_in, _ = cases["in"]
        sol_in_bad = _solution(
            [
                {"placement_id": "a", "part_id": "p", "x": "0.5", "y": "0.5"},
                {"placement_id": "b", "part_id": "p", "x": "10.5" + ("9" * 30), "y": "0.5"},
            ],
            unit="in",
        )
        with _ambient_context(4, ROUND_FLOOR, True):
            rep_in_bad = validate_payload(prob_in, sol_in_bad)
        self.assertFalse(rep_in_bad.is_valid)
        self.assertEqual(rep_in_bad.error_codes, [ViolationCode.KERF_VIOLATION.value])

        # 10^-32 in == 2.54e-31 mm (33 frac digits in mm > MAX_SCALE_MM=32 -> out of domain)
        sol_in_too_fine = _solution(
            [
                {"placement_id": "a", "part_id": "p", "x": "0.5", "y": "0.5"},
                {"placement_id": "b", "part_id": "p", "x": "10.5" + ("9" * 31), "y": "0.5"},
            ],
            unit="in",
        )
        rep_in_too_fine = validate_payload(prob_in, sol_in_too_fine)
        self.assertFalse(rep_in_too_fine.is_valid)
        self.assertEqual(rep_in_too_fine.error_codes, [ViolationCode.INVALID_CONTRACT.value])

    def test_all_24_fixtures_invariant_under_hostile_ambient_context(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertEqual(len(files), 24)
        for path in files:
            with self.subTest(fixture=path.name):
                data = load_json_exact(path)
                with _ambient_context(4, ROUND_FLOOR, True):
                    report = validate_fixture_file(path)
                self.assertEqual(report.is_valid, data["expected_valid"], report.to_dict())
                self.assertEqual(
                    sorted(report.error_codes),
                    sorted(data["expected_error_codes"]),
                    report.to_dict(),
                )


def _direct_sheet(**overrides: Any) -> SheetSpec:
    fields: dict[str, Any] = {
        "sheet_id": "s1",
        "width_mm": Decimal("1000"),
        "height_mm": Decimal("500"),
        "quantity": 1,
    }
    fields.update(overrides)
    return SheetSpec(**fields)


def _direct_part(**overrides: Any) -> PartSpec:
    fields: dict[str, Any] = {
        "part_id": "p1",
        "width_mm": Decimal("1000"),
        "height_mm": Decimal("500"),
    }
    fields.update(overrides)
    return PartSpec(**fields)


def _direct_solution(
    placements: tuple[Placement, ...],
    cuts: tuple[GuillotineCut, ...] | None = None,
) -> SolutionSpec:
    return SolutionSpec(
        unit=Unit.MM,
        sheets=(
            SheetLayout(
                sheet_instance_id="sheet_1",
                sheet_id="s1",
                placements=placements,
                cuts=cuts,
            ),
        ),
    )


def _origin_placement(rotation_deg: Any = 0) -> Placement:
    return Placement(
        placement_id="pl_1",
        part_id="p1",
        x_mm=Decimal("0"),
        y_mm=Decimal("0"),
        rotation_deg=rotation_deg,
    )


class TestDirectApiFailsClosed(unittest.TestCase):
    """Invalid problems fail closed; directly constructed dataclasses are type-checked."""

    def _assert_only(self, report: Any, code: ViolationCode) -> None:
        self.assertFalse(report.is_valid, report.to_dict())
        self.assertEqual(report.error_codes, [code.value], report.to_dict())

    def test_invalid_problem_suppresses_secondary_demand_and_stock_diagnostics(self) -> None:
        # Out-of-domain sheet: the placement on it must not yield a spurious MISSING_PART.
        prob_sheet = ProblemSpec(
            unit=Unit.MM,
            sheets=(_direct_sheet(width_mm=Decimal("1e999999"), height_mm=Decimal("1e999999")),),
            parts=(_direct_part(),),
        )
        rep_sheet = validate_solution(prob_sheet, _direct_solution((_origin_placement(),)))
        self._assert_only(rep_sheet, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(rep_sheet.metrics.sheets_used, 0)

        # Out-of-domain part: no Overflow from area, no MISSING_PART/EXCESS_PART.
        prob_part = ProblemSpec(
            unit=Unit.MM,
            sheets=(_direct_sheet(),),
            parts=(_direct_part(width_mm=Decimal("1e999999")),),
        )
        rep_part = validate_solution(prob_part, _direct_solution((_origin_placement(),)))
        self._assert_only(rep_part, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(
            [v.code for v in check_problem_necessary_conditions(prob_part)],
            [ViolationCode.INVALID_DIMENSIONS],
        )

        # Physically invalid (negative kerf) problem with an empty solution and
        # over-used stock: only the problem violation is reported.
        prob_neg = ProblemSpec(
            unit=Unit.MM,
            sheets=(_direct_sheet(kerf_mm=Decimal("-1")),),
            parts=(_direct_part(),),
        )
        sol_two_sheets = SolutionSpec(
            unit=Unit.MM,
            sheets=(
                SheetLayout(sheet_instance_id="a", sheet_id="s1", placements=()),
                SheetLayout(sheet_instance_id="b", sheet_id="s1", placements=()),
            ),
        )
        rep_neg = validate_solution(prob_neg, sol_two_sheets)
        self._assert_only(rep_neg, ViolationCode.INVALID_DIMENSIONS)

    def test_direct_dataclass_enum_bool_and_trim_types_rejected(self) -> None:
        sol = _direct_solution((_origin_placement(),))
        cases = (
            ("sheet_grain_str", {"grain": "x"}, {}, ViolationCode.INVALID_GRAIN),
            ("sheet_guillotine_str", {"guillotine_required": "false"}, {}, ViolationCode.INVALID_CONTRACT),
            ("sheet_trim_none", {"trim_mm": None}, {}, ViolationCode.INVALID_DIMENSIONS),
            ("sheet_width_float", {"width_mm": 1000.0}, {}, ViolationCode.INVALID_DIMENSIONS),
            ("part_grain_str", {}, {"grain": "y"}, ViolationCode.INVALID_GRAIN),
            ("part_rotation_str", {}, {"allow_rotation": "false"}, ViolationCode.INVALID_CONTRACT),
            ("part_quantity_bool", {}, {"quantity": True}, ViolationCode.INVALID_DIMENSIONS),
        )
        for label, sheet_over, part_over, code in cases:
            with self.subTest(case=label):
                prob = ProblemSpec(
                    unit=Unit.MM,
                    sheets=(_direct_sheet(**sheet_over),),
                    parts=(_direct_part(**part_over),),
                )
                self._assert_only(validate_solution(prob, sol), code)
                self.assertEqual(
                    sorted({v.code for v in check_problem_necessary_conditions(prob)}),
                    [code],
                )

        # Sanity: the same direct instance with proper types is valid.
        prob_ok = ProblemSpec(unit=Unit.MM, sheets=(_direct_sheet(),), parts=(_direct_part(),))
        rep_ok = validate_solution(prob_ok, sol)
        self.assertTrue(rep_ok.is_valid, rep_ok.to_dict())
        self.assertEqual(rep_ok.metrics.total_placed_part_area_mm2, Decimal("500000"))
        self.assertEqual(prob_ok.sheets[0].grain, Grain.NONE)

    def test_direct_placement_rotation_and_cut_orientation_types_rejected(self) -> None:
        prob = ProblemSpec(unit=Unit.MM, sheets=(_direct_sheet(),), parts=(_direct_part(),))
        for label, rotation in (("bool_true", True), ("bool_false", False), ("float_90", 90.0)):
            with self.subTest(rotation=label):
                rep = validate_solution(prob, _direct_solution((_origin_placement(rotation),)))
                self._assert_only(rep, ViolationCode.INVALID_ROTATION_ANGLE)

        # Plain string orientation is not silently interpreted (previously "diag" -> horizontal).
        for orientation in ("vertical", "diag"):
            with self.subTest(orientation=orientation):
                rep_cut = validate_solution(
                    prob,
                    _direct_solution(
                        (_origin_placement(),),
                        cuts=(GuillotineCut(orientation=orientation, position_mm=Decimal("0")),),
                    ),
                )
                self._assert_only(rep_cut, ViolationCode.INVALID_CUT)

        # Proper enum orientation through the same path is evaluated geometrically.
        rep_enum = validate_solution(
            prob,
            _direct_solution(
                (_origin_placement(),),
                cuts=(GuillotineCut(orientation=CutOrientation.VERTICAL, position_mm=Decimal("0")),),
            ),
        )
        self._assert_only(rep_enum, ViolationCode.INVALID_CUT)

    def test_extreme_exponent_literals_rejected_under_hostile_context(self) -> None:
        sol = _solution([{"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}])
        for literal in ("1e9999999999999999999999", "-1e9999999999999999999999", "1e-9999999999999999999999"):
            for label, prec, rounding, trap in _AMBIENT_CONTEXTS:
                with self.subTest(literal=literal[:8], context=label):
                    with _ambient_context(prec, rounding, trap):
                        rep = validate_payload(_problem(sheet={"width": literal}), sol)
                    self._assert_only(rep, ViolationCode.INVALID_DIMENSIONS)


if __name__ == "__main__":
    unittest.main()
