"""REV15-R2 regression tests (second independent adversarial review of SHA 392647a).

Covers:
- R2-01: exactness cannot be weakened through public module attributes (no module-level
  `Context` template; read-only `UNIT_TO_MM`; per-call fresh contexts).
- R2-02: huge Python ints (beyond the int->str conversion limit) in quantities, stage
  caps, rotations, and enum/bool fields yield structured violations, serializable
  reports, and no interpreter-wide setting changes.
- R2-03: direct API validates units, non-empty IDs, and structural types before
  sets/maps/arithmetic; `to_mm` validates `Unit` before the zero shortcut.
- R2-04: `validate_payload` validates the problem completely before interpreting the
  solution and reports only problem violations when the problem is invalid.
- R2-05: lexical length limit applies uniformly to numeric strings and JSON number
  tokens; directly supplied `Decimal` objects are governed by the canonical domain only.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from decimal import Context, Decimal, Inexact, Rounded, ROUND_FLOOR, getcontext, localcontext
from pathlib import Path
from typing import Any
from unittest import mock

REFERENCE_DIR = Path(__file__).resolve().parents[1]
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

import nesting_validator
from nesting_validator import (
    EXACT_GEOMETRY_PRECISION,
    MAX_NUMERIC_STRING_LENGTH,
    RATIO_METRICS_PRECISION,
    UNIT_TO_MM,
    ContractValidationError,
    CutOrientation,
    GuillotineCut,
    OversizedNumericLiteral,
    PartSpec,
    Placement,
    ProblemSpec,
    SheetLayout,
    SheetSpec,
    SolutionSpec,
    Unit,
    ViolationCode,
    check_problem_necessary_conditions,
    exact_geometry_context,
    load_json_exact,
    ratio_metrics_context,
    to_mm,
    validate_fixture_dict,
    validate_payload,
    validate_problem_spec,
    validate_solution,
)
from nesting_validator import contract as contract_module

# 5001 decimal digits: above CPython's default int->str conversion limit (4300).
HUGE_INT = 10**5000


def _problem(
    *,
    unit: Any = "mm",
    sheet: dict[str, Any] | None = None,
    part: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_sheet: dict[str, Any] = {"sheet_id": "s1", "width": 1000, "height": 500, "quantity": 1}
    base_part: dict[str, Any] = {
        "part_id": "p1",
        "width": 1000,
        "height": 500,
        "quantity": 1,
        "allow_rotation": False,
    }
    base_sheet.update(sheet or {})
    base_part.update(part or {})
    return {"problem_id": "r2_prob", "unit": unit, "sheets": [base_sheet], "parts": [base_part]}


def _solution(
    *,
    unit: Any = "mm",
    placement: dict[str, Any] | None = None,
    cuts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_placement: dict[str, Any] = {"placement_id": "pl_1", "part_id": "p1", "x": 0, "y": 0}
    base_placement.update(placement or {})
    layout: dict[str, Any] = {
        "sheet_instance_id": "sheet_1",
        "sheet_id": "s1",
        "placements": [base_placement],
    }
    if cuts is not None:
        layout["cuts"] = cuts
    return {"solution_id": "r2_sol", "unit": unit, "sheets": [layout]}


def _direct_problem(
    *,
    unit: Any = Unit.MM,
    sheet: dict[str, Any] | None = None,
    part: dict[str, Any] | None = None,
) -> ProblemSpec:
    sheet_fields: dict[str, Any] = {
        "sheet_id": "s1",
        "width_mm": Decimal("1000"),
        "height_mm": Decimal("500"),
        "quantity": 1,
    }
    part_fields: dict[str, Any] = {
        "part_id": "p1",
        "width_mm": Decimal("1000"),
        "height_mm": Decimal("500"),
        "allow_rotation": False,
    }
    sheet_fields.update(sheet or {})
    part_fields.update(part or {})
    return ProblemSpec(unit=unit, sheets=(SheetSpec(**sheet_fields),), parts=(PartSpec(**part_fields),))


def _direct_solution(
    *,
    unit: Any = Unit.MM,
    layout: dict[str, Any] | None = None,
    placement: dict[str, Any] | None = None,
) -> SolutionSpec:
    placement_fields: dict[str, Any] = {
        "placement_id": "pl_1",
        "part_id": "p1",
        "x_mm": Decimal("0"),
        "y_mm": Decimal("0"),
    }
    placement_fields.update(placement or {})
    layout_fields: dict[str, Any] = {
        "sheet_instance_id": "sheet_1",
        "sheet_id": "s1",
        "placements": (Placement(**placement_fields),),
    }
    layout_fields.update(layout or {})
    return SolutionSpec(unit=unit, sheets=(SheetLayout(**layout_fields),))


def _int_max_str_digits() -> int | None:
    getter = getattr(sys, "get_int_max_str_digits", None)
    return getter() if getter is not None else None


class _ReportAssertions(unittest.TestCase):
    def assert_only(self, report: Any, code: ViolationCode) -> None:
        self.assertFalse(report.is_valid, report.to_dict())
        self.assertEqual(report.error_codes, [code.value], report.to_dict())
        # The whole report must stay JSON-serializable (no huge ints, no crash).
        json.dumps(report.to_dict(), sort_keys=True)

    def assert_empty_metrics(self, report: Any) -> None:
        metrics = report.metrics
        self.assertEqual(metrics.sheets_used, 0)
        self.assertEqual(metrics.placements_count, 0)
        self.assertEqual(metrics.total_sheet_area_mm2, Decimal("0"))
        self.assertEqual(metrics.total_placed_part_area_mm2, Decimal("0"))
        self.assertEqual(metrics.guillotine_stages_by_sheet, {})


class TestR2_01NoMutablePublicArithmeticState(_ReportAssertions):
    """R2-01: exactness must not depend on any mutable or rebindable public object."""

    _OOB_PROBLEM = _problem()
    _OOB_SOLUTION = _solution(placement={"x": "0.1"})

    def _assert_exact_verdicts(self) -> None:
        report = validate_payload(self._OOB_PROBLEM, self._OOB_SOLUTION)
        self.assert_only(report, ViolationCode.OUT_OF_BOUNDS)
        self.assertEqual(report.violations[0].details["placement_box_mm"][2], Decimal("1000.1"))

        micro = validate_payload(
            self._OOB_PROBLEM, _solution(placement={"x": "0.0000000000000000000000001"})
        )
        self.assert_only(micro, ViolationCode.OUT_OF_BOUNDS)

        self.assertEqual(to_mm(Decimal("1"), Unit.IN), Decimal("25.4"))
        self.assertEqual(to_mm(Decimal("0.001"), Unit.M), Decimal("1"))

        third = validate_payload(
            _problem(sheet={"height": 300}, part={"height": 100}), _solution()
        )
        self.assertTrue(third.is_valid, third.to_dict())
        self.assertEqual(
            third.metrics.gross_utilization_ratio,
            Decimal("0." + "3" * RATIO_METRICS_PRECISION),
        )

    def test_no_module_level_context_object_exists(self) -> None:
        self.assertFalse(hasattr(nesting_validator, "EXACT_GEOMETRY_CONTEXT"))
        self.assertFalse(hasattr(nesting_validator, "RATIO_METRICS_CONTEXT"))
        module_contexts = [
            name for name, value in vars(contract_module).items() if isinstance(value, Context)
        ]
        self.assertEqual(module_contexts, [])

    def test_reviewer_reproduction_rebinding_public_context_and_constants_is_inert(self) -> None:
        hostile = Context(prec=4, rounding=ROUND_FLOOR, traps=[])
        hostile.traps[Inexact] = False
        hostile.traps[Rounded] = False
        with mock.patch.multiple(
            contract_module,
            create=True,
            EXACT_GEOMETRY_CONTEXT=hostile,
            RATIO_METRICS_CONTEXT=hostile.copy(),
            EXACT_GEOMETRY_PRECISION=4,
            RATIO_METRICS_PRECISION=2,
            RATIO_METRICS_ROUNDING=ROUND_FLOOR,
            UNIT_TO_MM={unit: Decimal("0") for unit in Unit},
        ):
            self._assert_exact_verdicts()
            with localcontext(hostile.copy()):
                self._assert_exact_verdicts()
        self._assert_exact_verdicts()

    def test_unit_to_mm_is_read_only_and_documentary(self) -> None:
        with self.assertRaises(TypeError):
            UNIT_TO_MM[Unit.MM] = Decimal("2")  # type: ignore[index]
        self.assertEqual(
            dict(UNIT_TO_MM),
            {
                Unit.MM: Decimal("1"),
                Unit.CM: Decimal("10"),
                Unit.M: Decimal("1000"),
                Unit.IN: Decimal("25.4"),
            },
        )

    def test_each_context_is_fresh_and_mutation_does_not_leak(self) -> None:
        with exact_geometry_context() as ctx:
            self.assertEqual(ctx.prec, EXACT_GEOMETRY_PRECISION)
            ctx.prec = 4
            ctx.traps[Inexact] = False
            ctx.traps[Rounded] = False
        with ratio_metrics_context() as rctx:
            self.assertEqual(rctx.prec, RATIO_METRICS_PRECISION)
            rctx.prec = 2
        with exact_geometry_context() as ctx_again:
            self.assertEqual(ctx_again.prec, 120)
            self.assertTrue(ctx_again.traps[Inexact])
            self.assertTrue(ctx_again.traps[Rounded])
            self.assertEqual(ctx_again.Emin, -999999)
            self.assertEqual(ctx_again.Emax, 999999)
        with ratio_metrics_context() as rctx_again:
            self.assertEqual(rctx_again.prec, 28)
        self.assertEqual(EXACT_GEOMETRY_PRECISION, 120)
        self.assertEqual(RATIO_METRICS_PRECISION, 28)
        self._assert_exact_verdicts()


class TestR2_02HugeIntegersFailClosedStructured(_ReportAssertions):
    """R2-02: legitimate but out-of-domain Python ints never raise ValueError."""

    def setUp(self) -> None:
        self._digits_before = _int_max_str_digits()

    def tearDown(self) -> None:
        # No global interpreter change: the int->str limit is untouched.
        self.assertEqual(_int_max_str_digits(), self._digits_before)

    def test_dict_api_huge_quantities_stages_and_rotation(self) -> None:
        cases = (
            ("part_quantity", _problem(part={"quantity": HUGE_INT}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("part_quantity_neg", _problem(part={"quantity": -HUGE_INT}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("sheet_quantity", _problem(sheet={"quantity": HUGE_INT}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("sheet_stages", _problem(sheet={"max_guillotine_stages": HUGE_INT}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("rotation", _problem(), _solution(placement={"rotation_deg": HUGE_INT}), ViolationCode.INVALID_ROTATION_ANGLE),
            ("rotation_neg", _problem(), _solution(placement={"rotation_deg": -HUGE_INT}), ViolationCode.INVALID_ROTATION_ANGLE),
            ("allow_rotation", _problem(part={"allow_rotation": HUGE_INT}), _solution(), ViolationCode.INVALID_CONTRACT),
            ("grain", _problem(part={"grain": HUGE_INT}), _solution(), ViolationCode.INVALID_GRAIN),
            ("unit", _problem(unit=HUGE_INT), _solution(), ViolationCode.INVALID_UNIT),
            ("sheet_id", _problem(sheet={"sheet_id": HUGE_INT}), _solution(), ViolationCode.INVALID_CONTRACT),
            (
                "cut_orientation",
                _problem(),
                _solution(cuts=[{"orientation": HUGE_INT, "position": 0}]),
                ViolationCode.INVALID_CUT,
            ),
        )
        for label, prob, sol, code in cases:
            with self.subTest(case=label):
                report = validate_payload(prob, sol)
                self.assert_only(report, code)
                for violation in report.violations:
                    self.assertLess(len(violation.message), 1000)

    def test_domain_bound_on_ints_just_beyond_safe_magnitude(self) -> None:
        report = validate_payload(_problem(), _solution(placement={"rotation_deg": 10**18 + 1}))
        self.assert_only(report, ViolationCode.INVALID_ROTATION_ANGLE)
        self.assertEqual(report.violations[0].details["reason"], "OUT_OF_ARITHMETIC_DOMAIN")
        # In-domain but unsupported angle still reaches the geometric angle check.
        report_small = validate_payload(_problem(), _solution(placement={"rotation_deg": 45}))
        self.assert_only(report_small, ViolationCode.INVALID_ROTATION_ANGLE)

    def test_direct_api_huge_ints(self) -> None:
        problem_cases = (
            ("part_quantity", {}, {"quantity": HUGE_INT}, ViolationCode.INVALID_DIMENSIONS),
            ("part_quantity_neg", {}, {"quantity": -HUGE_INT}, ViolationCode.INVALID_DIMENSIONS),
            ("sheet_quantity", {"quantity": HUGE_INT}, {}, ViolationCode.INVALID_DIMENSIONS),
            ("sheet_quantity_neg", {"quantity": -HUGE_INT}, {}, ViolationCode.INVALID_DIMENSIONS),
            ("sheet_stages", {"max_guillotine_stages": HUGE_INT}, {}, ViolationCode.INVALID_DIMENSIONS),
            ("part_grain", {}, {"grain": HUGE_INT}, ViolationCode.INVALID_GRAIN),
            ("part_allow_rotation", {}, {"allow_rotation": HUGE_INT}, ViolationCode.INVALID_CONTRACT),
            ("sheet_id", {"sheet_id": HUGE_INT}, {}, ViolationCode.INVALID_CONTRACT),
            ("part_id", {}, {"part_id": HUGE_INT}, ViolationCode.INVALID_CONTRACT),
        )
        for label, sheet_over, part_over, code in problem_cases:
            with self.subTest(case=label):
                prob = _direct_problem(sheet=sheet_over, part=part_over)
                self.assert_only(validate_solution(prob, _direct_solution()), code)
                self.assertEqual(
                    sorted({v.code for v in check_problem_necessary_conditions(prob)}), [code]
                )

        for label, rotation in (("pos", HUGE_INT), ("neg", -HUGE_INT)):
            with self.subTest(rotation=label):
                report = validate_solution(
                    _direct_problem(), _direct_solution(placement={"rotation_deg": rotation})
                )
                self.assert_only(report, ViolationCode.INVALID_ROTATION_ANGLE)

        report_ori = validate_solution(
            _direct_problem(),
            _direct_solution(
                layout={"cuts": (GuillotineCut(orientation=HUGE_INT, position_mm=Decimal("0")),)}
            ),
        )
        self.assert_only(report_ori, ViolationCode.INVALID_CUT)


class TestR2_03DirectApiContractParity(_ReportAssertions):
    """R2-03: direct dataclasses cannot pass what the parser rejects."""

    def test_direct_units_rejected(self) -> None:
        for label, unit in (("px", "px"), ("plain_mm_str", "mm"), ("none", None), ("huge", HUGE_INT)):
            with self.subTest(problem_unit=label):
                prob = _direct_problem(unit=unit)
                self.assert_only(validate_solution(prob, _direct_solution()), ViolationCode.INVALID_UNIT)
                self.assertEqual(
                    [v.code for v in validate_problem_spec(prob)], [ViolationCode.INVALID_UNIT]
                )
            with self.subTest(solution_unit=label):
                self.assert_only(
                    validate_solution(_direct_problem(), _direct_solution(unit=unit)),
                    ViolationCode.INVALID_UNIT,
                )

    def test_direct_empty_and_non_string_ids_rejected(self) -> None:
        # Reviewer reproductions: sheet_id='' in both problem and layout; placement_id=''.
        self.assert_only(
            validate_solution(
                _direct_problem(sheet={"sheet_id": ""}), _direct_solution(layout={"sheet_id": ""})
            ),
            ViolationCode.INVALID_CONTRACT,
        )
        solution_cases = (
            ("placement_id_empty", {}, {"placement_id": ""}),
            ("placement_id_blank", {}, {"placement_id": "   "}),
            ("placement_part_id_empty", {}, {"part_id": ""}),
            ("placement_id_list", {}, {"placement_id": []}),
            ("layout_sheet_id_empty", {"sheet_id": ""}, {}),
            ("layout_instance_id_empty", {"sheet_instance_id": ""}, {}),
            ("layout_instance_id_list", {"sheet_instance_id": []}, {}),
        )
        for label, layout_over, placement_over in solution_cases:
            with self.subTest(case=label):
                self.assert_only(
                    validate_solution(
                        _direct_problem(),
                        _direct_solution(layout=layout_over, placement=placement_over),
                    ),
                    ViolationCode.INVALID_CONTRACT,
                )

        for label, sheet_over, part_over in (
            ("sheet_id_list", {"sheet_id": []}, {}),
            ("sheet_id_empty", {"sheet_id": ""}, {}),
            ("part_id_list", {}, {"part_id": []}),
            ("part_id_empty", {}, {"part_id": ""}),
        ):
            with self.subTest(case=label):
                prob = _direct_problem(sheet=sheet_over, part=part_over)
                # Previously sheet_id=[] raised TypeError when inserted into a set.
                self.assertEqual(
                    [v.code for v in validate_problem_spec(prob)], [ViolationCode.INVALID_CONTRACT]
                )
                self.assert_only(validate_solution(prob, _direct_solution()), ViolationCode.INVALID_CONTRACT)

    def test_direct_structural_types_rejected(self) -> None:
        self.assertEqual(
            [v.code for v in validate_problem_spec(None)],  # type: ignore[arg-type]
            [ViolationCode.INVALID_CONTRACT],
        )
        self.assert_only(
            validate_solution(None, _direct_solution()),  # type: ignore[arg-type]
            ViolationCode.INVALID_CONTRACT,
        )
        self.assert_only(
            validate_solution(_direct_problem(), None),  # type: ignore[arg-type]
            ViolationCode.INVALID_CONTRACT,
        )
        valid_sheet = _direct_problem().sheets[0]
        valid_part = _direct_problem().parts[0]
        for label, prob in (
            ("sheets_none", ProblemSpec(unit=Unit.MM, sheets=None, parts=(valid_part,))),  # type: ignore[arg-type]
            ("parts_int", ProblemSpec(unit=Unit.MM, sheets=(valid_sheet,), parts=5)),  # type: ignore[arg-type]
            ("sheet_elem_dict", ProblemSpec(unit=Unit.MM, sheets=({},), parts=(valid_part,))),  # type: ignore[arg-type]
            ("part_elem_none", ProblemSpec(unit=Unit.MM, sheets=(valid_sheet,), parts=(None,))),  # type: ignore[arg-type]
            ("problem_id_empty", ProblemSpec(unit=Unit.MM, sheets=(valid_sheet,), parts=(valid_part,), problem_id="")),
        ):
            with self.subTest(problem=label):
                self.assert_only(validate_solution(prob, _direct_solution()), ViolationCode.INVALID_CONTRACT)

        for label, sol in (
            ("sheets_none", SolutionSpec(unit=Unit.MM, sheets=None)),  # type: ignore[arg-type]
            ("layout_elem_str", SolutionSpec(unit=Unit.MM, sheets=("sheet_1",))),  # type: ignore[arg-type]
            ("placements_none", _direct_solution(layout={"placements": None})),
            ("placement_elem_dict", _direct_solution(layout={"placements": ({},)})),
            ("solution_id_empty", SolutionSpec(unit=Unit.MM, sheets=(), solution_id="")),
        ):
            with self.subTest(solution=label):
                self.assert_only(validate_solution(_direct_problem(), sol), ViolationCode.INVALID_CONTRACT)

        for label, cuts in (
            ("cuts_str", "vertical"),
            ("cut_elem_dict", ({"orientation": "vertical", "position": 0},)),
            (
                "cut_id_empty",
                (GuillotineCut(orientation=CutOrientation.VERTICAL, position_mm=Decimal("0"), cut_id=""),),
            ),
            (
                "panel_box_decimal",
                (
                    GuillotineCut(
                        orientation=CutOrientation.VERTICAL,
                        position_mm=Decimal("0"),
                        panel_box_mm=Decimal("0"),  # type: ignore[arg-type]
                    ),
                ),
            ),
        ):
            with self.subTest(cuts=label):
                self.assert_only(
                    validate_solution(_direct_problem(), _direct_solution(layout={"cuts": cuts})),
                    ViolationCode.INVALID_CUT,
                )

    def test_direct_valid_instance_still_valid(self) -> None:
        report = validate_solution(_direct_problem(), _direct_solution())
        self.assertTrue(report.is_valid, report.to_dict())
        self.assertEqual(report.metrics.total_placed_part_area_mm2, Decimal("500000"))

    def test_to_mm_validates_unit_before_zero_shortcut(self) -> None:
        for value in (Decimal("1"), Decimal("0"), Decimal("-0E+5")):
            for unit_label, unit in (("px", "px"), ("plain_mm_str", "mm"), ("none", None), ("huge", HUGE_INT)):
                with self.subTest(value=str(value), unit=unit_label):
                    with self.assertRaises(ContractValidationError) as err_ctx:
                        to_mm(value, unit)  # type: ignore[arg-type]
                    self.assertEqual(
                        [v.code for v in err_ctx.exception.violations], [ViolationCode.INVALID_UNIT]
                    )
        self.assertEqual(to_mm(Decimal("0"), Unit.MM), Decimal("0"))
        self.assertEqual(to_mm(Decimal("2"), Unit.IN), Decimal("50.8"))
        self.assertEqual(to_mm(Decimal("1.5"), Unit.CM), Decimal("15"))


class TestR2_04ProblemValidationPrecedesSolutionParsing(_ReportAssertions):
    """R2-04: an invalid problem yields only problem violations and empty metrics."""

    def test_reviewer_reproductions(self) -> None:
        # Width 0 + solution unit 'px': previously only the solution INVALID_UNIT was returned.
        rep_zero = validate_payload(_problem(sheet={"width": 0}), _solution(unit="px"))
        self.assert_only(rep_zero, ViolationCode.INVALID_DIMENSIONS)
        self.assert_empty_metrics(rep_zero)

        # Width 1e999999 + solution unit 'px': previously both codes were returned.
        rep_huge = validate_payload(_problem(sheet={"width": "1e999999"}), _solution(unit="px"))
        self.assert_only(rep_huge, ViolationCode.INVALID_DIMENSIONS)
        self.assert_empty_metrics(rep_huge)

    def test_combinations_of_problem_and_solution_errors(self) -> None:
        bad_solutions = (
            ("unit_px", _solution(unit="px")),
            ("not_dict", "not a solution"),
            ("none", None),
            ("unknown_part", _solution(placement={"part_id": "ghost"})),
            ("bad_rotation", _solution(placement={"rotation_deg": HUGE_INT})),
            ("bad_cut", _solution(cuts=[{"orientation": "diag", "position": 0}])),
        )
        bad_problems = (
            ("physical_width_zero", _problem(sheet={"width": 0}), ViolationCode.INVALID_DIMENSIONS),
            ("physical_neg_kerf", _problem(sheet={"kerf": -1}), ViolationCode.INVALID_DIMENSIONS),
            (
                "physical_trim_consumes_sheet",
                _problem(sheet={"trim": {"left": 500, "right": 500}}),
                ViolationCode.INVALID_DIMENSIONS,
            ),
            ("physical_part_qty_zero", _problem(part={"quantity": 0}), ViolationCode.INVALID_DIMENSIONS),
            ("domain_width", _problem(sheet={"width": "1e999999"}), ViolationCode.INVALID_DIMENSIONS),
            ("domain_qty", _problem(part={"quantity": HUGE_INT}), ViolationCode.INVALID_DIMENSIONS),
            ("structure_unit", _problem(unit="px"), ViolationCode.INVALID_UNIT),
            ("structure_sheets", {**_problem(), "sheets": []}, ViolationCode.INVALID_CONTRACT),
        )
        for p_label, prob, code in bad_problems:
            for s_label, sol in bad_solutions:
                with self.subTest(problem=p_label, solution=s_label):
                    report = validate_payload(prob, sol)
                    self.assert_only(report, code)
                    self.assert_empty_metrics(report)
                    for violation in report.violations:
                        self.assertFalse(violation.message.startswith("solution"), violation.message)

    def test_payload_and_direct_api_agree_on_invalid_problem(self) -> None:
        rep_payload = validate_payload(_problem(sheet={"width": 0}), _solution(unit="px"))
        rep_direct = validate_solution(
            _direct_problem(sheet={"width_mm": Decimal("0")}), None  # type: ignore[arg-type]
        )
        self.assertEqual(rep_payload.error_codes, rep_direct.error_codes)
        self.assert_empty_metrics(rep_direct)

    def test_valid_problem_still_reports_solution_errors(self) -> None:
        self.assert_only(validate_payload(_problem(), _solution(unit="px")), ViolationCode.INVALID_UNIT)
        self.assert_only(validate_payload(_problem(), "x"), ViolationCode.INVALID_CONTRACT)


class TestR2_05UniformLexicalLengthPolicy(_ReportAssertions):
    """R2-05: the lexical limit applies to every textual numeral, JSON tokens included."""

    @staticmethod
    def _fixture_json(width_token: str, quantity_token: str = "1") -> str:
        return (
            '{"problem":{"problem_id":"lex","unit":"mm","sheets":[{"sheet_id":"s1",'
            f'"width":{width_token},"height":500,"quantity":1}}],"parts":[{{"part_id":"p1",'
            f'"width":1,"height":500,"quantity":{quantity_token},"allow_rotation":false}}]}},'
            '"solution":{"solution_id":"sol","unit":"mm","sheets":[{"sheet_instance_id":"sheet_1",'
            '"sheet_id":"s1","placements":[{"placement_id":"pl_1","part_id":"p1","x":0,"y":0}]}]}}'
        )

    def _load(self, text: str) -> Any:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "lexical.json"
            path.write_text(text, encoding="utf-8")
            return load_json_exact(path)

    def test_oversized_float_token_rejected_like_numeric_string(self) -> None:
        long_one = "1." + "0" * 600  # canonical value 1, 602 characters
        loaded = self._load(self._fixture_json(long_one))
        self.assertIsInstance(loaded["problem"]["sheets"][0]["width"], OversizedNumericLiteral)
        rep_token = validate_fixture_dict(loaded)
        self.assert_only(rep_token, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(rep_token.violations[0].details["literal_length"], len(long_one))

        rep_string = validate_payload(_problem(sheet={"width": long_one}), _solution())
        self.assert_only(rep_string, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(rep_token.error_codes, rep_string.error_codes)
        self.assertEqual(
            rep_token.violations[0].details["literal_length"],
            rep_string.violations[0].details["literal_length"],
        )

    def test_oversized_int_tokens_rejected_structurally_without_loader_crash(self) -> None:
        digits_before = _int_max_str_digits()
        for label, width_tok, qty_tok in (
            ("qty_5001_digits", "1000", "1" + "0" * 5000),
            ("width_600_digits", "1" + "0" * 599, "1"),
        ):
            with self.subTest(case=label):
                report = validate_fixture_dict(self._load(self._fixture_json(width_tok, qty_tok)))
                self.assert_only(report, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(_int_max_str_digits(), digits_before)

        # Within the lexical limit, a long int token is parsed and domain-checked.
        rep_500 = validate_fixture_dict(self._load(self._fixture_json("1000", "1" + "0" * 499)))
        self.assert_only(rep_500, ViolationCode.INVALID_DIMENSIONS)
        self.assertEqual(rep_500.violations[0].details["reason"], "OUT_OF_ARITHMETIC_DOMAIN")

    def test_boundary_tokens_at_lexical_limit_accepted_when_canonically_valid(self) -> None:
        at_limit = "1000." + "0" * (MAX_NUMERIC_STRING_LENGTH - 5)
        self.assertEqual(len(at_limit), MAX_NUMERIC_STRING_LENGTH)
        over_limit = at_limit + "0"
        rep_token_ok = validate_fixture_dict(self._load(self._fixture_json(at_limit)))
        rep_string_ok = validate_payload(_problem(sheet={"width": at_limit}, part={"width": 1000}), _solution())
        self.assertTrue(rep_token_ok.is_valid, rep_token_ok.to_dict())
        self.assertTrue(rep_string_ok.is_valid, rep_string_ok.to_dict())
        self.assert_only(
            validate_fixture_dict(self._load(self._fixture_json(over_limit))),
            ViolationCode.INVALID_DIMENSIONS,
        )
        self.assert_only(
            validate_payload(_problem(sheet={"width": over_limit}), _solution()),
            ViolationCode.INVALID_DIMENSIONS,
        )

    def test_direct_decimal_objects_governed_by_canonical_domain_only(self) -> None:
        # Documented policy: Decimal objects are not text; their exact canonical value decides.
        long_one = Decimal("1." + "0" * 600)
        long_thousand = Decimal("1000." + "0" * 600)
        rep_dict = validate_payload(
            _problem(sheet={"width": long_thousand}, part={"width": long_one}),
            _solution(),
        )
        self.assertTrue(rep_dict.is_valid, rep_dict.to_dict())
        rep_direct = validate_solution(
            _direct_problem(sheet={"width_mm": long_thousand}, part={"width_mm": long_one}),
            _direct_solution(),
        )
        self.assertTrue(rep_direct.is_valid, rep_direct.to_dict())
        # Scale beyond the canonical domain is still rejected regardless of representation.
        too_fine = Decimal("1." + "0" * 600 + "1")
        self.assert_only(
            validate_payload(_problem(part={"width": too_fine}), _solution()),
            ViolationCode.INVALID_DIMENSIONS,
        )

    def test_ambient_context_untouched(self) -> None:
        before = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
        self._load(self._fixture_json("1." + "0" * 600))
        after = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
