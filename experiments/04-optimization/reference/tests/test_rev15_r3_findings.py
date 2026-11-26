"""REV15-R3 regression tests (third independent adversarial review of SHA e17fd23).

Covers:
- R3-01: textual numerals (JSON float tokens, dict-API strings) are constructed in a fresh
  private decimal context. Short tokens whose exponent is not exactly representable
  (including zero and either sign) become structured `UNREPRESENTABLE_NUMERIC_LITERAL`
  violations regardless of ambient traps, never set ambient flags, and never break
  problem-before-solution precedence (loader, dict API, and CLI).
- R3-02: a single canonical-ID policy (non-empty `str` equal to its own `strip()`, no
  normalization) is enforced identically by the parsers and the direct dataclass API for
  stock/part definitions, sheet instances, placements, cuts, and references.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from decimal import (
    Clamped,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    ROUND_FLOOR,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from pathlib import Path
from typing import Any

REFERENCE_DIR = Path(__file__).resolve().parents[1]
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

from nesting_validator import (
    MAX_LITERAL_EXPONENT,
    CutOrientation,
    GuillotineCut,
    PartSpec,
    Placement,
    ProblemSpec,
    SheetLayout,
    SheetSpec,
    SolutionSpec,
    Unit,
    UnrepresentableNumericLiteral,
    ViolationCode,
    cli,
    load_json_exact,
    parse_problem,
    parse_solution,
    validate_fixture_file,
    validate_payload,
    validate_problem_spec,
    validate_solution,
)
from nesting_validator import contract as contract_module

UNREPRESENTABLE = "UNREPRESENTABLE_NUMERIC_LITERAL"

_SIGNALS = (Clamped, DivisionByZero, Inexact, InvalidOperation, Overflow, Rounded, Subnormal, Underflow)

# Short (<= MAX_NUMERIC_STRING_LENGTH) syntactically valid JSON numerals that are not exactly
# representable: beyond the decimal library's exponent range, or beyond +/-MAX_LITERAL_EXPONENT.
UNREPRESENTABLE_TOKENS: tuple[tuple[str, str], ...] = (
    ("pos_huge_exp", "1e9999999999999999999999999999"),
    ("neg_value_huge_exp", "-1e9999999999999999999999999999"),
    ("pos_tiny_exp", "1e-9999999999999999999999999999"),
    ("zero_huge_exp", "0e9999999999999999999999999999"),
    ("neg_zero_huge_exp", "-0e9999999999999999999999999999"),
    ("zero_tiny_exp", "0e-9999999999999999999999999999"),
    ("frac_zero_huge_exp", "0.0e9999999999999999999999999999"),
    ("upper_e_plus", "1E+9999999999999999999999999999"),
    ("policy_pos", "1e1000000"),
    ("policy_neg_exp", "1e-1000000"),
    ("policy_zero", "0e1000000"),
    ("policy_neg_zero_tiny", "-0e-1000000"),
)

# Zero tokens whose stored exponent is within the policy are exactly zero and accepted.
REPRESENTABLE_ZERO_TOKENS: tuple[str, ...] = ("0e999999", "-0e999999", "0e-999999", "-0.0", "0E+0")

PROBLEM_TOKEN = "@@PROBLEM_TOKEN@@"
SOLUTION_TOKEN = "@@SOLUTION_TOKEN@@"


def _problem(
    *,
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
    return {"problem_id": "r3_prob", "unit": "mm", "sheets": [base_sheet], "parts": [base_part]}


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
    return {"solution_id": "r3_sol", "unit": unit, "sheets": [layout]}


def _fixture_text(problem: Any, solution: Any, problem_token: str = "", solution_token: str = "") -> str:
    """Serialize a fixture, splicing raw JSON number tokens in place of placeholders."""
    text = json.dumps({"problem": problem, "solution": solution})
    if problem_token:
        text = text.replace(json.dumps(PROBLEM_TOKEN), problem_token)
    if solution_token:
        text = text.replace(json.dumps(SOLUTION_TOKEN), solution_token)
    return text


@contextlib.contextmanager
def _hostile_ambient(trap_invalid: bool):
    """Ambient context with low precision, floor rounding, chosen traps, and cleared flags."""
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_FLOOR
        ctx.traps[InvalidOperation] = trap_invalid
        ctx.traps[Inexact] = trap_invalid
        ctx.traps[Rounded] = trap_invalid
        ctx.clear_flags()
        yield ctx


def _raised_flags(ctx: Any) -> list[str]:
    return [signal.__name__ for signal in _SIGNALS if ctx.flags[signal]]


class _ReportAssertions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        path = self.tmpdir / name
        path.write_text(text, encoding="utf-8")
        return path

    def assert_only(self, report: Any, code: ViolationCode) -> None:
        self.assertFalse(report.is_valid, report.to_dict())
        self.assertEqual(report.error_codes, [code.value], report.to_dict())
        json.dumps(report.to_dict(), sort_keys=True)

    def assert_unrepresentable(self, report: Any, code: ViolationCode) -> None:
        self.assert_only(report, code)
        self.assertEqual(
            [v.details.get("reason") for v in report.violations], [UNREPRESENTABLE], report.to_dict()
        )
        self.assertEqual(report.violations[0].details["max_literal_exponent"], MAX_LITERAL_EXPONENT)

    def assert_empty_metrics(self, report: Any) -> None:
        self.assertEqual(report.metrics.sheets_used, 0)
        self.assertEqual(report.metrics.placements_count, 0)
        self.assertEqual(report.metrics.total_sheet_area_mm2, Decimal("0"))
        self.assertEqual(report.metrics.guillotine_stages_by_sheet, {})


class TestR3_01IsolatedLiteralConstruction(_ReportAssertions):
    """R3-01: literal construction is isolated and fails closed with structured violations."""

    def test_reviewer_reproduction_fixture_file_under_both_trap_settings(self) -> None:
        for label, token in UNREPRESENTABLE_TOKENS:
            path = self.write(
                f"{label}.json",
                _fixture_text(_problem(sheet={"width": PROBLEM_TOKEN}), _solution(), token),
            )
            for trap in (True, False):
                with self.subTest(token=label, trap_invalid=trap):
                    with _hostile_ambient(trap) as ctx:
                        report = validate_fixture_file(path)
                        self.assertEqual(_raised_flags(ctx), [])
                    self.assert_unrepresentable(report, ViolationCode.INVALID_DIMENSIONS)
                    self.assertEqual(report.violations[0].details["literal_length"], len(token))
                    self.assert_empty_metrics(report)

    def test_loader_returns_typed_marker_without_touching_ambient(self) -> None:
        for label, token in UNREPRESENTABLE_TOKENS:
            path = self.write(
                f"{label}.json",
                _fixture_text(
                    _problem(sheet={"width": PROBLEM_TOKEN}),
                    _solution(placement={"x": SOLUTION_TOKEN}),
                    token,
                    token,
                ),
            )
            for trap in (True, False):
                with self.subTest(token=label, trap_invalid=trap):
                    with _hostile_ambient(trap) as ctx:
                        loaded = load_json_exact(path)
                        self.assertEqual(_raised_flags(ctx), [])
                    width = loaded["problem"]["sheets"][0]["width"]
                    x = loaded["solution"]["sheets"][0]["placements"][0]["x"]
                    self.assertEqual(width, UnrepresentableNumericLiteral(length=len(token)))
                    self.assertEqual(x, UnrepresentableNumericLiteral(length=len(token)))

    def test_every_numeric_field_rejects_token_with_its_own_code(self) -> None:
        token = "1e9999999999999999999999999999"
        cases = (
            ("sheet_width", _problem(sheet={"width": PROBLEM_TOKEN}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("sheet_kerf", _problem(sheet={"kerf": PROBLEM_TOKEN}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            (
                "sheet_trim_left",
                _problem(sheet={"trim": {"left": PROBLEM_TOKEN}}),
                _solution(),
                ViolationCode.INVALID_DIMENSIONS,
            ),
            ("sheet_quantity", _problem(sheet={"quantity": PROBLEM_TOKEN}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            (
                "sheet_stages",
                _problem(sheet={"max_guillotine_stages": PROBLEM_TOKEN}),
                _solution(),
                ViolationCode.INVALID_DIMENSIONS,
            ),
            ("part_height", _problem(part={"height": PROBLEM_TOKEN}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("part_quantity", _problem(part={"quantity": PROBLEM_TOKEN}), _solution(), ViolationCode.INVALID_DIMENSIONS),
            ("placement_x", _problem(), _solution(placement={"x": SOLUTION_TOKEN}), ViolationCode.INVALID_CONTRACT),
            (
                "placement_rotation",
                _problem(),
                _solution(placement={"rotation_deg": SOLUTION_TOKEN}),
                ViolationCode.INVALID_ROTATION_ANGLE,
            ),
            (
                "cut_position",
                _problem(),
                _solution(cuts=[{"orientation": "vertical", "position": SOLUTION_TOKEN}]),
                ViolationCode.INVALID_CUT,
            ),
            (
                "cut_panel_box",
                _problem(),
                _solution(
                    cuts=[
                        {
                            "orientation": "vertical",
                            "position": 0,
                            "panel_box": [SOLUTION_TOKEN, 0, 1000, 500],
                        }
                    ]
                ),
                ViolationCode.INVALID_CUT,
            ),
        )
        for label, prob, sol, code in cases:
            with self.subTest(field=label):
                path = self.write(f"{label}.json", _fixture_text(prob, sol, token, token))
                with _hostile_ambient(True) as ctx:
                    report = validate_fixture_file(path)
                    self.assertEqual(_raised_flags(ctx), [])
                self.assert_unrepresentable(report, code)

    def test_problem_diagnostics_precede_solution_token_failures(self) -> None:
        token = "0e9999999999999999999999999999"
        # Physically invalid problem + unrepresentable solution token.
        path_zero = self.write(
            "zero_width.json",
            _fixture_text(_problem(sheet={"width": 0}), _solution(placement={"x": SOLUTION_TOKEN}), solution_token=token),
        )
        # Unrepresentable problem token + unrepresentable solution token + bad solution unit.
        path_both = self.write(
            "both.json",
            _fixture_text(
                _problem(sheet={"width": PROBLEM_TOKEN}),
                _solution(unit="px", placement={"x": SOLUTION_TOKEN, "rotation_deg": SOLUTION_TOKEN}),
                token,
                token,
            ),
        )
        for trap in (True, False):
            with self.subTest(trap_invalid=trap):
                with _hostile_ambient(trap) as ctx:
                    rep_zero = validate_fixture_file(path_zero)
                    rep_both = validate_fixture_file(path_both)
                    self.assertEqual(_raised_flags(ctx), [])
                self.assert_only(rep_zero, ViolationCode.INVALID_DIMENSIONS)
                self.assert_empty_metrics(rep_zero)
                self.assert_unrepresentable(rep_both, ViolationCode.INVALID_DIMENSIONS)
                self.assert_empty_metrics(rep_both)
                for violation in rep_zero.violations + rep_both.violations:
                    self.assertFalse(violation.message.startswith("solution"), violation.message)
                self.assertTrue(rep_both.violations[0].message.startswith("problem.sheets[0].width"))

        # Valid problem: the solution token failure is reported structurally.
        path_sol = self.write(
            "sol_only.json",
            _fixture_text(_problem(), _solution(placement={"x": SOLUTION_TOKEN}), solution_token=token),
        )
        self.assert_unrepresentable(validate_fixture_file(path_sol), ViolationCode.INVALID_CONTRACT)

    def test_string_equivalents_match_token_reports(self) -> None:
        for label, token in UNREPRESENTABLE_TOKENS:
            for padded in (token, f"  {token}  "):
                for trap in (True, False):
                    with self.subTest(token=label, padded=padded != token, trap_invalid=trap):
                        path = self.write(
                            f"{label}.json",
                            _fixture_text(_problem(sheet={"width": PROBLEM_TOKEN}), _solution(), token),
                        )
                        with _hostile_ambient(trap) as ctx:
                            rep_token = validate_fixture_file(path)
                            rep_string = validate_payload(_problem(sheet={"width": padded}), _solution())
                            self.assertEqual(_raised_flags(ctx), [])
                        self.assert_unrepresentable(rep_string, ViolationCode.INVALID_DIMENSIONS)
                        self.assertEqual(rep_token.to_dict(), rep_string.to_dict())

    def test_representable_zero_tokens_and_strings_are_exact_zero(self) -> None:
        for token in REPRESENTABLE_ZERO_TOKENS:
            with self.subTest(token=token):
                path = self.write(
                    "zero.json",
                    _fixture_text(_problem(sheet={"kerf": PROBLEM_TOKEN}), _solution(), token),
                )
                with _hostile_ambient(True) as ctx:
                    rep_token = validate_fixture_file(path)
                    rep_string = validate_payload(_problem(sheet={"kerf": token}), _solution())
                    self.assertEqual(_raised_flags(ctx), [])
                self.assertTrue(rep_token.is_valid, rep_token.to_dict())
                self.assertTrue(rep_string.is_valid, rep_string.to_dict())
                self.assertEqual(parse_problem(_problem(sheet={"kerf": token})).sheets[0].kerf_mm, Decimal("0"))

    def test_exponent_policy_boundary_and_domain_reason_preserved(self) -> None:
        # Stored exponent exactly at +/-MAX_LITERAL_EXPONENT is representable; the value is then
        # rejected (if non-zero) by the canonical domain, as before R3.
        for literal in ("1e999999", "-1e999999", "1e-999999"):
            with self.subTest(literal=literal):
                report = validate_payload(_problem(sheet={"width": literal}), _solution())
                self.assert_only(report, ViolationCode.INVALID_DIMENSIONS)
                self.assertEqual(report.violations[0].details["reason"], "OUT_OF_ARITHMETIC_DOMAIN")
        for literal in ("1e1000000", "1e-1000000", "0e1000000", "0e-1000000"):
            with self.subTest(literal=literal):
                self.assert_unrepresentable(
                    validate_payload(_problem(sheet={"width": literal}), _solution()),
                    ViolationCode.INVALID_DIMENSIONS,
                )

    def test_malformed_strings_still_rejected_as_invalid_values(self) -> None:
        for literal in ("1e", "e5", "1e5e5", "abc", "1.2.3"):
            with self.subTest(literal=literal):
                with _hostile_ambient(True) as ctx:
                    report = validate_payload(_problem(sheet={"width": literal}), _solution())
                    self.assertEqual(_raised_flags(ctx), [])
                self.assert_only(report, ViolationCode.INVALID_DIMENSIONS)
                self.assertNotEqual(report.violations[0].details.get("reason"), UNREPRESENTABLE)

    def test_literal_helper_is_exact_and_isolated(self) -> None:
        for text in ("25.40", "-0.000", "1E+5", "123456789012345678901234567890.123", "1e999999"):
            with self.subTest(text=text):
                with _hostile_ambient(True) as ctx:
                    value = contract_module._decimal_from_text(text)
                    self.assertEqual(_raised_flags(ctx), [])
                self.assertIsNotNone(value)
                self.assertEqual(value.as_tuple(), Decimal(text).as_tuple())
        for label, token in UNREPRESENTABLE_TOKENS:
            for trap in (True, False):
                with self.subTest(token=label, trap_invalid=trap):
                    with _hostile_ambient(trap) as ctx:
                        self.assertIsNone(contract_module._decimal_from_text(token))
                        self.assertEqual(_raised_flags(ctx), [])

    def test_cli_validate_and_validate_fixture_report_structured_violation(self) -> None:
        token = "1e9999999999999999999999999999"
        problem_path = self.write(
            "problem.json", json.dumps(_problem(sheet={"width": PROBLEM_TOKEN})).replace(json.dumps(PROBLEM_TOKEN), token)
        )
        solution_path = self.write(
            "solution.json", json.dumps(_solution(placement={"x": SOLUTION_TOKEN})).replace(json.dumps(SOLUTION_TOKEN), token)
        )
        fixture_path = self.write(
            "fixture.json",
            _fixture_text(_problem(sheet={"width": PROBLEM_TOKEN}), _solution(placement={"x": SOLUTION_TOKEN}), token, token),
        )
        for trap in (True, False):
            with self.subTest(command="validate", trap_invalid=trap):
                buf = io.StringIO()
                with _hostile_ambient(trap) as ctx, contextlib.redirect_stdout(buf):
                    rc = cli.main(["validate", "--problem", str(problem_path), "--solution", str(solution_path)])
                self.assertEqual(_raised_flags(ctx), [])
                self.assertEqual(rc, 1)
                out = json.loads(buf.getvalue())
                self.assertEqual(out["error_codes"], [ViolationCode.INVALID_DIMENSIONS.value])
                self.assertEqual([v["details"]["reason"] for v in out["violations"]], [UNREPRESENTABLE])
            with self.subTest(command="validate-fixture", trap_invalid=trap):
                buf = io.StringIO()
                with _hostile_ambient(trap) as ctx, contextlib.redirect_stdout(buf):
                    rc = cli.main(["validate-fixture", str(fixture_path)])
                self.assertEqual(_raised_flags(ctx), [])
                self.assertEqual(rc, 1)
                out = json.loads(buf.getvalue())
                self.assertEqual(out["report"]["error_codes"], [ViolationCode.INVALID_DIMENSIONS.value])
                self.assertEqual(
                    [v["details"]["reason"] for v in out["report"]["violations"]], [UNREPRESENTABLE]
                )

    def test_cli_validate_fixtures_matches_expected_rejection(self) -> None:
        fixtures_dir = self.tmpdir / "fixtures"
        fixtures_dir.mkdir()
        fixture = {
            "fixture_id": "r3_unrepresentable",
            "expected_valid": False,
            "expected_error_codes": [ViolationCode.INVALID_DIMENSIONS.value],
            "problem": _problem(sheet={"width": PROBLEM_TOKEN}),
            "solution": _solution(),
        }
        (fixtures_dir / "r3.json").write_text(
            json.dumps(fixture).replace(json.dumps(PROBLEM_TOKEN), "-0e9999999999999999999999999999"),
            encoding="utf-8",
        )
        buf = io.StringIO()
        with _hostile_ambient(True) as ctx, contextlib.redirect_stdout(buf):
            rc = cli.main(["validate-fixtures", str(fixtures_dir)])
        self.assertEqual(_raised_flags(ctx), [])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(json.loads(buf.getvalue())["all_matched"])


# --- R3-02 -------------------------------------------------------------------------------

_PADS = (
    ("lead_space", lambda s: " " + s),
    ("trail_space", lambda s: s + " "),
    ("both_space", lambda s: " " + s + " "),
    ("lead_tab", lambda s: "\t" + s),
    ("trail_newline", lambda s: s + "\n"),
    ("lead_nbsp", lambda s: " " + s),
)

# Which ID slots each case pads; definition + reference are padded together where both exist.
_ID_TARGETS: dict[str, tuple[str, ...]] = {
    "problem_id": ("problem_id",),
    "solution_id": ("solution_id",),
    "sheet_id_def_and_ref": ("sheet_def", "sheet_ref"),
    "sheet_ref_only": ("sheet_ref",),
    "sheet_def_only": ("sheet_def",),
    "part_id_def_and_ref": ("part_def", "part_ref"),
    "part_ref_only": ("part_ref",),
    "part_def_only": ("part_def",),
    "sheet_instance_id": ("instance",),
    "placement_id": ("placement",),
    "cut_id": ("cut",),
}


_BASE_IDS: dict[str, str] = {
    "problem_id": "prob",
    "solution_id": "sol",
    "sheet_def": "s1",
    "sheet_ref": "s1",
    "part_def": "p1",
    "part_ref": "p1",
    "instance": "i1",
    "placement": "pl_1",
    "cut": "c1",
}


def _id_case(overrides: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Valid baseline (part 400x500 on 1000x500, one explicit vertical cut at 500)."""
    ids = {**_BASE_IDS, **overrides}
    problem = {
        "problem_id": ids["problem_id"],
        "unit": "mm",
        "sheets": [{"sheet_id": ids["sheet_def"], "width": 1000, "height": 500, "quantity": 1}],
        "parts": [
            {"part_id": ids["part_def"], "width": 400, "height": 500, "quantity": 1, "allow_rotation": False}
        ],
    }
    solution = {
        "solution_id": ids["solution_id"],
        "unit": "mm",
        "sheets": [
            {
                "sheet_instance_id": ids["instance"],
                "sheet_id": ids["sheet_ref"],
                "placements": [{"placement_id": ids["placement"], "part_id": ids["part_ref"], "x": 0, "y": 0}],
                "cuts": [{"orientation": "vertical", "position": 500, "cut_id": ids["cut"]}],
            }
        ],
    }
    return problem, solution


def _direct_problem(raw: dict[str, Any]) -> ProblemSpec:
    """Equivalent dataclasses with IDs copied verbatim (no normalization)."""
    return ProblemSpec(
        unit=Unit.MM,
        problem_id=raw["problem_id"],
        sheets=tuple(
            SheetSpec(
                sheet_id=s["sheet_id"],
                width_mm=Decimal(s["width"]),
                height_mm=Decimal(s["height"]),
                quantity=s["quantity"],
            )
            for s in raw["sheets"]
        ),
        parts=tuple(
            PartSpec(
                part_id=p["part_id"],
                width_mm=Decimal(p["width"]),
                height_mm=Decimal(p["height"]),
                quantity=p["quantity"],
                allow_rotation=p["allow_rotation"],
            )
            for p in raw["parts"]
        ),
    )


def _direct_solution(raw: dict[str, Any]) -> SolutionSpec:
    return SolutionSpec(
        unit=Unit.MM,
        solution_id=raw["solution_id"],
        sheets=tuple(
            SheetLayout(
                sheet_instance_id=layout["sheet_instance_id"],
                sheet_id=layout["sheet_id"],
                placements=tuple(
                    Placement(
                        placement_id=pl["placement_id"],
                        part_id=pl["part_id"],
                        x_mm=Decimal(pl["x"]),
                        y_mm=Decimal(pl["y"]),
                    )
                    for pl in layout["placements"]
                ),
                cuts=(
                    None
                    if layout.get("cuts") is None
                    else tuple(
                        GuillotineCut(
                            orientation=CutOrientation(c["orientation"]),
                            position_mm=Decimal(c["position"]),
                            cut_id=c.get("cut_id"),
                        )
                        for c in layout["cuts"]
                    )
                ),
            )
            for layout in raw["sheets"]
        ),
    )


def _layout(instance_id: str, sheet_id: str, placement_id: str) -> dict[str, Any]:
    return {
        "sheet_instance_id": instance_id,
        "sheet_id": sheet_id,
        "placements": [{"placement_id": placement_id, "part_id": "p1", "x": 0, "y": 0}],
    }


def _two_stock_case(second_sheet_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    problem = {
        "problem_id": "r3_alias",
        "unit": "mm",
        "sheets": [
            {"sheet_id": "s", "width": 1000, "height": 500, "quantity": 1},
            {"sheet_id": second_sheet_id, "width": 1000, "height": 500, "quantity": 1},
        ],
        "parts": [{"part_id": "p1", "width": 1000, "height": 500, "quantity": 2, "allow_rotation": False}],
    }
    solution = {
        "solution_id": "r3_alias_sol",
        "unit": "mm",
        "sheets": [_layout("i1", "s", "a"), _layout("i2", second_sheet_id, "b")],
    }
    return problem, solution


class TestR3_02SingleCanonicalIdPolicy(_ReportAssertions):
    """R3-02: parser and direct API share one identity policy, including references."""

    def _both(self, problem: dict[str, Any], solution: dict[str, Any]) -> tuple[Any, Any]:
        return (
            validate_payload(problem, solution),
            validate_solution(_direct_problem(problem), _direct_solution(solution)),
        )

    def test_reviewer_reproduction_aliased_stock_rejected_in_both_ports(self) -> None:
        rep_payload, rep_direct = self._both(*_two_stock_case(" s "))
        self.assert_only(rep_payload, ViolationCode.INVALID_CONTRACT)
        self.assert_only(rep_direct, ViolationCode.INVALID_CONTRACT)
        self.assert_empty_metrics(rep_payload)
        self.assert_empty_metrics(rep_direct)
        self.assertEqual(rep_payload.violations[0].details["reason"], "NON_CANONICAL_ID")
        self.assertEqual(
            [v.code for v in validate_problem_spec(_direct_problem(_two_stock_case(" s ")[0]))],
            [ViolationCode.INVALID_CONTRACT],
        )

        # Control: two genuinely distinct canonical stock IDs are valid in both ports.
        ok_payload, ok_direct = self._both(*_two_stock_case("s2"))
        self.assertTrue(ok_payload.is_valid, ok_payload.to_dict())
        self.assertTrue(ok_direct.is_valid, ok_direct.to_dict())
        self.assertEqual(ok_payload.to_dict(), ok_direct.to_dict())

    def test_canonical_baseline_valid_and_identical_across_ports(self) -> None:
        rep_payload, rep_direct = self._both(*_id_case({}))
        self.assertTrue(rep_payload.is_valid, rep_payload.to_dict())
        self.assertTrue(rep_direct.is_valid, rep_direct.to_dict())
        self.assertEqual(rep_payload.to_dict(), rep_direct.to_dict())
        self.assertEqual(rep_payload.metrics.guillotine_stages_by_sheet, {"i1": 1})

    def test_non_canonical_ids_rejected_identically_in_both_ports(self) -> None:
        for target, slots in _ID_TARGETS.items():
            code = ViolationCode.INVALID_CUT if target == "cut_id" else ViolationCode.INVALID_CONTRACT
            for pad_label, pad in _PADS:
                with self.subTest(target=target, pad=pad_label):
                    problem, solution = _id_case({slot: pad(_BASE_IDS[slot]) for slot in slots})
                    rep_payload, rep_direct = self._both(problem, solution)
                    self.assert_only(rep_payload, code)
                    self.assert_only(rep_direct, code)
                    self.assertEqual(rep_payload.error_codes, rep_direct.error_codes)
                    self.assertIn("NON_CANONICAL_ID", [v.details.get("reason") for v in rep_payload.violations])

    def test_identity_is_exact_string_equality_in_both_ports(self) -> None:
        # Internal whitespace is part of a canonical ID and preserved verbatim.
        problem, solution = _id_case({"sheet_def": "sheet A", "sheet_ref": "sheet A", "placement": "pl 1"})
        rep_payload, rep_direct = self._both(problem, solution)
        self.assertTrue(rep_payload.is_valid, rep_payload.to_dict())
        self.assertTrue(rep_direct.is_valid, rep_direct.to_dict())
        self.assertEqual(parse_problem(problem).sheets[0].sheet_id, "sheet A")
        self.assertEqual(parse_solution(solution).sheets[0].placements[0].placement_id, "pl 1")

        # Case is significant: "S1" does not resolve to "s1" in either port.
        rep_payload_case, rep_direct_case = self._both(*_id_case({"sheet_ref": "S1"}))
        self.assertIn(ViolationCode.UNKNOWN_SHEET.value, rep_payload_case.error_codes)
        self.assertEqual(rep_payload_case.error_codes, rep_direct_case.error_codes)

        rep_payload_part, rep_direct_part = self._both(*_id_case({"part_ref": "P1"}))
        self.assertIn(ViolationCode.UNKNOWN_PART.value, rep_payload_part.error_codes)
        self.assertEqual(rep_payload_part.error_codes, rep_direct_part.error_codes)

    def test_duplicate_stock_ids_rejected_in_both_ports(self) -> None:
        rep_payload, rep_direct = self._both(*_two_stock_case("s"))
        self.assert_only(rep_payload, ViolationCode.INVALID_CONTRACT)
        self.assert_only(rep_direct, ViolationCode.INVALID_CONTRACT)


if __name__ == "__main__":
    unittest.main()
