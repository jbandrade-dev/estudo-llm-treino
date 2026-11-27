"""Provisional nesting problem/solution contract and exact-Decimal parsers.

This module defines the local provisional contract (0.2.0-provisional) for
Experiment 04 (issue #15). All physical dimensions are canonicalized to
millimeters (`mm`) under an explicit, bounded exact `decimal.Decimal`
arithmetic policy isolated from Python's ambient `decimal.getcontext()`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import (
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    ROUND_HALF_EVEN,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

PROVISIONAL_CONTRACT_VERSION = "0.2.0-provisional"
PROVISIONAL_FORMAT_STATUS = "PROVISIONAL_LOCAL_ONLY"

# Bounded exact arithmetic domain policy (REV15).
# All canonical mm coordinates, dimensions, kerfs, trims, and cut positions must satisfy:
#   |value_mm| <= MAX_LENGTH_MM (10^9 mm = 1,000 km)
#   fractional decimal places in mm <= MAX_SCALE_MM (32, exact multiples of 10^-32 mm)
MAX_LENGTH_MM = Decimal("1000000000")
_NEG_MAX_LENGTH_MM = Decimal("-1000000000")
_MAX_LENGTH_MM_INT = 1_000_000_000
_MAX_RAW_ADJ_EXP = 9  # Every UNIT_TO_MM factor >= 1, so adj_exp > 9 => |val_mm| >= 10^10 > MAX_LENGTH_MM
MAX_SCALE_MM = 32
_MAX_RAW_FRACTIONAL_DIGITS = MAX_SCALE_MM + 3  # Largest unit factor shift is 10^3 (m -> mm)
MAX_NUMERIC_STRING_LENGTH = 512
# REV15-R3-01: a textual numeral is exactly representable only if its stored exponent lies
# within +/-MAX_LITERAL_EXPONENT (mirrors Emax/-Emin of the exact contexts). Zero is not
# exempt: `0e1000000` is rejected rather than silently clamped to 0.
MAX_LITERAL_EXPONENT = 999999

MAX_SHEET_SPECS = 100_000
MAX_PART_SPECS = 100_000
MAX_ITEM_QUANTITY = 1_000_000
MAX_GUILLOTINE_STAGES = 1_000_000
MAX_SOLUTION_SHEETS = 100_000
MAX_TOTAL_PLACEMENTS = 1_000_000
MAX_TOTAL_CUTS = 1_000_000

# Precision sufficiency proof for the exact geometry context (_new_exact_geometry_context):
# 1. Pre-filtered unit conversion (|v| < 10^10, frac <= 35, factor in {1, 10, 1000, 25.4}):
#    <= 45 + 3 = 48 significant digits.
# 2. Canonical mm linear geometry (x + w, width - left - right, gap_x, cut + kerf):
#    |x| <= 3*10^9 (<= 10 integer digits), scale <= 32 => <= 42 significant digits.
# 3. Single-rectangle areas (w * h, usable_w * usable_h, overlap_area):
#    |A| <= 9*10^18 (<= 19 integer digits), scale <= 64 => <= 83 significant digits.
# 4. Aggregate areas (sum of <= MAX_PART_SPECS=10^5 specs * MAX_ITEM_QUANTITY=10^6 * 9*10^18):
#    |sum| <= 9*10^29 (<= 30 integer digits), scale <= 64 => <= 94 significant digits.
# 5. Exponents across all operations stay within [-64, +30] << [-999999, +999999].
# Setting prec=120 provides >= 26 digits of headroom above the 94-digit worst case, and
# trapping Inexact/Rounded/Overflow/Underflow/Subnormal/Clamped forbids silent rounding.
#
# REV15-R2-01: no module-level `Context` object is used as a template. Each
# `exact_geometry_context()` / `ratio_metrics_context()` call builds a fresh private
# `Context` from literal parameters, so mutating or rebinding any public attribute of
# this module (including the documentary constants below) cannot weaken exactness.
EXACT_GEOMETRY_PRECISION = 120  # Documentary mirror of the literal in _new_exact_geometry_context.

# Separate, isolated rounding policy strictly for non-terminating ratio division metrics.
# Never used in geometric predicates or exact mm^2 area/waste calculations.
RATIO_METRICS_PRECISION = 28  # Documentary mirror of the literal in _new_ratio_metrics_context.
RATIO_METRICS_ROUNDING = ROUND_HALF_EVEN


def _new_exact_geometry_context() -> Context:
    return Context(
        prec=120,
        rounding="ROUND_HALF_EVEN",
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[
            InvalidOperation,
            DivisionByZero,
            Overflow,
            Underflow,
            Subnormal,
            Inexact,
            Rounded,
            Clamped,
        ],
    )


def _new_ratio_metrics_context() -> Context:
    return Context(
        prec=28,
        rounding="ROUND_HALF_EVEN",
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[
            InvalidOperation,
            DivisionByZero,
            Overflow,
        ],
    )


def exact_geometry_context():
    """Return an isolated `localcontext` for zero-rounding exact geometry arithmetic.

    The context is freshly constructed on every call; mutating the yielded context only
    affects that `with` block.
    """
    return localcontext(_new_exact_geometry_context())


def ratio_metrics_context():
    """Return an isolated `localcontext` for rounded ratio division metrics only."""
    return localcontext(_new_ratio_metrics_context())


class Unit(str, Enum):
    """Supported physical length units."""

    MM = "mm"
    CM = "cm"
    M = "m"
    IN = "in"


def _unit_to_mm_factor(unit: Any) -> Decimal | None:
    """Exact mm factor for a `Unit` member, or `None` for anything else (incl. plain str).

    Conversion reads these literals directly instead of a mutable module-level table
    (REV15-R2-01); `UNIT_TO_MM` is a read-only documentary view.
    """
    if unit is Unit.MM:
        return Decimal("1")
    if unit is Unit.CM:
        return Decimal("10")
    if unit is Unit.M:
        return Decimal("1000")
    if unit is Unit.IN:
        return Decimal("25.4")
    return None


UNIT_TO_MM: Mapping[Unit, Decimal | None] = MappingProxyType(
    {u: _unit_to_mm_factor(u) for u in Unit}
)


class Grain(str, Enum):
    """Material grain orientation (`veio`).

    - NONE: isotropic / grain-agnostic.
    - X: grain runs along the unrotated width (horizontal axis).
    - Y: grain runs along the unrotated height (vertical axis).
    """

    NONE = "none"
    X = "x"
    Y = "y"


class CutOrientation(str, Enum):
    """Orthogonal guillotine cut orientation."""

    VERTICAL = "vertical"
    HORIZONTAL = "horizontal"


class ViolationCode(str, Enum):
    """Canonical violation codes returned by the independent validator."""

    INVALID_CONTRACT = "INVALID_CONTRACT"
    INVALID_UNIT = "INVALID_UNIT"
    INVALID_DIMENSIONS = "INVALID_DIMENSIONS"
    INVALID_GRAIN = "INVALID_GRAIN"
    UNKNOWN_SHEET = "UNKNOWN_SHEET"
    UNKNOWN_PART = "UNKNOWN_PART"
    SHEET_STOCK_EXCEEDED = "SHEET_STOCK_EXCEEDED"
    MISSING_PART = "MISSING_PART"
    EXCESS_PART = "EXCESS_PART"
    INVALID_ROTATION_ANGLE = "INVALID_ROTATION_ANGLE"
    ROTATION_FORBIDDEN = "ROTATION_FORBIDDEN"
    GRAIN_MISMATCH = "GRAIN_MISMATCH"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    BORDER_VIOLATION = "BORDER_VIOLATION"
    OVERLAP = "OVERLAP"
    KERF_VIOLATION = "KERF_VIOLATION"
    GUILLOTINE_VIOLATION = "GUILLOTINE_VIOLATION"
    GUILLOTINE_STAGE_EXCEEDED = "GUILLOTINE_STAGE_EXCEEDED"
    INVALID_CUT = "INVALID_CUT"


def _inspect_decimal(value: Decimal) -> tuple[Decimal, int, int] | None:
    """Canonicalize a finite Decimal via `as_tuple()` without consulting ambient context.

    Returns `(canonical_decimal, adj_exp, frac_digits)`, or `None` if non-finite.
    For zero, returns `(Decimal("0"), 0, 0)`.
    """
    if not value.is_finite():
        return None
    sign, digits, exp = value.as_tuple()
    n = len(digits)
    first_nz = 0
    while first_nz < n and digits[first_nz] == 0:
        first_nz += 1
    if first_nz == n:
        return Decimal("0"), 0, 0
    last_nz = n - 1
    while last_nz > first_nz and digits[last_nz] == 0:
        last_nz -= 1
    sig_digits = digits[first_nz : last_nz + 1]
    eff_exp = exp + (n - 1 - last_nz)
    adj_exp = eff_exp + len(sig_digits) - 1
    frac_digits = -eff_exp if eff_exp < 0 else 0
    canonical = Decimal((sign, sig_digits, eff_exp))
    return canonical, adj_exp, frac_digits


def canonicalize_decimal(value: Decimal) -> Decimal:
    """Return an exact canonical Decimal (no trailing zeros, -0 -> 0) independent of context."""
    inspected = _inspect_decimal(value)
    if inspected is None:
        return value
    return inspected[0]


def check_mm_domain(value: Any) -> tuple[Decimal | None, str | None]:
    """Validate that `value` is a finite Decimal within the canonical mm domain."""
    if not isinstance(value, Decimal):
        return None, f"expected Decimal, got {type(value).__name__}"
    inspected = _inspect_decimal(value)
    if inspected is None:
        return None, "non-finite numeric value"
    canonical, adj_exp, frac_digits = inspected
    if frac_digits > MAX_SCALE_MM:
        return (
            None,
            f"fractional precision ({frac_digits} digits) exceeds canonical maximum "
            f"{MAX_SCALE_MM} digits in mm",
        )
    if adj_exp > _MAX_RAW_ADJ_EXP:
        return (
            None,
            f"magnitude (10^{adj_exp} mm) exceeds canonical maximum "
            f"{format_decimal(MAX_LENGTH_MM)} mm",
        )
    if canonical > MAX_LENGTH_MM or canonical < _NEG_MAX_LENGTH_MM:
        return (
            None,
            f"magnitude exceeds canonical maximum {format_decimal(MAX_LENGTH_MM)} mm",
        )
    return canonical, None


def format_decimal(value: Decimal) -> str:
    """Format a finite Decimal cleanly without scientific notation or ambient-context rounding."""
    if not value.is_finite():
        return str(value)
    inspected = _inspect_decimal(value)
    if inspected is None:
        return str(value)
    canonical, _adj_exp, _frac_digits = inspected
    sign, digits, exp = canonical.as_tuple()
    if len(digits) == 1 and digits[0] == 0:
        return "0"
    if exp > 1000 or exp < -1000:
        return str(canonical)
    sig = "".join(str(d) for d in digits)
    prefix = "-" if sign else ""
    if exp >= 0:
        return prefix + sig + ("0" * exp)
    shift = -exp
    if len(sig) > shift:
        split = len(sig) - shift
        return prefix + sig[:split] + "." + sig[split:]
    return prefix + "0." + ("0" * (shift - len(sig))) + sig


# Bounded diagnostics (REV15-R2-02): never call str()/repr() on arbitrarily large ints
# (Python's int->str conversion limit raises ValueError) and never embed unbounded raw
# values in messages or serializable details. No global interpreter setting is changed.
_MAX_DIAGNOSTIC_INT_BITS = 64
_MAX_DIAGNOSTIC_REPR_LENGTH = 80

# Integer counts/angles outside |n| <= 10^18 are outside the supported arithmetic domain.
_MAX_INT_MAGNITUDE = 10**18


def _is_small_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value.bit_length() <= _MAX_DIAGNOSTIC_INT_BITS
    )


def _safe_repr(value: Any) -> str:
    """Bounded `repr` for diagnostics that never formats huge ints."""
    if isinstance(value, int) and not isinstance(value, bool) and not _is_small_int(value):
        return f"<int with bit_length {value.bit_length()}>"
    if isinstance(value, str) and len(value) > _MAX_DIAGNOSTIC_REPR_LENGTH:
        value = value[:_MAX_DIAGNOSTIC_REPR_LENGTH]
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001 - diagnostics must never crash validation
        return f"<unrepresentable {type(value).__name__}>"
    if len(text) > _MAX_DIAGNOSTIC_REPR_LENGTH:
        return text[: _MAX_DIAGNOSTIC_REPR_LENGTH - 3] + "..."
    return text


def _safe_detail(value: Any) -> Any:
    """Return `value` if it is a small JSON-safe scalar, else its bounded repr."""
    if value is None or isinstance(value, bool) or _is_small_int(value):
        return value
    if isinstance(value, str) and len(value) <= _MAX_DIAGNOSTIC_REPR_LENGTH:
        return value
    return _safe_repr(value)


def _int_domain_error(value: int, max_magnitude: int) -> tuple[str, dict[str, Any]] | None:
    """Return `(message_suffix, details)` if `|value| > max_magnitude`, without formatting `value`."""
    if -max_magnitude <= value <= max_magnitude:
        return None
    details: dict[str, Any] = {
        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
        "value": _safe_detail(value),
        "bit_length": value.bit_length(),
        "max_value": max_magnitude,
    }
    return (
        f"integer value {_safe_repr(value)} exceeds domain magnitude maximum {max_magnitude}",
        details,
    )


def _serialize_detail_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format_decimal(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, int) and not isinstance(value, bool) and not _is_small_int(value):
        return _safe_repr(value)
    if isinstance(value, (list, tuple)):
        return [_serialize_detail_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_detail_value(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class Violation:
    """A structured geometric or contract violation."""

    code: ViolationCode
    message: str
    sheet_instance_id: str | None = None
    part_id: str | None = None
    placement_ids: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
        }
        if self.sheet_instance_id is not None:
            payload["sheet_instance_id"] = self.sheet_instance_id
        if self.part_id is not None:
            payload["part_id"] = self.part_id
        if self.placement_ids:
            payload["placement_ids"] = list(self.placement_ids)
        if self.details:
            payload["details"] = _serialize_detail_value(self.details)
        return payload


class ContractValidationError(ValueError):
    """Raised when raw problem/solution payloads violate contract structure."""

    def __init__(self, violations: list[Violation]) -> None:
        self.violations = list(violations)
        summary = "; ".join(f"{v.code.value}: {v.message}" for v in self.violations)
        super().__init__(summary)


@dataclass(frozen=True)
class TrimBorders:
    """Non-negative perimeter trim margins (`bordas`) in canonical mm."""

    left: Decimal = Decimal("0")
    right: Decimal = Decimal("0")
    top: Decimal = Decimal("0")
    bottom: Decimal = Decimal("0")


@dataclass(frozen=True)
class SheetSpec:
    """Stock sheet specification in canonical mm."""

    sheet_id: str
    width_mm: Decimal
    height_mm: Decimal
    grain: Grain = Grain.NONE
    kerf_mm: Decimal = Decimal("0")
    trim_mm: TrimBorders = field(default_factory=TrimBorders)
    guillotine_required: bool = True
    max_guillotine_stages: int | None = None
    quantity: int | None = None

    @property
    def usable_x0(self) -> Decimal:
        return canonicalize_decimal(self.trim_mm.left)

    @property
    def usable_y0(self) -> Decimal:
        return canonicalize_decimal(self.trim_mm.bottom)

    @property
    def usable_x1(self) -> Decimal:
        with exact_geometry_context():
            return canonicalize_decimal(self.width_mm) - canonicalize_decimal(self.trim_mm.right)

    @property
    def usable_y1(self) -> Decimal:
        with exact_geometry_context():
            return canonicalize_decimal(self.height_mm) - canonicalize_decimal(self.trim_mm.top)

    @property
    def usable_width_mm(self) -> Decimal:
        with exact_geometry_context():
            return self.usable_x1 - self.usable_x0

    @property
    def usable_height_mm(self) -> Decimal:
        with exact_geometry_context():
            return self.usable_y1 - self.usable_y0

    @property
    def gross_area_mm2(self) -> Decimal:
        with exact_geometry_context():
            return canonicalize_decimal(self.width_mm) * canonicalize_decimal(self.height_mm)

    @property
    def usable_area_mm2(self) -> Decimal:
        with exact_geometry_context():
            return self.usable_width_mm * self.usable_height_mm


@dataclass(frozen=True)
class PartSpec:
    """Required rectangular part specification in canonical mm."""

    part_id: str
    width_mm: Decimal
    height_mm: Decimal
    quantity: int = 1
    allow_rotation: bool = True
    grain: Grain = Grain.NONE

    @property
    def area_mm2(self) -> Decimal:
        with exact_geometry_context():
            return canonicalize_decimal(self.width_mm) * canonicalize_decimal(self.height_mm)


@dataclass(frozen=True)
class ProblemSpec:
    """Complete nesting problem instance."""

    unit: Unit
    sheets: tuple[SheetSpec, ...]
    parts: tuple[PartSpec, ...]
    problem_id: str = "unnamed"

    def sheet_map(self) -> dict[str, SheetSpec]:
        return {sheet.sheet_id: sheet for sheet in self.sheets}

    def part_map(self) -> dict[str, PartSpec]:
        return {part.part_id: part for part in self.parts}


@dataclass(frozen=True)
class Placement:
    """Placement of a single part instance on a sheet in canonical mm."""

    placement_id: str
    part_id: str
    x_mm: Decimal
    y_mm: Decimal
    rotation_deg: int = 0


@dataclass(frozen=True)
class GuillotineCut:
    """Explicit edge-to-edge guillotine cut in canonical mm.

    A cut at `position_mm` removes the blade/kerf strip
    `[position_mm, position_mm + sheet.kerf_mm]`.
    """

    orientation: CutOrientation
    position_mm: Decimal
    panel_box_mm: tuple[Decimal, Decimal, Decimal, Decimal] | None = None
    cut_id: str | None = None


@dataclass(frozen=True)
class SheetLayout:
    """Layout assigned to one physical sheet instance."""

    sheet_instance_id: str
    sheet_id: str
    placements: tuple[Placement, ...]
    cuts: tuple[GuillotineCut, ...] | None = None


@dataclass(frozen=True)
class SolutionSpec:
    """Candidate nesting solution."""

    unit: Unit
    sheets: tuple[SheetLayout, ...]
    solution_id: str = "unnamed"


def _domain_violation_details(field_name: str, unit: Unit | None = None) -> dict[str, Any]:
    details: dict[str, Any] = {
        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
        "field": field_name,
        "max_magnitude_mm": MAX_LENGTH_MM,
        "max_fractional_digits_mm": MAX_SCALE_MM,
    }
    if unit is not None:
        details["unit"] = unit.value
    return details


def _convert_to_mm_checked(value: Decimal, unit: Unit) -> tuple[Decimal | None, str | None]:
    """Convert a Decimal from `unit` to canonical mm with pre- and post-domain checks."""
    factor = _unit_to_mm_factor(unit)
    if factor is None:
        return None, f"unsupported unit {_safe_repr(unit)}; expected a Unit member"
    if not isinstance(value, Decimal):
        return None, f"expected Decimal, got {type(value).__name__}"
    inspected = _inspect_decimal(value)
    if inspected is None:
        return None, "non-finite numeric value"
    canonical, adj_exp, frac_digits = inspected
    if canonical == 0:
        return Decimal("0"), None
    if adj_exp > _MAX_RAW_ADJ_EXP:
        return (
            None,
            f"input magnitude (10^{adj_exp} {unit.value}) exceeds canonical domain maximum "
            f"{format_decimal(MAX_LENGTH_MM)} mm",
        )
    if frac_digits > _MAX_RAW_FRACTIONAL_DIGITS:
        return (
            None,
            f"input fractional precision ({frac_digits} digits in {unit.value}) exceeds "
            f"canonical domain maximum {MAX_SCALE_MM} digits in mm",
        )
    with exact_geometry_context():
        converted = canonical * factor
    return check_mm_domain(converted)


def to_mm(value: Decimal, unit: Unit) -> Decimal:
    """Convert an exact Decimal length from `unit` to canonical mm within the bounded domain.

    Isolated from ambient `decimal.getcontext()`; raises `ContractValidationError`
    (a `ValueError`) with `INVALID_UNIT` if `unit` is not a `Unit` member (plain strings
    included, checked before any value shortcut), or with `INVALID_DIMENSIONS` if `value`
    is non-finite or outside the supported exact domain.
    """
    if not isinstance(unit, Unit):
        raise ContractValidationError(
            [
                Violation(
                    code=ViolationCode.INVALID_UNIT,
                    message=f"to_mm: unsupported unit {_safe_repr(unit)}; expected a Unit member.",
                    details={"value": _safe_detail(unit)},
                )
            ]
        )
    converted, err = _convert_to_mm_checked(value, unit)
    if err is not None or converted is None:
        raise ContractValidationError(
            [
                Violation(
                    code=ViolationCode.INVALID_DIMENSIONS,
                    message=f"to_mm({unit.value}): {err}.",
                    details=_domain_violation_details("to_mm", unit=unit),
                )
            ]
        )
    return converted


@dataclass(frozen=True)
class OversizedNumericLiteral:
    """Placeholder produced by `load_json_exact` for a JSON number token whose text exceeds
    `MAX_NUMERIC_STRING_LENGTH` characters.

    The parsers reject it with the same structured violation as an oversized numeric
    string, so the lexical limit applies uniformly to textual numerals (REV15-R2-05).
    """

    length: int


@dataclass(frozen=True)
class UnrepresentableNumericLiteral:
    """Placeholder produced by `load_json_exact` for a syntactically valid JSON number token
    (within the lexical limit) that is not exactly representable: the decimal library cannot
    construct it, or its stored exponent lies outside +/-`MAX_LITERAL_EXPONENT`.

    The parsers reject it with a structured violation (`UNREPRESENTABLE_NUMERIC_LITERAL`),
    so the loader never raises on numerals and problem-first precedence holds (REV15-R3-01).
    """

    length: int


# Syntax of an exponent numeral; only used to classify a string that failed construction.
_EXPONENT_NUMERAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+")


def _decimal_from_text(text: str) -> Decimal | None:
    """Construct an exact Decimal from numeral text, or `None` if it is malformed or unrepresentable.

    Construction runs in a fresh private context, so ambient traps are never consulted and
    ambient flags are never set (REV15-R3-01). `Decimal(str)` never rounds; the context only
    receives the conversion signal, which is trapped and caught here.
    """
    try:
        with exact_geometry_context():
            value = Decimal(text)
    except DecimalException:
        return None
    if value.is_finite():
        exponent = value.as_tuple().exponent
        if exponent > MAX_LITERAL_EXPONENT or exponent < -MAX_LITERAL_EXPONENT:
            return None
    return value


def _parse_json_float_token(
    token: str,
) -> Decimal | OversizedNumericLiteral | UnrepresentableNumericLiteral:
    if len(token) > MAX_NUMERIC_STRING_LENGTH:
        return OversizedNumericLiteral(length=len(token))
    value = _decimal_from_text(token)
    if value is None:
        return UnrepresentableNumericLiteral(length=len(token))
    return value


def _parse_json_int_token(token: str) -> int | OversizedNumericLiteral:
    # Checked before int(): also keeps long integer tokens away from Python's
    # int-string conversion limit without changing any interpreter setting.
    if len(token) > MAX_NUMERIC_STRING_LENGTH:
        return OversizedNumericLiteral(length=len(token))
    return int(token)


def load_json_exact(path: str | Path) -> Any:
    """Load JSON parsing number tokens exactly (floats as Decimal, integers as int).

    Number tokens longer than `MAX_NUMERIC_STRING_LENGTH` characters become
    `OversizedNumericLiteral` placeholders and exactly unrepresentable float tokens become
    `UnrepresentableNumericLiteral` placeholders, both rejected later as structured
    violations. Only malformed JSON raises; the ambient decimal context is not touched.
    """
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text, parse_float=_parse_json_float_token, parse_int=_parse_json_int_token)


def _literal_length_violation(
    field_name: str,
    length: int,
    code: ViolationCode,
    sheet_instance_id: str | None,
) -> Violation:
    return Violation(
        code=code,
        message=(
            f"{field_name}: numeric literal length ({length}) exceeds "
            f"maximum {MAX_NUMERIC_STRING_LENGTH} characters."
        ),
        sheet_instance_id=sheet_instance_id,
        details={
            **_domain_violation_details(field_name),
            "literal_length": length,
            "max_literal_length": MAX_NUMERIC_STRING_LENGTH,
        },
    )


def _unrepresentable_literal_violation(
    field_name: str,
    length: int,
    code: ViolationCode,
    sheet_instance_id: str | None,
) -> Violation:
    return Violation(
        code=code,
        message=(
            f"{field_name}: numeric literal ({length} characters) is not exactly representable; "
            f"its exponent lies outside +/-{MAX_LITERAL_EXPONENT}."
        ),
        sheet_instance_id=sheet_instance_id,
        details={
            "reason": "UNREPRESENTABLE_NUMERIC_LITERAL",
            "field": field_name,
            "literal_length": length,
            "max_literal_exponent": MAX_LITERAL_EXPONENT,
        },
    )


def _parse_unit(raw_unit: Any, context: str, violations: list[Violation]) -> Unit | None:
    if not isinstance(raw_unit, str) or not raw_unit.strip():
        violations.append(
            Violation(
                code=ViolationCode.INVALID_UNIT,
                message=f"{context}: missing or non-string 'unit' field.",
                details={"value": _safe_detail(raw_unit)},
            )
        )
        return None
    normalized = raw_unit.strip().lower()
    try:
        return Unit(normalized)
    except ValueError:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_UNIT,
                message=(
                    f"{context}: unsupported unit {_safe_repr(raw_unit)}. "
                    f"Supported units: {[u.value for u in Unit]}."
                ),
                details={"value": _safe_detail(raw_unit)},
            )
        )
        return None


def _parse_grain(raw_grain: Any, context: str, violations: list[Violation]) -> Grain:
    if raw_grain is None:
        return Grain.NONE
    if not isinstance(raw_grain, str):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_GRAIN,
                message=f"{context}: 'grain' must be a string.",
                details={"value": _safe_detail(raw_grain)},
            )
        )
        return Grain.NONE
    normalized = raw_grain.strip().lower()
    try:
        return Grain(normalized)
    except ValueError:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_GRAIN,
                message=(
                    f"{context}: unsupported grain {_safe_repr(raw_grain)}. "
                    f"Supported values: {[g.value for g in Grain]}."
                ),
                details={"value": _safe_detail(raw_grain)},
            )
        )
        return Grain.NONE


def _parse_decimal(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
    sheet_instance_id: str | None = None,
) -> Decimal | None:
    if isinstance(raw_value, bool) or raw_value is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: expected finite numeric value, got {raw_value!r}.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None
    if isinstance(raw_value, OversizedNumericLiteral):
        violations.append(
            _literal_length_violation(field_name, raw_value.length, code, sheet_instance_id)
        )
        return None
    if isinstance(raw_value, UnrepresentableNumericLiteral):
        violations.append(
            _unrepresentable_literal_violation(field_name, raw_value.length, code, sheet_instance_id)
        )
        return None
    try:
        if isinstance(raw_value, Decimal):
            val = raw_value
        elif isinstance(raw_value, int):
            if raw_value > _MAX_LENGTH_MM_INT or raw_value < -_MAX_LENGTH_MM_INT:
                violations.append(
                    Violation(
                        code=code,
                        message=(
                            f"{field_name}: integer magnitude exceeds canonical domain maximum "
                            f"{format_decimal(MAX_LENGTH_MM)} mm."
                        ),
                        sheet_instance_id=sheet_instance_id,
                        details=_domain_violation_details(field_name),
                    )
                )
                return None
            val = Decimal(raw_value)
        elif isinstance(raw_value, float):
            if not math.isfinite(raw_value):
                raise InvalidOperation("non-finite float")
            parsed_float = _decimal_from_text(str(raw_value))
            if parsed_float is None:
                raise InvalidOperation("unrepresentable float")
            val = parsed_float
        elif isinstance(raw_value, str):
            stripped = raw_value.strip()
            if not stripped:
                raise InvalidOperation("empty numeric string")
            if len(stripped) > MAX_NUMERIC_STRING_LENGTH:
                violations.append(
                    _literal_length_violation(field_name, len(stripped), code, sheet_instance_id)
                )
                return None
            parsed_text = _decimal_from_text(stripped)
            if parsed_text is None:
                if _EXPONENT_NUMERAL.fullmatch(stripped):
                    # Same structured violation as the equivalent JSON number token.
                    violations.append(
                        _unrepresentable_literal_violation(
                            field_name, len(stripped), code, sheet_instance_id
                        )
                    )
                    return None
                raise InvalidOperation("malformed numeric string")
            val = parsed_text
        else:
            raise InvalidOperation("unsupported type")
    except (ArithmeticError, ValueError):
        # ArithmeticError covers every decimal.DecimalException signal (fail closed, no crash).
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: invalid numeric value {_safe_repr(raw_value)}.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None
    if not val.is_finite():
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: non-finite numeric value {_safe_repr(raw_value)}.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None
    return val


def _parse_length_mm(
    raw_value: Any,
    unit: Unit,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
    sheet_instance_id: str | None = None,
) -> Decimal | None:
    val = _parse_decimal(
        raw_value,
        field_name,
        violations,
        code=code,
        sheet_instance_id=sheet_instance_id,
    )
    if val is None:
        return None
    val_mm, err = _convert_to_mm_checked(val, unit)
    if err is not None or val_mm is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: {err}.",
                sheet_instance_id=sheet_instance_id,
                details=_domain_violation_details(field_name, unit=unit),
            )
        )
        return None
    return val_mm


def _parse_int(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
    max_value: int | None = None,
    sheet_instance_id: str | None = None,
) -> int | None:
    if isinstance(raw_value, bool) or raw_value is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: expected integer, got {raw_value!r}.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None
    if isinstance(raw_value, OversizedNumericLiteral):
        violations.append(
            _literal_length_violation(field_name, raw_value.length, code, sheet_instance_id)
        )
        return None
    if isinstance(raw_value, UnrepresentableNumericLiteral):
        violations.append(
            _unrepresentable_literal_violation(field_name, raw_value.length, code, sheet_instance_id)
        )
        return None
    parsed: int | None = None
    if isinstance(raw_value, int):
        parsed = raw_value
    elif isinstance(raw_value, Decimal):
        inspected = _inspect_decimal(raw_value)
        if inspected is not None:
            canonical, adj_exp, frac_digits = inspected
            if frac_digits == 0:
                if adj_exp > 18:
                    details: dict[str, Any] = {
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": field_name,
                    }
                    if max_value is not None:
                        details["max_value"] = max_value
                    violations.append(
                        Violation(
                            code=code,
                            message=(
                                f"{field_name}: integer magnitude (10^{adj_exp}) exceeds "
                                "supported arithmetic domain."
                            ),
                            sheet_instance_id=sheet_instance_id,
                            details=details,
                        )
                    )
                    return None
                with exact_geometry_context():
                    parsed = int(canonical)
    if parsed is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: expected integer, got {_safe_repr(raw_value)}.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None
    # Magnitude guard by comparison only, before any formatting (REV15-R2-02).
    domain_err = _int_domain_error(parsed, _MAX_INT_MAGNITUDE)
    if domain_err is not None:
        suffix, details = domain_err
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: {suffix}.",
                sheet_instance_id=sheet_instance_id,
                details={"field": field_name, **details},
            )
        )
        return None
    if max_value is not None and parsed > max_value:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: integer value {parsed} exceeds domain maximum {max_value}.",
                sheet_instance_id=sheet_instance_id,
                details={
                    "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                    "field": field_name,
                    "value": parsed,
                    "max_value": max_value,
                },
            )
        )
        return None
    return parsed


def _parse_bool(
    raw_value: Any,
    field_name: str,
    default: bool,
    violations: list[Violation],
) -> bool:
    if raw_value is None:
        return default
    if not isinstance(raw_value, bool):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=f"{field_name}: expected boolean, got {_safe_repr(raw_value)}.",
            )
        )
        return default
    return raw_value


_CANONICAL_ID_DESCRIPTION = "non-empty string without leading/trailing whitespace"


def _is_canonical_id(value: Any) -> bool:
    """Single identifier policy shared by the parsers and the direct API (REV15-R3-02).

    An ID is canonical iff it is a non-empty `str` equal to its own `strip()`. IDs are never
    normalized: identity, duplicate detection, and references compare exact strings, so
    `"s"` and `" s "` can never alias (the latter is rejected at every entry point).
    """
    return isinstance(value, str) and bool(value) and value == value.strip()


def _parse_canonical_id(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
    sheet_instance_id: str | None = None,
) -> str | None:
    if not _is_canonical_id(raw_value):
        violations.append(
            Violation(
                code=code,
                message=(
                    f"{field_name}: expected {_CANONICAL_ID_DESCRIPTION}, "
                    f"got {_safe_repr(raw_value)}."
                ),
                sheet_instance_id=sheet_instance_id,
                details={"reason": "NON_CANONICAL_ID", "field": field_name},
            )
        )
        return None
    return raw_value


def _parse_trim(
    raw_trim: Any,
    unit: Unit,
    context: str,
    violations: list[Violation],
) -> TrimBorders:
    if raw_trim is None:
        return TrimBorders()
    if not isinstance(raw_trim, dict):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=f"{context}.trim: expected object with left/right/top/bottom.",
            )
        )
        return TrimBorders()
    sides: dict[str, Decimal] = {}
    for side in ("left", "right", "top", "bottom"):
        raw_side = raw_trim.get(side, Decimal("0"))
        val_mm = _parse_length_mm(
            raw_side,
            unit,
            f"{context}.trim.{side}",
            violations,
            code=ViolationCode.INVALID_DIMENSIONS,
        )
        sides[side] = val_mm if val_mm is not None else Decimal("0")
    return TrimBorders(
        left=sides["left"],
        right=sides["right"],
        top=sides["top"],
        bottom=sides["bottom"],
    )


def parse_problem(raw: Any) -> ProblemSpec:
    """Parse a raw dictionary into a canonical `ProblemSpec` (mm) in an isolated context."""
    with exact_geometry_context():
        violations: list[Violation] = []
        if not isinstance(raw, dict):
            raise ContractValidationError(
                [
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message="problem: expected JSON object.",
                    )
                ]
            )

        unit = _parse_unit(raw.get("unit"), "problem", violations)
        problem_id = _parse_canonical_id(
            raw.get("problem_id", "unnamed"), "problem.problem_id", violations
        )

        raw_sheets = raw.get("sheets")
        raw_parts = raw.get("parts")
        if not isinstance(raw_sheets, list) or not raw_sheets:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="problem.sheets: expected non-empty list of sheets.",
                )
            )
            raw_sheets = []
        elif len(raw_sheets) > MAX_SHEET_SPECS:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"problem.sheets: count {len(raw_sheets)} exceeds domain maximum "
                        f"{MAX_SHEET_SPECS}."
                    ),
                    details={
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": "problem.sheets",
                        "count": len(raw_sheets),
                        "max_count": MAX_SHEET_SPECS,
                    },
                )
            )
            raw_sheets = []

        if not isinstance(raw_parts, list) or not raw_parts:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="problem.parts: expected non-empty list of parts.",
                )
            )
            raw_parts = []
        elif len(raw_parts) > MAX_PART_SPECS:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"problem.parts: count {len(raw_parts)} exceeds domain maximum "
                        f"{MAX_PART_SPECS}."
                    ),
                    details={
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": "problem.parts",
                        "count": len(raw_parts),
                        "max_count": MAX_PART_SPECS,
                    },
                )
            )
            raw_parts = []

        if unit is None:
            raise ContractValidationError(violations)

        sheets: list[SheetSpec] = []
        seen_sheet_ids: set[str] = set()
        for idx, item in enumerate(raw_sheets):
            ctx = f"problem.sheets[{idx}]"
            if not isinstance(item, dict):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=f"{ctx}: expected object.",
                    )
                )
                continue
            sheet_id = _parse_canonical_id(item.get("sheet_id"), f"{ctx}.sheet_id", violations)
            if sheet_id is not None:
                if sheet_id in seen_sheet_ids:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=f"{ctx}.sheet_id: duplicate sheet_id {sheet_id!r}.",
                        )
                    )
                seen_sheet_ids.add(sheet_id)

            sheet_unit = unit
            if "unit" in item and item["unit"] is not None:
                parsed_su = _parse_unit(item["unit"], ctx, violations)
                if parsed_su is not None:
                    sheet_unit = parsed_su

            width_mm = _parse_length_mm(
                item.get("width"),
                sheet_unit,
                f"{ctx}.width",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )
            height_mm = _parse_length_mm(
                item.get("height"),
                sheet_unit,
                f"{ctx}.height",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )
            kerf_mm = _parse_length_mm(
                item.get("kerf", Decimal("0")),
                sheet_unit,
                f"{ctx}.kerf",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )
            trim = _parse_trim(item.get("trim"), sheet_unit, ctx, violations)
            grain = _parse_grain(item.get("grain", "none"), ctx, violations)
            guillotine_required = _parse_bool(
                item.get("guillotine_required"), f"{ctx}.guillotine_required", True, violations
            )

            max_stages: int | None = None
            if "max_guillotine_stages" in item and item["max_guillotine_stages"] is not None:
                max_stages = _parse_int(
                    item["max_guillotine_stages"],
                    f"{ctx}.max_guillotine_stages",
                    violations,
                    code=ViolationCode.INVALID_DIMENSIONS,
                    max_value=MAX_GUILLOTINE_STAGES,
                )

            quantity: int | None = None
            if "quantity" in item and item["quantity"] is not None:
                quantity = _parse_int(
                    item["quantity"],
                    f"{ctx}.quantity",
                    violations,
                    code=ViolationCode.INVALID_DIMENSIONS,
                    max_value=MAX_ITEM_QUANTITY,
                )

            if (
                sheet_id is not None
                and width_mm is not None
                and height_mm is not None
                and kerf_mm is not None
            ):
                sheets.append(
                    SheetSpec(
                        sheet_id=sheet_id,
                        width_mm=width_mm,
                        height_mm=height_mm,
                        grain=grain,
                        kerf_mm=kerf_mm,
                        trim_mm=trim,
                        guillotine_required=guillotine_required,
                        max_guillotine_stages=max_stages,
                        quantity=quantity,
                    )
                )

        parts: list[PartSpec] = []
        seen_part_ids: set[str] = set()
        for idx, item in enumerate(raw_parts):
            ctx = f"problem.parts[{idx}]"
            if not isinstance(item, dict):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=f"{ctx}: expected object.",
                    )
                )
                continue
            part_id = _parse_canonical_id(item.get("part_id"), f"{ctx}.part_id", violations)
            if part_id is not None:
                if part_id in seen_part_ids:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=f"{ctx}.part_id: duplicate part_id {part_id!r}.",
                        )
                    )
                seen_part_ids.add(part_id)

            part_unit = unit
            if "unit" in item and item["unit"] is not None:
                parsed_pu = _parse_unit(item["unit"], ctx, violations)
                if parsed_pu is not None:
                    part_unit = parsed_pu

            width_mm = _parse_length_mm(
                item.get("width"),
                part_unit,
                f"{ctx}.width",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )
            height_mm = _parse_length_mm(
                item.get("height"),
                part_unit,
                f"{ctx}.height",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )
            quantity = _parse_int(
                item.get("quantity", 1),
                f"{ctx}.quantity",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
                max_value=MAX_ITEM_QUANTITY,
            )
            allow_rotation = _parse_bool(
                item.get("allow_rotation"), f"{ctx}.allow_rotation", True, violations
            )
            grain = _parse_grain(item.get("grain", "none"), ctx, violations)

            if (
                part_id is not None
                and width_mm is not None
                and height_mm is not None
                and quantity is not None
            ):
                parts.append(
                    PartSpec(
                        part_id=part_id,
                        width_mm=width_mm,
                        height_mm=height_mm,
                        quantity=quantity,
                        allow_rotation=allow_rotation,
                        grain=grain,
                    )
                )

        if violations or problem_id is None:
            raise ContractValidationError(violations)

        return ProblemSpec(
            unit=unit,
            sheets=tuple(sheets),
            parts=tuple(parts),
            problem_id=problem_id,
        )


def _parse_cut(
    raw_cut: Any,
    unit: Unit,
    context: str,
    sheet_instance_id: str,
    violations: list[Violation],
) -> GuillotineCut | None:
    if not isinstance(raw_cut, dict):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CUT,
                message=f"{context}: expected cut object.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None

    raw_ori = raw_cut.get("orientation")
    if not isinstance(raw_ori, str):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CUT,
                message=f"{context}.orientation: expected 'vertical' or 'horizontal'.",
                sheet_instance_id=sheet_instance_id,
                details={"value": _safe_detail(raw_ori)},
            )
        )
        return None
    try:
        orientation = CutOrientation(raw_ori.strip().lower())
    except ValueError:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CUT,
                message=(
                    f"{context}.orientation: unsupported orientation {_safe_repr(raw_ori)}. "
                    "Expected 'vertical' or 'horizontal'."
                ),
                sheet_instance_id=sheet_instance_id,
                details={"value": _safe_detail(raw_ori)},
            )
        )
        return None

    position_mm = _parse_length_mm(
        raw_cut.get("position"),
        unit,
        f"{context}.position",
        violations,
        code=ViolationCode.INVALID_CUT,
        sheet_instance_id=sheet_instance_id,
    )
    if position_mm is None:
        return None

    panel_box_mm: tuple[Decimal, Decimal, Decimal, Decimal] | None = None
    if "panel_box" in raw_cut and raw_cut["panel_box"] is not None:
        raw_box = raw_cut["panel_box"]
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=f"{context}.panel_box: expected 4-element list [x0, y0, x1, y1].",
                    sheet_instance_id=sheet_instance_id,
                )
            )
            return None
        coords: list[Decimal] = []
        for c_idx, c_val in enumerate(raw_box):
            parsed_c_mm = _parse_length_mm(
                c_val,
                unit,
                f"{context}.panel_box[{c_idx}]",
                violations,
                code=ViolationCode.INVALID_CUT,
                sheet_instance_id=sheet_instance_id,
            )
            if parsed_c_mm is None:
                return None
            coords.append(parsed_c_mm)
        panel_box_mm = (coords[0], coords[1], coords[2], coords[3])

    cut_id = raw_cut.get("cut_id")
    if cut_id is not None and (
        _parse_canonical_id(
            cut_id,
            f"{context}.cut_id",
            violations,
            code=ViolationCode.INVALID_CUT,
            sheet_instance_id=sheet_instance_id,
        )
        is None
    ):
        return None

    return GuillotineCut(
        orientation=orientation,
        position_mm=position_mm,
        panel_box_mm=panel_box_mm,
        cut_id=cut_id,
    )


def parse_solution(raw: Any) -> SolutionSpec:
    """Parse a raw dictionary into a canonical `SolutionSpec` (mm) in an isolated context."""
    with exact_geometry_context():
        violations: list[Violation] = []
        if not isinstance(raw, dict):
            raise ContractValidationError(
                [
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message="solution: expected JSON object.",
                    )
                ]
            )

        unit = _parse_unit(raw.get("unit"), "solution", violations)
        solution_id = _parse_canonical_id(
            raw.get("solution_id", "unnamed"), "solution.solution_id", violations
        )

        raw_sheets = raw.get("sheets")
        if not isinstance(raw_sheets, list):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="solution.sheets: expected list of sheet layouts.",
                )
            )
            raw_sheets = []
        elif len(raw_sheets) > MAX_SOLUTION_SHEETS:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"solution.sheets: count {len(raw_sheets)} exceeds domain maximum "
                        f"{MAX_SOLUTION_SHEETS}."
                    ),
                    details={
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": "solution.sheets",
                        "count": len(raw_sheets),
                        "max_count": MAX_SOLUTION_SHEETS,
                    },
                )
            )
            raw_sheets = []

        if unit is None:
            raise ContractValidationError(violations)

        sheet_layouts: list[SheetLayout] = []
        seen_instance_ids: set[str] = set()
        total_placements = 0
        total_cuts = 0
        for s_idx, item in enumerate(raw_sheets):
            ctx = f"solution.sheets[{s_idx}]"
            if not isinstance(item, dict):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=f"{ctx}: expected object.",
                    )
                )
                continue

            instance_id = _parse_canonical_id(
                item.get("sheet_instance_id", f"sheet_{s_idx + 1}"),
                f"{ctx}.sheet_instance_id",
                violations,
            )
            if instance_id is not None:
                if instance_id in seen_instance_ids:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=f"{ctx}.sheet_instance_id: duplicate id {instance_id!r}.",
                        )
                    )
                seen_instance_ids.add(instance_id)

            sheet_id = _parse_canonical_id(
                item.get("sheet_id"),
                f"{ctx}.sheet_id",
                violations,
                sheet_instance_id=instance_id,
            )

            layout_unit = unit
            if "unit" in item and item["unit"] is not None:
                parsed_lu = _parse_unit(item["unit"], ctx, violations)
                if parsed_lu is not None:
                    layout_unit = parsed_lu

            raw_placements = item.get("placements")
            if not isinstance(raw_placements, list):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=f"{ctx}.placements: expected list.",
                        sheet_instance_id=instance_id,
                    )
                )
                raw_placements = []
            elif total_placements + len(raw_placements) > MAX_TOTAL_PLACEMENTS:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=(
                            f"{ctx}.placements: total placement count exceeds domain maximum "
                            f"{MAX_TOTAL_PLACEMENTS}."
                        ),
                        sheet_instance_id=instance_id,
                        details={
                            "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                            "field": f"{ctx}.placements",
                            "max_total_placements": MAX_TOTAL_PLACEMENTS,
                        },
                    )
                )
                raw_placements = []
            else:
                total_placements += len(raw_placements)

            placements: list[Placement] = []
            seen_placement_ids: set[str] = set()
            for p_idx, p_item in enumerate(raw_placements):
                p_ctx = f"{ctx}.placements[{p_idx}]"
                if not isinstance(p_item, dict):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=f"{p_ctx}: expected object.",
                            sheet_instance_id=instance_id,
                        )
                    )
                    continue
                placement_id = _parse_canonical_id(
                    p_item.get("placement_id", f"{instance_id or f'sheet_{s_idx + 1}'}_p{p_idx + 1}"),
                    f"{p_ctx}.placement_id",
                    violations,
                    sheet_instance_id=instance_id,
                )
                if placement_id is not None:
                    if placement_id in seen_placement_ids:
                        violations.append(
                            Violation(
                                code=ViolationCode.INVALID_CONTRACT,
                                message=f"{p_ctx}.placement_id: duplicate id {placement_id!r}.",
                                sheet_instance_id=instance_id,
                            )
                        )
                    seen_placement_ids.add(placement_id)

                part_id = _parse_canonical_id(
                    p_item.get("part_id"),
                    f"{p_ctx}.part_id",
                    violations,
                    sheet_instance_id=instance_id,
                )
                x_mm = _parse_length_mm(
                    p_item.get("x"),
                    layout_unit,
                    f"{p_ctx}.x",
                    violations,
                    sheet_instance_id=instance_id,
                )
                y_mm = _parse_length_mm(
                    p_item.get("y"),
                    layout_unit,
                    f"{p_ctx}.y",
                    violations,
                    sheet_instance_id=instance_id,
                )

                rotation_deg: int | None
                if "rotation_deg" in p_item and p_item["rotation_deg"] is not None:
                    rotation_deg = _parse_int(
                        p_item["rotation_deg"],
                        f"{p_ctx}.rotation_deg",
                        violations,
                        code=ViolationCode.INVALID_ROTATION_ANGLE,
                        sheet_instance_id=instance_id,
                    )
                elif "rotated" in p_item and p_item["rotated"] is not None:
                    rotated_flag = _parse_bool(
                        p_item["rotated"], f"{p_ctx}.rotated", False, violations
                    )
                    rotation_deg = 90 if rotated_flag else 0
                else:
                    rotation_deg = 0

                if (
                    placement_id is not None
                    and part_id is not None
                    and x_mm is not None
                    and y_mm is not None
                    and rotation_deg is not None
                ):
                    placements.append(
                        Placement(
                            placement_id=placement_id,
                            part_id=part_id,
                            x_mm=x_mm,
                            y_mm=y_mm,
                            rotation_deg=rotation_deg,
                        )
                    )

            cuts: tuple[GuillotineCut, ...] | None = None
            if "cuts" in item and item["cuts"] is not None:
                raw_cuts = item["cuts"]
                if not isinstance(raw_cuts, list):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CUT,
                            message=f"{ctx}.cuts: expected list of cut objects.",
                            sheet_instance_id=instance_id,
                        )
                    )
                elif total_cuts + len(raw_cuts) > MAX_TOTAL_CUTS:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CUT,
                            message=(
                                f"{ctx}.cuts: total cut count exceeds domain maximum "
                                f"{MAX_TOTAL_CUTS}."
                            ),
                            sheet_instance_id=instance_id,
                            details={
                                "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                                "field": f"{ctx}.cuts",
                                "max_total_cuts": MAX_TOTAL_CUTS,
                            },
                        )
                    )
                else:
                    total_cuts += len(raw_cuts)
                    parsed_cuts: list[GuillotineCut] = []
                    for c_idx, c_item in enumerate(raw_cuts):
                        parsed_cut = _parse_cut(
                            c_item,
                            layout_unit,
                            f"{ctx}.cuts[{c_idx}]",
                            instance_id or f"sheet_{s_idx + 1}",
                            violations,
                        )
                        if parsed_cut is not None:
                            parsed_cuts.append(parsed_cut)
                    cuts = tuple(parsed_cuts)

            if instance_id is not None and sheet_id is not None:
                sheet_layouts.append(
                    SheetLayout(
                        sheet_instance_id=instance_id,
                        sheet_id=sheet_id,
                        placements=tuple(placements),
                        cuts=cuts,
                    )
                )

        if violations or solution_id is None:
            raise ContractValidationError(violations)

        return SolutionSpec(
            unit=unit,
            sheets=tuple(sheet_layouts),
            solution_id=solution_id,
        )
