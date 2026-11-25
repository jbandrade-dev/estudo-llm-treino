"""Provisional nesting problem/solution contract and exact-Decimal parsers.

This module defines the local provisional contract (0.1.0-provisional) for
Experiment 04 (issue #15). All physical dimensions are canonicalized to
millimeters (`mm`) using exact `decimal.Decimal` arithmetic.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any

PROVISIONAL_CONTRACT_VERSION = "0.1.0-provisional"
PROVISIONAL_FORMAT_STATUS = "PROVISIONAL_LOCAL_ONLY"


class Unit(str, Enum):
    """Supported physical length units."""

    MM = "mm"
    CM = "cm"
    M = "m"
    IN = "in"


UNIT_TO_MM: dict[Unit, Decimal] = {
    Unit.MM: Decimal("1"),
    Unit.CM: Decimal("10"),
    Unit.M: Decimal("1000"),
    Unit.IN: Decimal("25.4"),
}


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


def format_decimal(value: Decimal) -> str:
    """Format a finite Decimal cleanly without scientific notation."""
    if not value.is_finite():
        return str(value)
    if value == 0:
        return "0"
    normalized = value.normalize()
    if normalized == normalized.to_integral_value():
        return str(int(normalized))
    return format(normalized, "f")


def _serialize_detail_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format_decimal(value)
    if isinstance(value, Enum):
        return value.value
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
        return self.trim_mm.left

    @property
    def usable_y0(self) -> Decimal:
        return self.trim_mm.bottom

    @property
    def usable_x1(self) -> Decimal:
        return self.width_mm - self.trim_mm.right

    @property
    def usable_y1(self) -> Decimal:
        return self.height_mm - self.trim_mm.top

    @property
    def usable_width_mm(self) -> Decimal:
        return self.usable_x1 - self.usable_x0

    @property
    def usable_height_mm(self) -> Decimal:
        return self.usable_y1 - self.usable_y0

    @property
    def gross_area_mm2(self) -> Decimal:
        return self.width_mm * self.height_mm

    @property
    def usable_area_mm2(self) -> Decimal:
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
        return self.width_mm * self.height_mm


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


def to_mm(value: Decimal, unit: Unit) -> Decimal:
    """Convert an exact Decimal length from `unit` to canonical mm."""
    return value * UNIT_TO_MM[unit]


def load_json_exact(path: str | Path) -> Any:
    """Load JSON parsing floating-point literals directly as exact Decimal."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text, parse_float=Decimal)


def _parse_unit(raw_unit: Any, context: str, violations: list[Violation]) -> Unit | None:
    if not isinstance(raw_unit, str) or not raw_unit.strip():
        violations.append(
            Violation(
                code=ViolationCode.INVALID_UNIT,
                message=f"{context}: missing or non-string 'unit' field.",
                details={"value": raw_unit},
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
                    f"{context}: unsupported unit {raw_unit!r}. "
                    f"Supported units: {[u.value for u in Unit]}."
                ),
                details={"value": raw_unit},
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
                details={"value": raw_grain},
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
                    f"{context}: unsupported grain {raw_grain!r}. "
                    f"Supported values: {[g.value for g in Grain]}."
                ),
                details={"value": raw_grain},
            )
        )
        return Grain.NONE


def _parse_decimal(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
) -> Decimal | None:
    if isinstance(raw_value, bool) or raw_value is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: expected finite numeric value, got {raw_value!r}.",
            )
        )
        return None
    try:
        if isinstance(raw_value, Decimal):
            val = raw_value
        elif isinstance(raw_value, int):
            val = Decimal(raw_value)
        elif isinstance(raw_value, float):
            if not math.isfinite(raw_value):
                raise InvalidOperation("non-finite float")
            val = Decimal(str(raw_value))
        elif isinstance(raw_value, str):
            stripped = raw_value.strip()
            if not stripped:
                raise InvalidOperation("empty numeric string")
            val = Decimal(stripped)
        else:
            raise InvalidOperation("unsupported type")
    except (InvalidOperation, ValueError):
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: invalid numeric value {raw_value!r}.",
            )
        )
        return None
    if not val.is_finite():
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: non-finite numeric value {raw_value!r}.",
            )
        )
        return None
    return val


def _parse_int(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
    code: ViolationCode = ViolationCode.INVALID_CONTRACT,
) -> int | None:
    if isinstance(raw_value, bool) or raw_value is None:
        violations.append(
            Violation(
                code=code,
                message=f"{field_name}: expected integer, got {raw_value!r}.",
            )
        )
        return None
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, Decimal):
        if raw_value.is_finite() and raw_value == raw_value.to_integral_value():
            return int(raw_value)
    violations.append(
        Violation(
            code=code,
            message=f"{field_name}: expected integer, got {raw_value!r}.",
        )
    )
    return None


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
                message=f"{field_name}: expected boolean, got {raw_value!r}.",
            )
        )
        return default
    return raw_value


def _parse_non_empty_str(
    raw_value: Any,
    field_name: str,
    violations: list[Violation],
) -> str | None:
    if not isinstance(raw_value, str) or not raw_value.strip():
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=f"{field_name}: expected non-empty string, got {raw_value!r}.",
            )
        )
        return None
    return raw_value.strip()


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
        val = _parse_decimal(
            raw_side,
            f"{context}.trim.{side}",
            violations,
            code=ViolationCode.INVALID_DIMENSIONS,
        )
        sides[side] = to_mm(val, unit) if val is not None else Decimal("0")
    return TrimBorders(
        left=sides["left"],
        right=sides["right"],
        top=sides["top"],
        bottom=sides["bottom"],
    )


def parse_problem(raw: Any) -> ProblemSpec:
    """Parse a raw dictionary into a canonical `ProblemSpec` (mm)."""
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
    problem_id = raw.get("problem_id", "unnamed")
    if not isinstance(problem_id, str) or not problem_id.strip():
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message="problem.problem_id: expected non-empty string.",
            )
        )
        problem_id = "unnamed"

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
    if not isinstance(raw_parts, list) or not raw_parts:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message="problem.parts: expected non-empty list of parts.",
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
        sheet_id = _parse_non_empty_str(item.get("sheet_id"), f"{ctx}.sheet_id", violations)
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

        width = _parse_decimal(
            item.get("width"), f"{ctx}.width", violations, code=ViolationCode.INVALID_DIMENSIONS
        )
        height = _parse_decimal(
            item.get("height"), f"{ctx}.height", violations, code=ViolationCode.INVALID_DIMENSIONS
        )
        kerf = _parse_decimal(
            item.get("kerf", Decimal("0")),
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
            )

        quantity: int | None = None
        if "quantity" in item and item["quantity"] is not None:
            quantity = _parse_int(
                item["quantity"],
                f"{ctx}.quantity",
                violations,
                code=ViolationCode.INVALID_DIMENSIONS,
            )

        if sheet_id is not None and width is not None and height is not None and kerf is not None:
            sheets.append(
                SheetSpec(
                    sheet_id=sheet_id,
                    width_mm=to_mm(width, sheet_unit),
                    height_mm=to_mm(height, sheet_unit),
                    grain=grain,
                    kerf_mm=to_mm(kerf, sheet_unit),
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
        part_id = _parse_non_empty_str(item.get("part_id"), f"{ctx}.part_id", violations)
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

        width = _parse_decimal(
            item.get("width"), f"{ctx}.width", violations, code=ViolationCode.INVALID_DIMENSIONS
        )
        height = _parse_decimal(
            item.get("height"), f"{ctx}.height", violations, code=ViolationCode.INVALID_DIMENSIONS
        )
        quantity = _parse_int(
            item.get("quantity", 1),
            f"{ctx}.quantity",
            violations,
            code=ViolationCode.INVALID_DIMENSIONS,
        )
        allow_rotation = _parse_bool(
            item.get("allow_rotation"), f"{ctx}.allow_rotation", True, violations
        )
        grain = _parse_grain(item.get("grain", "none"), ctx, violations)

        if part_id is not None and width is not None and height is not None and quantity is not None:
            parts.append(
                PartSpec(
                    part_id=part_id,
                    width_mm=to_mm(width, part_unit),
                    height_mm=to_mm(height, part_unit),
                    quantity=quantity,
                    allow_rotation=allow_rotation,
                    grain=grain,
                )
            )

    if violations:
        raise ContractValidationError(violations)

    return ProblemSpec(
        unit=unit,
        sheets=tuple(sheets),
        parts=tuple(parts),
        problem_id=problem_id.strip(),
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
                details={"value": raw_ori},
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
                    f"{context}.orientation: unsupported orientation {raw_ori!r}. "
                    "Expected 'vertical' or 'horizontal'."
                ),
                sheet_instance_id=sheet_instance_id,
                details={"value": raw_ori},
            )
        )
        return None

    position = _parse_decimal(
        raw_cut.get("position"),
        f"{context}.position",
        violations,
        code=ViolationCode.INVALID_CUT,
    )
    if position is None:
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
            parsed_c = _parse_decimal(
                c_val,
                f"{context}.panel_box[{c_idx}]",
                violations,
                code=ViolationCode.INVALID_CUT,
            )
            if parsed_c is None:
                return None
            coords.append(to_mm(parsed_c, unit))
        panel_box_mm = (coords[0], coords[1], coords[2], coords[3])

    cut_id = raw_cut.get("cut_id")
    if cut_id is not None and (not isinstance(cut_id, str) or not cut_id.strip()):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CUT,
                message=f"{context}.cut_id: expected non-empty string when provided.",
                sheet_instance_id=sheet_instance_id,
            )
        )
        return None

    return GuillotineCut(
        orientation=orientation,
        position_mm=to_mm(position, unit),
        panel_box_mm=panel_box_mm,
        cut_id=cut_id.strip() if isinstance(cut_id, str) else None,
    )


def parse_solution(raw: Any) -> SolutionSpec:
    """Parse a raw dictionary into a canonical `SolutionSpec` (mm)."""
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
    solution_id = raw.get("solution_id", "unnamed")
    if not isinstance(solution_id, str) or not solution_id.strip():
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message="solution.solution_id: expected non-empty string.",
            )
        )
        solution_id = "unnamed"

    raw_sheets = raw.get("sheets")
    if not isinstance(raw_sheets, list):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message="solution.sheets: expected list of sheet layouts.",
            )
        )
        raw_sheets = []

    if unit is None:
        raise ContractValidationError(violations)

    sheet_layouts: list[SheetLayout] = []
    seen_instance_ids: set[str] = set()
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

        instance_id = _parse_non_empty_str(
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

        sheet_id = _parse_non_empty_str(item.get("sheet_id"), f"{ctx}.sheet_id", violations)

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
            placement_id = _parse_non_empty_str(
                p_item.get("placement_id", f"{instance_id or f'sheet_{s_idx + 1}'}_p{p_idx + 1}"),
                f"{p_ctx}.placement_id",
                violations,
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

            part_id = _parse_non_empty_str(
                p_item.get("part_id"), f"{p_ctx}.part_id", violations
            )
            x_val = _parse_decimal(p_item.get("x"), f"{p_ctx}.x", violations)
            y_val = _parse_decimal(p_item.get("y"), f"{p_ctx}.y", violations)

            rotation_deg: int | None
            if "rotation_deg" in p_item and p_item["rotation_deg"] is not None:
                rotation_deg = _parse_int(
                    p_item["rotation_deg"],
                    f"{p_ctx}.rotation_deg",
                    violations,
                    code=ViolationCode.INVALID_ROTATION_ANGLE,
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
                and x_val is not None
                and y_val is not None
                and rotation_deg is not None
            ):
                placements.append(
                    Placement(
                        placement_id=placement_id,
                        part_id=part_id,
                        x_mm=to_mm(x_val, layout_unit),
                        y_mm=to_mm(y_val, layout_unit),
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
            else:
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

    if violations:
        raise ContractValidationError(violations)

    return SolutionSpec(
        unit=unit,
        sheets=tuple(sheet_layouts),
        solution_id=solution_id.strip(),
    )
