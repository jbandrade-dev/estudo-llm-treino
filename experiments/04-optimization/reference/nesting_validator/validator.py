"""Solver-independent geometric validator for 2D rectangular sheet nesting.

Performs exact `decimal.Decimal` validation of:
- problem & solution contract invariants and physical units
- sheet stock limits and exact part demand counts
- physical sheet bounds (`OUT_OF_BOUNDS`) and trim borders (`BORDER_VIOLATION`)
- discrete orthogonal rotation (`INVALID_ROTATION_ANGLE`, `ROTATION_FORBIDDEN`)
- material grain alignment (`GRAIN_MISMATCH`)
- pairwise strict interior overlap (`OVERLAP`)
- orthogonal kerf clearance (`KERF_VIOLATION`)
- implicit guillotine separability & stage count (`GUILLOTINE_VIOLATION`,
  `GUILLOTINE_STAGE_EXCEEDED`)
- explicit guillotine cut-plan simulation (`INVALID_CUT`,
  `GUILLOTINE_STAGE_EXCEEDED`)

No solver is invoked. Area checks are strictly necessary-only diagnostics and
are never treated as proof of packing feasibility.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .contract import (
    MAX_GUILLOTINE_STAGES,
    MAX_ITEM_QUANTITY,
    MAX_LENGTH_MM,
    MAX_PART_SPECS,
    MAX_SCALE_MM,
    MAX_SHEET_SPECS,
    MAX_SOLUTION_SHEETS,
    MAX_TOTAL_CUTS,
    MAX_TOTAL_PLACEMENTS,
    PROVISIONAL_CONTRACT_VERSION,
    PROVISIONAL_FORMAT_STATUS,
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
    TrimBorders,
    Unit,
    Violation,
    ViolationCode,
    _CANONICAL_ID_DESCRIPTION,
    _int_domain_error,
    _is_canonical_id,
    _safe_detail,
    _safe_repr,
    canonicalize_decimal,
    check_mm_domain,
    exact_geometry_context,
    format_decimal,
    load_json_exact,
    parse_problem,
    parse_solution,
    ratio_metrics_context,
)

VALID_ROTATION_ANGLES = frozenset({0, 90, 180, 270})

Box = tuple[Decimal, Decimal, Decimal, Decimal]


@dataclass(frozen=True)
class _ResolvedPlacement:
    """Placement resolved with effective dimensions and grain in mm."""

    placement: Placement
    part: PartSpec
    x0: Decimal
    y0: Decimal
    x1: Decimal
    y1: Decimal
    effective_grain: Grain


@dataclass(frozen=True)
class LayoutMetrics:
    """Exact area, utilization, waste, and stage metrics in canonical mm."""

    sheets_used: int = 0
    placements_count: int = 0
    total_sheet_area_mm2: Decimal = Decimal("0")
    total_usable_area_mm2: Decimal = Decimal("0")
    total_placed_part_area_mm2: Decimal = Decimal("0")
    gross_waste_area_mm2: Decimal = Decimal("0")
    usable_waste_area_mm2: Decimal = Decimal("0")
    gross_utilization_ratio: Decimal = Decimal("0")
    usable_utilization_ratio: Decimal = Decimal("0")
    gross_waste_ratio: Decimal = Decimal("0")
    usable_waste_ratio: Decimal = Decimal("0")
    guillotine_stages_by_sheet: dict[str, int | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheets_used": self.sheets_used,
            "placements_count": self.placements_count,
            "total_sheet_area_mm2": format_decimal(self.total_sheet_area_mm2),
            "total_usable_area_mm2": format_decimal(self.total_usable_area_mm2),
            "total_placed_part_area_mm2": format_decimal(self.total_placed_part_area_mm2),
            "gross_waste_area_mm2": format_decimal(self.gross_waste_area_mm2),
            "usable_waste_area_mm2": format_decimal(self.usable_waste_area_mm2),
            "gross_utilization_ratio": format_decimal(self.gross_utilization_ratio),
            "usable_utilization_ratio": format_decimal(self.usable_utilization_ratio),
            "gross_waste_ratio": format_decimal(self.gross_waste_ratio),
            "usable_waste_ratio": format_decimal(self.usable_waste_ratio),
            "guillotine_stages_by_sheet": dict(self.guillotine_stages_by_sheet),
        }


@dataclass(frozen=True)
class ValidationReport:
    """Structured result of independent geometric validation."""

    is_valid: bool
    violations: tuple[Violation, ...]
    metrics: LayoutMetrics = field(default_factory=LayoutMetrics)
    contract_version: str = PROVISIONAL_CONTRACT_VERSION
    format_status: str = PROVISIONAL_FORMAT_STATUS

    @property
    def error_codes(self) -> list[str]:
        return sorted({v.code.value for v in self.violations})

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "format_status": self.format_status,
            "is_valid": self.is_valid,
            "error_codes": self.error_codes,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "metrics": self.metrics.to_dict(),
        }


def _effective_dimensions(part: PartSpec, rotation_deg: int) -> tuple[Decimal, Decimal]:
    w = canonicalize_decimal(part.width_mm)
    h = canonicalize_decimal(part.height_mm)
    if rotation_deg in (90, 270):
        return h, w
    return w, h


def _effective_grain(part_grain: Grain, rotation_deg: int) -> Grain:
    if part_grain == Grain.NONE:
        return Grain.NONE
    if rotation_deg in (90, 270):
        return Grain.Y if part_grain == Grain.X else Grain.X
    return part_grain


def _length_domain_details(field_name: str) -> dict[str, Any]:
    return {
        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
        "field": field_name,
        "max_magnitude_mm": MAX_LENGTH_MM,
        "max_fractional_digits_mm": MAX_SCALE_MM,
    }


def _validate_enum_and_flags(
    label: str,
    grain: Any,
    flags: tuple[tuple[str, Any], ...],
    violations: list[Violation],
    part_id: str | None = None,
) -> bool:
    """Reject non-enum grain and non-bool flags on directly constructed dataclasses."""
    ok = True
    if not isinstance(grain, Grain):
        ok = False
        violations.append(
            Violation(
                code=ViolationCode.INVALID_GRAIN,
                message=f"{label} grain must be a Grain enum member, got {_safe_repr(grain)}.",
                part_id=part_id,
            )
        )
    for flag_name, flag_value in flags:
        if not isinstance(flag_value, bool):
            ok = False
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=f"{label} {flag_name} must be a bool, got {_safe_repr(flag_value)}.",
                    part_id=part_id,
                )
            )
    return ok


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (tuple, list))


def _validate_direct_int(
    label: str,
    field_name: str,
    value: Any,
    max_value: int,
    violations: list[Violation],
    part_id: str | None = None,
) -> bool:
    """Reject non-int/bool and out-of-domain ints on direct dataclasses without formatting them."""
    if isinstance(value, bool) or not isinstance(value, int):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_DIMENSIONS,
                message=f"{label} {field_name} must be an integer.",
                part_id=part_id,
            )
        )
        return False
    domain_err = _int_domain_error(value, max_value)
    if domain_err is not None:
        suffix, details = domain_err
        violations.append(
            Violation(
                code=ViolationCode.INVALID_DIMENSIONS,
                message=f"{label} {field_name}: {suffix}.",
                part_id=part_id,
                details={"field": field_name, **details},
            )
        )
        return False
    return True


def _validate_sheet_domain(sheet: SheetSpec, label: str, violations: list[Violation]) -> bool:
    """Validate that every numeric field on a `SheetSpec` lies inside the exact domain."""
    if not isinstance(sheet.trim_mm, TrimBorders):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_DIMENSIONS,
                message=f"{label} trim_mm must be a TrimBorders instance.",
            )
        )
        return False
    ok = _validate_enum_and_flags(
        label,
        sheet.grain,
        (("guillotine_required", sheet.guillotine_required),),
        violations,
    )
    length_fields = (
        ("width_mm", sheet.width_mm),
        ("height_mm", sheet.height_mm),
        ("kerf_mm", sheet.kerf_mm),
        ("trim_mm.left", sheet.trim_mm.left),
        ("trim_mm.right", sheet.trim_mm.right),
        ("trim_mm.top", sheet.trim_mm.top),
        ("trim_mm.bottom", sheet.trim_mm.bottom),
    )
    for field_name, val in length_fields:
        _, err = check_mm_domain(val)
        if err is not None:
            ok = False
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_DIMENSIONS,
                    message=f"{label} {field_name}: {err}.",
                    details=_length_domain_details(f"sheet.{field_name}"),
                )
            )
    if sheet.max_guillotine_stages is not None and not _validate_direct_int(
        label,
        "max_guillotine_stages",
        sheet.max_guillotine_stages,
        MAX_GUILLOTINE_STAGES,
        violations,
    ):
        ok = False
    if sheet.quantity is not None and not _validate_direct_int(
        label, "quantity", sheet.quantity, MAX_ITEM_QUANTITY, violations
    ):
        ok = False
    return ok


def _validate_part_domain(part: PartSpec, label: str, violations: list[Violation]) -> bool:
    """Validate that every numeric field on a `PartSpec` lies inside the exact domain."""
    part_id = part.part_id if _is_canonical_id(part.part_id) else None
    ok = _validate_enum_and_flags(
        label,
        part.grain,
        (("allow_rotation", part.allow_rotation),),
        violations,
        part_id=part_id,
    )
    for field_name, val in (("width_mm", part.width_mm), ("height_mm", part.height_mm)):
        _, err = check_mm_domain(val)
        if err is not None:
            ok = False
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_DIMENSIONS,
                    message=f"{label} {field_name}: {err}.",
                    part_id=part_id,
                    details=_length_domain_details(f"part.{field_name}"),
                )
            )
    if not _validate_direct_int(
        label, "quantity", part.quantity, MAX_ITEM_QUANTITY, violations, part_id=part_id
    ):
        ok = False
    return ok


def validate_problem_spec(problem: ProblemSpec) -> list[Violation]:
    """Validate internal physical and arithmetic-domain invariants of a `ProblemSpec`.

    Direct dataclass input is validated structurally (types, `Unit` member, non-empty
    string IDs) before any set/map insertion or arithmetic, mirroring `parse_problem`.
    """
    with exact_geometry_context():
        violations: list[Violation] = []
        if not isinstance(problem, ProblemSpec):
            return [
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"Problem must be a ProblemSpec instance, got {type(problem).__name__}."
                    ),
                )
            ]
        if not isinstance(problem.unit, Unit):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_UNIT,
                    message=(
                        f"Problem unit must be a Unit member, got {_safe_repr(problem.unit)}. "
                        f"Supported units: {[u.value for u in Unit]}."
                    ),
                    details={"value": _safe_detail(problem.unit)},
                )
            )
        if not _is_canonical_id(problem.problem_id):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=f"Problem problem_id must be a {_CANONICAL_ID_DESCRIPTION}.",
                )
            )
        if not _is_sequence(problem.sheets) or not _is_sequence(problem.parts):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="Problem sheets and parts must be tuples (or lists).",
                )
            )
            return violations

        if not problem.sheets:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="Problem must declare at least one stock sheet.",
                )
            )
        elif len(problem.sheets) > MAX_SHEET_SPECS:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"Problem declares {len(problem.sheets)} sheets, exceeding domain "
                        f"maximum {MAX_SHEET_SPECS}."
                    ),
                    details={
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": "problem.sheets",
                        "count": len(problem.sheets),
                        "max_count": MAX_SHEET_SPECS,
                    },
                )
            )

        if not problem.parts:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="Problem must declare at least one required part.",
                )
            )
        elif len(problem.parts) > MAX_PART_SPECS:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=(
                        f"Problem declares {len(problem.parts)} parts, exceeding domain "
                        f"maximum {MAX_PART_SPECS}."
                    ),
                    details={
                        "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                        "field": "problem.parts",
                        "count": len(problem.parts),
                        "max_count": MAX_PART_SPECS,
                    },
                )
            )

        if len(problem.sheets) <= MAX_SHEET_SPECS:
            seen_sheets: set[str] = set()
            for s_idx, sheet in enumerate(problem.sheets):
                if not isinstance(sheet, SheetSpec):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"problem.sheets[{s_idx}] must be a SheetSpec instance, got "
                                f"{type(sheet).__name__}."
                            ),
                        )
                    )
                    continue
                if not _is_canonical_id(sheet.sheet_id):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"problem.sheets[{s_idx}].sheet_id must be a "
                                f"{_CANONICAL_ID_DESCRIPTION}, "
                                f"got {_safe_repr(sheet.sheet_id)}."
                            ),
                        )
                    )
                    label = f"problem.sheets[{s_idx}]"
                else:
                    if sheet.sheet_id in seen_sheets:
                        violations.append(
                            Violation(
                                code=ViolationCode.INVALID_CONTRACT,
                                message=f"Duplicate sheet_id {sheet.sheet_id!r}.",
                            )
                        )
                    seen_sheets.add(sheet.sheet_id)
                    label = f"Sheet {sheet.sheet_id!r}"
                if not _validate_sheet_domain(sheet, label, violations):
                    continue
                if sheet.width_mm <= 0 or sheet.height_mm <= 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=f"{label} must have positive width and height.",
                            details={"width_mm": sheet.width_mm, "height_mm": sheet.height_mm},
                        )
                    )
                if sheet.kerf_mm < 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=f"{label} kerf must be non-negative.",
                            details={"kerf_mm": sheet.kerf_mm},
                        )
                    )
                trim = sheet.trim_mm
                if trim.left < 0 or trim.right < 0 or trim.top < 0 or trim.bottom < 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=f"{label} trim margins must be non-negative.",
                            details={
                                "left_mm": trim.left,
                                "right_mm": trim.right,
                                "top_mm": trim.top,
                                "bottom_mm": trim.bottom,
                            },
                        )
                    )
                if sheet.usable_width_mm <= 0 or sheet.usable_height_mm <= 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=(
                                f"{label} usable area after trim must be "
                                "strictly positive."
                            ),
                            details={
                                "usable_width_mm": sheet.usable_width_mm,
                                "usable_height_mm": sheet.usable_height_mm,
                            },
                        )
                    )
                if sheet.max_guillotine_stages is not None and sheet.max_guillotine_stages < 1:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=(
                                f"{label} max_guillotine_stages must be >= 1."
                            ),
                            details={"max_guillotine_stages": sheet.max_guillotine_stages},
                        )
                    )
                if sheet.quantity is not None and sheet.quantity < 1:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=(
                                f"{label} quantity must be >= 1 when specified."
                            ),
                            details={"quantity": sheet.quantity},
                        )
                    )

        if len(problem.parts) <= MAX_PART_SPECS:
            seen_parts: set[str] = set()
            for p_idx, part in enumerate(problem.parts):
                if not isinstance(part, PartSpec):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"problem.parts[{p_idx}] must be a PartSpec instance, got "
                                f"{type(part).__name__}."
                            ),
                        )
                    )
                    continue
                if not _is_canonical_id(part.part_id):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"problem.parts[{p_idx}].part_id must be a "
                                f"{_CANONICAL_ID_DESCRIPTION}, "
                                f"got {_safe_repr(part.part_id)}."
                            ),
                        )
                    )
                    label = f"problem.parts[{p_idx}]"
                    part_id: str | None = None
                else:
                    if part.part_id in seen_parts:
                        violations.append(
                            Violation(
                                code=ViolationCode.INVALID_CONTRACT,
                                message=f"Duplicate part_id {part.part_id!r}.",
                            )
                        )
                    seen_parts.add(part.part_id)
                    label = f"Part {part.part_id!r}"
                    part_id = part.part_id
                if not _validate_part_domain(part, label, violations):
                    continue
                if part.width_mm <= 0 or part.height_mm <= 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=f"{label} must have positive width and height.",
                            part_id=part_id,
                            details={"width_mm": part.width_mm, "height_mm": part.height_mm},
                        )
                    )
                if part.quantity < 1:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_DIMENSIONS,
                            message=f"{label} quantity must be >= 1.",
                            part_id=part_id,
                            details={"quantity": part.quantity},
                        )
                    )
        return violations


def check_problem_necessary_conditions(problem: ProblemSpec) -> list[Violation]:
    """Check necessary-only feasibility conditions on a `ProblemSpec`.

    IMPORTANT: Returning an empty list does NOT prove the problem is feasible!
    Geometric packing, kerf spacing, and guillotine constraints can make an
    instance impossible even when total area and single-part checks pass.
    """
    with exact_geometry_context():
        violations = validate_problem_spec(problem)
        if violations:
            return violations

        for part in problem.parts:
            candidate_angles = (0, 90) if part.allow_rotation else (0,)
            can_fit_any_sheet = False
            failure_reasons: set[ViolationCode] = set()
            for sheet in problem.sheets:
                for angle in candidate_angles:
                    eff_w, eff_h = _effective_dimensions(part, angle)
                    eff_grain = _effective_grain(part.grain, angle)
                    grain_ok = (
                        sheet.grain == Grain.NONE
                        or eff_grain == Grain.NONE
                        or eff_grain == sheet.grain
                    )
                    fits_usable = (
                        eff_w <= sheet.usable_width_mm and eff_h <= sheet.usable_height_mm
                    )
                    fits_gross = eff_w <= sheet.width_mm and eff_h <= sheet.height_mm
                    if grain_ok and fits_usable:
                        can_fit_any_sheet = True
                        break
                    if not grain_ok:
                        failure_reasons.add(ViolationCode.GRAIN_MISMATCH)
                    elif fits_gross and not fits_usable:
                        failure_reasons.add(ViolationCode.BORDER_VIOLATION)
                    else:
                        failure_reasons.add(ViolationCode.OUT_OF_BOUNDS)
                if can_fit_any_sheet:
                    break

            if not can_fit_any_sheet:
                if failure_reasons == {ViolationCode.GRAIN_MISMATCH}:
                    code = ViolationCode.GRAIN_MISMATCH
                elif failure_reasons == {ViolationCode.BORDER_VIOLATION}:
                    code = ViolationCode.BORDER_VIOLATION
                elif ViolationCode.GRAIN_MISMATCH in failure_reasons and len(failure_reasons) > 1:
                    code = ViolationCode.GRAIN_MISMATCH
                elif ViolationCode.BORDER_VIOLATION in failure_reasons:
                    code = ViolationCode.BORDER_VIOLATION
                else:
                    code = ViolationCode.OUT_OF_BOUNDS
                violations.append(
                    Violation(
                        code=code,
                        message=(
                            f"Part {part.part_id!r} cannot fit on any available stock sheet "
                            "under trim, rotation, and grain constraints."
                        ),
                        part_id=part.part_id,
                        details={
                            "part_width_mm": part.width_mm,
                            "part_height_mm": part.height_mm,
                            "allow_rotation": part.allow_rotation,
                            "part_grain": part.grain.value,
                        },
                    )
                )

        if all(sheet.quantity is not None for sheet in problem.sheets):
            total_part_area = sum((p.area_mm2 * p.quantity for p in problem.parts), Decimal("0"))
            total_usable_stock_area = sum(
                (s.usable_area_mm2 * (s.quantity or 0) for s in problem.sheets),
                Decimal("0"),
            )
            if total_part_area > total_usable_stock_area:
                violations.append(
                    Violation(
                        code=ViolationCode.SHEET_STOCK_EXCEEDED,
                        message=(
                            "Total required part area exceeds total usable area of available stock "
                            "(necessary-only area lower bound)."
                        ),
                        details={
                            "total_part_area_mm2": total_part_area,
                            "total_usable_stock_area_mm2": total_usable_stock_area,
                        },
                    )
                )

        return violations


def _split_along_axis(
    group: list[_ResolvedPlacement],
    orientation: CutOrientation,
    kerf_mm: Decimal,
) -> list[list[_ResolvedPlacement]]:
    """Apply all valid maximal parallel cuts of width `kerf_mm` along one axis."""
    if len(group) <= 1:
        return [group]

    if orientation == CutOrientation.VERTICAL:
        ordered = sorted(group, key=lambda rp: (rp.x0, rp.x1, rp.y0, rp.y1))
        components: list[list[_ResolvedPlacement]] = []
        start = 0
        running_max = ordered[0].x1
        for idx in range(1, len(ordered)):
            if ordered[idx].x0 - running_max >= kerf_mm:
                components.append(ordered[start:idx])
                start = idx
                running_max = ordered[idx].x1
            elif ordered[idx].x1 > running_max:
                running_max = ordered[idx].x1
        components.append(ordered[start:])
        return components

    ordered = sorted(group, key=lambda rp: (rp.y0, rp.y1, rp.x0, rp.x1))
    components = []
    start = 0
    running_max = ordered[0].y1
    for idx in range(1, len(ordered)):
        if ordered[idx].y0 - running_max >= kerf_mm:
            components.append(ordered[start:idx])
            start = idx
            running_max = ordered[idx].y1
        elif ordered[idx].y1 > running_max:
            running_max = ordered[idx].y1
    components.append(ordered[start:])
    return components


def _min_stages_starting_with(
    placements: list[_ResolvedPlacement],
    first_orientation: CutOrientation,
    kerf_mm: Decimal,
) -> int | None:
    """Return minimum alternating stages starting with `first_orientation`, or None."""
    if len(placements) <= 1:
        return 0

    groups: list[list[_ResolvedPlacement]] = [placements]
    orientation = first_orientation
    stages = 0

    while True:
        multi_groups = [g for g in groups if len(g) > 1]
        if not multi_groups:
            return stages

        next_groups: list[list[_ResolvedPlacement]] = []
        for g in multi_groups:
            split_result = _split_along_axis(g, orientation, kerf_mm)
            if len(split_result) == 1:
                # Stage 1: first_orientation made no cut; later stages: neither axis can cut `g`.
                return None
            next_groups.extend(split_result)

        stages += 1
        groups = next_groups
        orientation = (
            CutOrientation.HORIZONTAL
            if orientation == CutOrientation.VERTICAL
            else CutOrientation.VERTICAL
        )


def _check_implicit_guillotine(
    resolved: list[_ResolvedPlacement],
    sheet: SheetSpec,
    sheet_instance_id: str,
    violations: list[Violation],
) -> int | None:
    """Verify structural guillotine separability and stage count when cuts are implicit."""
    if len(resolved) <= 1:
        return 0

    kerf_mm = canonicalize_decimal(sheet.kerf_mm)
    stages_v = _min_stages_starting_with(resolved, CutOrientation.VERTICAL, kerf_mm)
    stages_h = _min_stages_starting_with(resolved, CutOrientation.HORIZONTAL, kerf_mm)
    valid_stages = [s for s in (stages_v, stages_h) if s is not None]

    if not valid_stages:
        violations.append(
            Violation(
                code=ViolationCode.GUILLOTINE_VIOLATION,
                message=(
                    f"Sheet {sheet_instance_id!r}: placements cannot be separated by "
                    f"edge-to-edge orthogonal guillotine cuts with kerf {format_decimal(kerf_mm)} mm."
                ),
                sheet_instance_id=sheet_instance_id,
                placement_ids=tuple(rp.placement.placement_id for rp in resolved),
                details={"kerf_mm": kerf_mm},
            )
        )
        return None

    min_stages = min(valid_stages)
    if sheet.max_guillotine_stages is not None and min_stages > sheet.max_guillotine_stages:
        violations.append(
            Violation(
                code=ViolationCode.GUILLOTINE_STAGE_EXCEEDED,
                message=(
                    f"Sheet {sheet_instance_id!r}: layout requires at least {min_stages} "
                    f"guillotine stages, exceeding limit {sheet.max_guillotine_stages}."
                ),
                sheet_instance_id=sheet_instance_id,
                details={
                    "required_stages": min_stages,
                    "max_guillotine_stages": sheet.max_guillotine_stages,
                },
            )
        )
    return min_stages


def _placement_in_box(rp: _ResolvedPlacement, box: Box) -> bool:
    bx0, by0, bx1, by1 = box
    return rp.x0 >= bx0 and rp.x1 <= bx1 and rp.y0 >= by0 and rp.y1 <= by1


def _validate_explicit_cuts(
    cuts: tuple[GuillotineCut, ...],
    resolved: list[_ResolvedPlacement],
    sheet: SheetSpec,
    sheet_instance_id: str,
    violations: list[Violation],
) -> int | None:
    """Simulate and validate an explicit sequence of guillotine cuts."""
    usable_box: Box = (
        sheet.usable_x0,
        sheet.usable_y0,
        sheet.usable_x1,
        sheet.usable_y1,
    )
    # active_panels maps Box -> (stages_used, last_orientation)
    active_panels: dict[Box, tuple[int, CutOrientation | None]] = {usable_box: (0, None)}
    max_stages_observed = 0
    kerf = canonicalize_decimal(sheet.kerf_mm)

    for idx, cut in enumerate(cuts):
        cut_label = cut.cut_id or f"cut_{idx + 1}"
        if not isinstance(cut.orientation, CutOrientation):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=(
                        f"Sheet {sheet_instance_id!r} ({cut_label}): orientation must be a "
                        f"CutOrientation enum member, got {_safe_repr(cut.orientation)}."
                    ),
                    sheet_instance_id=sheet_instance_id,
                    details={"cut_id": cut_label},
                )
            )
            continue
        cut_pos_mm, pos_err = check_mm_domain(cut.position_mm)
        if pos_err is not None or cut_pos_mm is None:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=f"Sheet {sheet_instance_id!r} ({cut_label}): position_mm: {pos_err}.",
                    sheet_instance_id=sheet_instance_id,
                    details={
                        **_length_domain_details("cut.position_mm"),
                        "cut_id": cut_label,
                    },
                )
            )
            continue

        panel_box_mm: Box | None = None
        if cut.panel_box_mm is not None:
            if len(cut.panel_box_mm) != 4:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=(
                            f"Sheet {sheet_instance_id!r} ({cut_label}): panel_box_mm must have "
                            "4 coordinates."
                        ),
                        sheet_instance_id=sheet_instance_id,
                        details={"cut_id": cut_label},
                    )
                )
                continue
            canon_box: list[Decimal] = []
            box_ok = True
            for c_idx, c_val in enumerate(cut.panel_box_mm):
                c_mm, c_err = check_mm_domain(c_val)
                if c_err is not None or c_mm is None:
                    box_ok = False
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CUT,
                            message=(
                                f"Sheet {sheet_instance_id!r} ({cut_label}): "
                                f"panel_box_mm[{c_idx}]: {c_err}."
                            ),
                            sheet_instance_id=sheet_instance_id,
                            details={
                                **_length_domain_details(f"cut.panel_box_mm[{c_idx}]"),
                                "cut_id": cut_label,
                            },
                        )
                    )
                    break
                canon_box.append(c_mm)
            if not box_ok:
                continue
            panel_box_mm = (canon_box[0], canon_box[1], canon_box[2], canon_box[3])

        target_panel: Box | None = None

        if panel_box_mm is not None:
            if panel_box_mm in active_panels:
                target_panel = panel_box_mm
            else:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=(
                            f"Sheet {sheet_instance_id!r} ({cut_label}): target panel_box "
                            "does not match any active sub-panel (possible partial/plunge cut "
                            "or stale panel reference)."
                        ),
                        sheet_instance_id=sheet_instance_id,
                        details={
                            "cut_id": cut_label,
                            "orientation": cut.orientation.value,
                            "position_mm": cut_pos_mm,
                            "panel_box_mm": list(panel_box_mm),
                        },
                    )
                )
                continue
        else:
            matching: list[Box] = []
            for panel in active_panels:
                px0, py0, px1, py1 = panel
                if cut.orientation == CutOrientation.VERTICAL:
                    in_range = (
                        (px0 < cut_pos_mm < px1)
                        if kerf == 0
                        else (px0 <= cut_pos_mm and cut_pos_mm + kerf <= px1)
                    )
                else:
                    in_range = (
                        (py0 < cut_pos_mm < py1)
                        if kerf == 0
                        else (py0 <= cut_pos_mm and cut_pos_mm + kerf <= py1)
                    )
                if in_range:
                    matching.append(panel)
            if len(matching) == 1:
                target_panel = matching[0]
            elif len(matching) == 0:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=(
                            f"Sheet {sheet_instance_id!r} ({cut_label}): cut position "
                            f"{format_decimal(cut_pos_mm)} mm does not lie within any "
                            "active sub-panel."
                        ),
                        sheet_instance_id=sheet_instance_id,
                        details={
                            "cut_id": cut_label,
                            "orientation": cut.orientation.value,
                            "position_mm": cut_pos_mm,
                        },
                    )
                )
                continue
            else:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=(
                            f"Sheet {sheet_instance_id!r} ({cut_label}): ambiguous cut matches "
                            f"{len(matching)} active sub-panels; specify 'panel_box'."
                        ),
                        sheet_instance_id=sheet_instance_id,
                        details={
                            "cut_id": cut_label,
                            "orientation": cut.orientation.value,
                            "position_mm": cut_pos_mm,
                        },
                    )
                )
                continue

        px0, py0, px1, py1 = target_panel
        cut_start = cut_pos_mm
        cut_end = cut_pos_mm + kerf

        if cut.orientation == CutOrientation.VERTICAL:
            valid_span = (
                (px0 < cut_start < px1)
                if kerf == 0
                else (px0 <= cut_start and cut_end <= px1)
            )
        else:
            valid_span = (
                (py0 < cut_start < py1)
                if kerf == 0
                else (py0 <= cut_start and cut_end <= py1)
            )

        if not valid_span:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=(
                        f"Sheet {sheet_instance_id!r} ({cut_label}): cut band "
                        f"[{format_decimal(cut_start)}, {format_decimal(cut_end)}] mm "
                        "lies outside or is degenerate for target sub-panel."
                    ),
                    sheet_instance_id=sheet_instance_id,
                    details={
                        "cut_id": cut_label,
                        "orientation": cut.orientation.value,
                        "cut_start_mm": cut_start,
                        "cut_end_mm": cut_end,
                        "panel_box_mm": list(target_panel),
                    },
                )
            )
            continue

        panel_placements = [rp for rp in resolved if _placement_in_box(rp, target_panel)]
        sliced: list[_ResolvedPlacement] = []
        for rp in panel_placements:
            if cut.orientation == CutOrientation.VERTICAL:
                if rp.x0 < cut_end and rp.x1 > cut_start:
                    sliced.append(rp)
            else:
                if rp.y0 < cut_end and rp.y1 > cut_start:
                    sliced.append(rp)

        if sliced:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=(
                        f"Sheet {sheet_instance_id!r} ({cut_label}): cut band "
                        f"[{format_decimal(cut_start)}, {format_decimal(cut_end)}] mm "
                        "intersects placed part(s)."
                    ),
                    sheet_instance_id=sheet_instance_id,
                    placement_ids=tuple(rp.placement.placement_id for rp in sliced),
                    details={
                        "cut_id": cut_label,
                        "orientation": cut.orientation.value,
                        "cut_start_mm": cut_start,
                        "cut_end_mm": cut_end,
                    },
                )
            )
            continue

        prev_stages, prev_ori = active_panels.pop(target_panel)
        new_stages = prev_stages + (1 if prev_ori != cut.orientation else 0)
        if new_stages > max_stages_observed:
            max_stages_observed = new_stages

        if cut.orientation == CutOrientation.VERTICAL:
            child_a: Box = (px0, py0, cut_start, py1)
            child_b: Box = (cut_end, py0, px1, py1)
        else:
            child_a = (px0, py0, px1, cut_start)
            child_b = (px0, cut_end, px1, py1)

        for child in (child_a, child_b):
            if child[2] > child[0] and child[3] > child[1]:
                active_panels[child] = (new_stages, cut.orientation)

    if (
        sheet.max_guillotine_stages is not None
        and max_stages_observed > sheet.max_guillotine_stages
    ):
        violations.append(
            Violation(
                code=ViolationCode.GUILLOTINE_STAGE_EXCEEDED,
                message=(
                    f"Sheet {sheet_instance_id!r}: explicit cut plan uses {max_stages_observed} "
                    f"stages, exceeding limit {sheet.max_guillotine_stages}."
                ),
                sheet_instance_id=sheet_instance_id,
                details={
                    "observed_stages": max_stages_observed,
                    "max_guillotine_stages": sheet.max_guillotine_stages,
                },
            )
        )

    # Check that every resulting leaf sub-panel contains at most 1 placement
    for panel in active_panels:
        inside = [rp for rp in resolved if _placement_in_box(rp, panel)]
        if len(inside) > 1:
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=(
                        f"Sheet {sheet_instance_id!r}: explicit cut plan leaves "
                        f"{len(inside)} parts unseparated in a single leaf sub-panel."
                    ),
                    sheet_instance_id=sheet_instance_id,
                    placement_ids=tuple(rp.placement.placement_id for rp in inside),
                    details={"panel_box_mm": list(panel)},
                )
            )

    return max_stages_observed


def _validate_solution_structure(solution: Any) -> list[Violation]:
    """Validate direct `SolutionSpec` types, unit, IDs, and count caps before geometry.

    Mirrors `parse_solution` so the direct API cannot accept what the parser rejects.
    Each phase returns early so later phases may rely on the earlier invariants.
    """
    violations: list[Violation] = []
    if not isinstance(solution, SolutionSpec):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=f"Solution must be a SolutionSpec instance, got {type(solution).__name__}.",
            )
        )
        return violations
    if not isinstance(solution.unit, Unit):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_UNIT,
                message=(
                    f"Solution unit must be a Unit member, got {_safe_repr(solution.unit)}. "
                    f"Supported units: {[u.value for u in Unit]}."
                ),
                details={"value": _safe_detail(solution.unit)},
            )
        )
    if not _is_canonical_id(solution.solution_id):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=f"Solution solution_id must be a {_CANONICAL_ID_DESCRIPTION}.",
            )
        )
    if not _is_sequence(solution.sheets):
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message="Solution sheets must be a tuple (or list) of SheetLayout.",
            )
        )
        return violations
    if violations:
        return violations

    if len(solution.sheets) > MAX_SOLUTION_SHEETS:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=(
                    f"Solution declares {len(solution.sheets)} sheet layouts, exceeding "
                    f"domain maximum {MAX_SOLUTION_SHEETS}."
                ),
                details={
                    "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                    "field": "solution.sheets",
                    "count": len(solution.sheets),
                    "max_count": MAX_SOLUTION_SHEETS,
                },
            )
        )
        return violations

    for s_idx, layout in enumerate(solution.sheets):
        ctx = f"solution.sheets[{s_idx}]"
        if not isinstance(layout, SheetLayout):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=f"{ctx} must be a SheetLayout instance, got {type(layout).__name__}.",
                )
            )
            continue
        if not _is_sequence(layout.placements):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message=f"{ctx}.placements must be a tuple (or list) of Placement.",
                )
            )
        if layout.cuts is not None and not _is_sequence(layout.cuts):
            violations.append(
                Violation(
                    code=ViolationCode.INVALID_CUT,
                    message=f"{ctx}.cuts must be None or a tuple (or list) of GuillotineCut.",
                )
            )
    if violations:
        return violations

    declared_placements = sum(len(layout.placements) for layout in solution.sheets)
    if declared_placements > MAX_TOTAL_PLACEMENTS:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CONTRACT,
                message=(
                    f"Solution declares {declared_placements} placements, exceeding domain "
                    f"maximum {MAX_TOTAL_PLACEMENTS}."
                ),
                details={
                    "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                    "field": "solution.placements",
                    "count": declared_placements,
                    "max_count": MAX_TOTAL_PLACEMENTS,
                },
            )
        )
        return violations

    declared_cuts = sum(
        len(layout.cuts) for layout in solution.sheets if layout.cuts is not None
    )
    if declared_cuts > MAX_TOTAL_CUTS:
        violations.append(
            Violation(
                code=ViolationCode.INVALID_CUT,
                message=(
                    f"Solution declares {declared_cuts} cuts, exceeding domain maximum "
                    f"{MAX_TOTAL_CUTS}."
                ),
                details={
                    "reason": "OUT_OF_ARITHMETIC_DOMAIN",
                    "field": "solution.cuts",
                    "count": declared_cuts,
                    "max_count": MAX_TOTAL_CUTS,
                },
            )
        )
        return violations

    for s_idx, layout in enumerate(solution.sheets):
        ctx = f"solution.sheets[{s_idx}]"
        inst_id = layout.sheet_instance_id if _is_canonical_id(layout.sheet_instance_id) else None
        for attr in ("sheet_instance_id", "sheet_id"):
            value = getattr(layout, attr)
            if not _is_canonical_id(value):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=(
                            f"{ctx}.{attr} must be a {_CANONICAL_ID_DESCRIPTION}, "
                            f"got {_safe_repr(value)}."
                        ),
                        sheet_instance_id=inst_id,
                    )
                )
        for p_idx, placement in enumerate(layout.placements):
            p_ctx = f"{ctx}.placements[{p_idx}]"
            if not isinstance(placement, Placement):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=(
                            f"{p_ctx} must be a Placement instance, got "
                            f"{type(placement).__name__}."
                        ),
                        sheet_instance_id=inst_id,
                    )
                )
                continue
            for attr in ("placement_id", "part_id"):
                value = getattr(placement, attr)
                if not _is_canonical_id(value):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"{p_ctx}.{attr} must be a {_CANONICAL_ID_DESCRIPTION}, got "
                                f"{_safe_repr(value)}."
                            ),
                            sheet_instance_id=inst_id,
                        )
                    )
        for c_idx, cut in enumerate(layout.cuts or ()):
            c_ctx = f"{ctx}.cuts[{c_idx}]"
            if not isinstance(cut, GuillotineCut):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=f"{c_ctx} must be a GuillotineCut instance, got {type(cut).__name__}.",
                        sheet_instance_id=inst_id,
                    )
                )
                continue
            if cut.cut_id is not None and not _is_canonical_id(cut.cut_id):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=(
                            f"{c_ctx}.cut_id must be None or a {_CANONICAL_ID_DESCRIPTION}, got "
                            f"{_safe_repr(cut.cut_id)}."
                        ),
                        sheet_instance_id=inst_id,
                    )
                )
            if cut.panel_box_mm is not None and not _is_sequence(cut.panel_box_mm):
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CUT,
                        message=f"{c_ctx}.panel_box_mm must be None or a 4-element tuple.",
                        sheet_instance_id=inst_id,
                    )
                )
    return violations


def validate_solution(problem: ProblemSpec, solution: SolutionSpec) -> ValidationReport:
    """Validate a candidate `SolutionSpec` against `ProblemSpec` independently.

    Fails closed: if the problem itself is invalid (contract, physical, or
    arithmetic-domain violations), only those problem violations are reported.
    Demand, stock, geometry, and metrics derived from an invalid instance would
    be spurious secondary diagnostics, so the solution is not evaluated.
    """
    with exact_geometry_context():
        violations: list[Violation] = validate_problem_spec(problem)
        if violations:
            return ValidationReport(is_valid=False, violations=tuple(violations))

        violations = _validate_solution_structure(solution)
        if violations:
            return ValidationReport(is_valid=False, violations=tuple(violations))

        sheet_map = problem.sheet_map()
        part_map = problem.part_map()

        sheet_usage_counts: Counter[str] = Counter()
        placed_part_counts: Counter[str] = Counter()
        seen_sheet_instance_ids: set[str] = set()

        total_sheet_area = Decimal("0")
        total_usable_area = Decimal("0")
        total_placed_area = Decimal("0")
        total_placements = 0
        guillotine_stages_by_sheet: dict[str, int | None] = {}

        for layout in solution.sheets:
            inst_id = layout.sheet_instance_id
            if inst_id in seen_sheet_instance_ids:
                violations.append(
                    Violation(
                        code=ViolationCode.INVALID_CONTRACT,
                        message=f"Duplicate sheet_instance_id {inst_id!r} in solution.",
                        sheet_instance_id=inst_id,
                    )
                )
            seen_sheet_instance_ids.add(inst_id)

            sheet = sheet_map.get(layout.sheet_id)
            if sheet is None:
                violations.append(
                    Violation(
                        code=ViolationCode.UNKNOWN_SHEET,
                        message=(
                            f"Sheet instance {inst_id!r} references unknown sheet_id "
                            f"{layout.sheet_id!r}."
                        ),
                        sheet_instance_id=inst_id,
                    )
                )
                continue

            sheet_usage_counts[sheet.sheet_id] += 1

            sheet_width_mm = canonicalize_decimal(sheet.width_mm)
            sheet_height_mm = canonicalize_decimal(sheet.height_mm)
            sheet_kerf_mm = canonicalize_decimal(sheet.kerf_mm)
            usable_x0 = sheet.usable_x0
            usable_y0 = sheet.usable_y0
            usable_x1 = sheet.usable_x1
            usable_y1 = sheet.usable_y1

            total_sheet_area += sheet.gross_area_mm2
            total_usable_area += sheet.usable_area_mm2

            resolved: list[_ResolvedPlacement] = []
            seen_placement_ids: set[str] = set()
            sheet_has_overlap_or_kerf_error = False

            for placement in layout.placements:
                total_placements += 1
                if placement.placement_id in seen_placement_ids:
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_CONTRACT,
                            message=(
                                f"Sheet {inst_id!r}: duplicate placement_id "
                                f"{placement.placement_id!r}."
                            ),
                            sheet_instance_id=inst_id,
                            placement_ids=(placement.placement_id,),
                        )
                    )
                seen_placement_ids.add(placement.placement_id)

                part = part_map.get(placement.part_id)
                if part is None:
                    violations.append(
                        Violation(
                            code=ViolationCode.UNKNOWN_PART,
                            message=(
                                f"Sheet {inst_id!r}: placement {placement.placement_id!r} "
                                f"references unknown part_id {placement.part_id!r}."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=placement.part_id,
                            placement_ids=(placement.placement_id,),
                        )
                    )
                    continue

                placed_part_counts[part.part_id] += 1
                total_placed_area += part.area_mm2

                if (
                    isinstance(placement.rotation_deg, bool)
                    or not isinstance(placement.rotation_deg, int)
                    or placement.rotation_deg not in VALID_ROTATION_ANGLES
                ):
                    violations.append(
                        Violation(
                            code=ViolationCode.INVALID_ROTATION_ANGLE,
                            message=(
                                f"Sheet {inst_id!r}: placement {placement.placement_id!r} has "
                                f"unsupported rotation_deg={_safe_repr(placement.rotation_deg)}. "
                                "Expected one of 0, 90, 180, 270."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=part.part_id,
                            placement_ids=(placement.placement_id,),
                            details={"rotation_deg": _safe_detail(placement.rotation_deg)},
                        )
                    )
                    continue

                x0, x_err = check_mm_domain(placement.x_mm)
                y0, y_err = check_mm_domain(placement.y_mm)
                if x_err is not None or y_err is not None or x0 is None or y0 is None:
                    if x_err is not None:
                        violations.append(
                            Violation(
                                code=ViolationCode.INVALID_CONTRACT,
                                message=(
                                    f"Sheet {inst_id!r}: placement {placement.placement_id!r} "
                                    f"x_mm: {x_err}."
                                ),
                                sheet_instance_id=inst_id,
                                part_id=part.part_id,
                                placement_ids=(placement.placement_id,),
                                details=_length_domain_details("placement.x_mm"),
                            )
                        )
                    if y_err is not None:
                        violations.append(
                            Violation(
                                code=ViolationCode.INVALID_CONTRACT,
                                message=(
                                    f"Sheet {inst_id!r}: placement {placement.placement_id!r} "
                                    f"y_mm: {y_err}."
                                ),
                                sheet_instance_id=inst_id,
                                part_id=part.part_id,
                                placement_ids=(placement.placement_id,),
                                details=_length_domain_details("placement.y_mm"),
                            )
                        )
                    continue

                if not part.allow_rotation and placement.rotation_deg != 0:
                    violations.append(
                        Violation(
                            code=ViolationCode.ROTATION_FORBIDDEN,
                            message=(
                                f"Sheet {inst_id!r}: part {part.part_id!r} forbids rotation "
                                f"but placement {placement.placement_id!r} uses "
                                f"{placement.rotation_deg} deg."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=part.part_id,
                            placement_ids=(placement.placement_id,),
                            details={"rotation_deg": placement.rotation_deg},
                        )
                    )

                eff_w, eff_h = _effective_dimensions(part, placement.rotation_deg)
                eff_grain = _effective_grain(part.grain, placement.rotation_deg)

                if (
                    sheet.grain != Grain.NONE
                    and eff_grain != Grain.NONE
                    and eff_grain != sheet.grain
                ):
                    violations.append(
                        Violation(
                            code=ViolationCode.GRAIN_MISMATCH,
                            message=(
                                f"Sheet {inst_id!r}: placement {placement.placement_id!r} has "
                                f"effective grain {eff_grain.value!r}, incompatible with sheet "
                                f"grain {sheet.grain.value!r}."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=part.part_id,
                            placement_ids=(placement.placement_id,),
                            details={
                                "part_grain": part.grain.value,
                                "rotation_deg": placement.rotation_deg,
                                "effective_grain": eff_grain.value,
                                "sheet_grain": sheet.grain.value,
                            },
                        )
                    )

                x1 = x0 + eff_w
                y1 = y0 + eff_h

                # Physical sheet bounds vs usable trim borders
                if x0 < 0 or y0 < 0 or x1 > sheet_width_mm or y1 > sheet_height_mm:
                    violations.append(
                        Violation(
                            code=ViolationCode.OUT_OF_BOUNDS,
                            message=(
                                f"Sheet {inst_id!r}: placement {placement.placement_id!r} "
                                f"box [{format_decimal(x0)}, {format_decimal(y0)}, "
                                f"{format_decimal(x1)}, {format_decimal(y1)}] mm exceeds "
                                f"sheet bounds [0, 0, {format_decimal(sheet_width_mm)}, "
                                f"{format_decimal(sheet_height_mm)}] mm."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=part.part_id,
                            placement_ids=(placement.placement_id,),
                            details={
                                "placement_box_mm": [x0, y0, x1, y1],
                                "sheet_box_mm": [
                                    Decimal("0"),
                                    Decimal("0"),
                                    sheet_width_mm,
                                    sheet_height_mm,
                                ],
                            },
                        )
                    )
                elif (
                    x0 < usable_x0
                    or y0 < usable_y0
                    or x1 > usable_x1
                    or y1 > usable_y1
                ):
                    violations.append(
                        Violation(
                            code=ViolationCode.BORDER_VIOLATION,
                            message=(
                                f"Sheet {inst_id!r}: placement {placement.placement_id!r} "
                                f"box [{format_decimal(x0)}, {format_decimal(y0)}, "
                                f"{format_decimal(x1)}, {format_decimal(y1)}] mm violates "
                                f"usable trim borders [{format_decimal(usable_x0)}, "
                                f"{format_decimal(usable_y0)}, "
                                f"{format_decimal(usable_x1)}, "
                                f"{format_decimal(usable_y1)}] mm."
                            ),
                            sheet_instance_id=inst_id,
                            part_id=part.part_id,
                            placement_ids=(placement.placement_id,),
                            details={
                                "placement_box_mm": [x0, y0, x1, y1],
                                "usable_box_mm": [
                                    usable_x0,
                                    usable_y0,
                                    usable_x1,
                                    usable_y1,
                                ],
                            },
                        )
                    )

                resolved.append(
                    _ResolvedPlacement(
                        placement=placement,
                        part=part,
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        effective_grain=eff_grain,
                    )
                )

            # Pairwise overlap & kerf checks
            for i in range(len(resolved)):
                a = resolved[i]
                for j in range(i + 1, len(resolved)):
                    b = resolved[j]
                    ov_x0 = max(a.x0, b.x0)
                    ov_x1 = min(a.x1, b.x1)
                    ov_y0 = max(a.y0, b.y0)
                    ov_y1 = min(a.y1, b.y1)
                    if ov_x0 < ov_x1 and ov_y0 < ov_y1:
                        sheet_has_overlap_or_kerf_error = True
                        ov_area = canonicalize_decimal((ov_x1 - ov_x0) * (ov_y1 - ov_y0))
                        violations.append(
                            Violation(
                                code=ViolationCode.OVERLAP,
                                message=(
                                    f"Sheet {inst_id!r}: placements {a.placement.placement_id!r} "
                                    f"and {b.placement.placement_id!r} overlap by "
                                    f"{format_decimal(ov_area)} mm^2."
                                ),
                                sheet_instance_id=inst_id,
                                placement_ids=(a.placement.placement_id, b.placement.placement_id),
                                details={
                                    "overlap_box_mm": [ov_x0, ov_y0, ov_x1, ov_y1],
                                    "overlap_area_mm2": ov_area,
                                },
                            )
                        )
                        continue

                    if sheet_kerf_mm > 0:
                        gap_x = canonicalize_decimal(max(Decimal("0"), b.x0 - a.x1, a.x0 - b.x1))
                        gap_y = canonicalize_decimal(max(Decimal("0"), b.y0 - a.y1, a.y0 - b.y1))
                        l_inf_gap = max(gap_x, gap_y)
                        if l_inf_gap < sheet_kerf_mm:
                            sheet_has_overlap_or_kerf_error = True
                            violations.append(
                                Violation(
                                    code=ViolationCode.KERF_VIOLATION,
                                    message=(
                                        f"Sheet {inst_id!r}: placements "
                                        f"{a.placement.placement_id!r} and "
                                        f"{b.placement.placement_id!r} have separation "
                                        f"{format_decimal(l_inf_gap)} mm < kerf "
                                        f"{format_decimal(sheet_kerf_mm)} mm."
                                    ),
                                    sheet_instance_id=inst_id,
                                    placement_ids=(
                                        a.placement.placement_id,
                                        b.placement.placement_id,
                                    ),
                                    details={
                                        "gap_x_mm": gap_x,
                                        "gap_y_mm": gap_y,
                                        "l_inf_gap_mm": l_inf_gap,
                                        "kerf_mm": sheet_kerf_mm,
                                    },
                                )
                            )

            # Guillotine / explicit cut validation
            if layout.cuts is not None:
                guillotine_stages_by_sheet[inst_id] = _validate_explicit_cuts(
                    layout.cuts, resolved, sheet, inst_id, violations
                )
            elif sheet.guillotine_required and not sheet_has_overlap_or_kerf_error:
                guillotine_stages_by_sheet[inst_id] = _check_implicit_guillotine(
                    resolved, sheet, inst_id, violations
                )
            else:
                guillotine_stages_by_sheet[inst_id] = None

        # Sheet stock quantity checks
        for sheet in problem.sheets:
            if sheet.quantity is not None:
                used = sheet_usage_counts.get(sheet.sheet_id, 0)
                if used > sheet.quantity:
                    violations.append(
                        Violation(
                            code=ViolationCode.SHEET_STOCK_EXCEEDED,
                            message=(
                                f"Sheet {sheet.sheet_id!r} used {used} time(s), "
                                f"exceeding stock quantity {sheet.quantity}."
                            ),
                            details={
                                "sheet_id": sheet.sheet_id,
                                "used": used,
                                "stock_quantity": sheet.quantity,
                            },
                        )
                    )

        # Part demand reconciliation
        for part in problem.parts:
            placed = placed_part_counts.get(part.part_id, 0)
            if placed < part.quantity:
                violations.append(
                    Violation(
                        code=ViolationCode.MISSING_PART,
                        message=(
                            f"Part {part.part_id!r}: placed {placed}, required {part.quantity}."
                        ),
                        part_id=part.part_id,
                        details={"placed": placed, "required": part.quantity},
                    )
                )
            elif placed > part.quantity:
                violations.append(
                    Violation(
                        code=ViolationCode.EXCESS_PART,
                        message=(
                            f"Part {part.part_id!r}: placed {placed}, required {part.quantity}."
                        ),
                        part_id=part.part_id,
                        details={"placed": placed, "required": part.quantity},
                    )
                )

        # Exact area & waste calculations (zero rounding inside exact_geometry_context)
        total_sheet_area = canonicalize_decimal(total_sheet_area)
        total_usable_area = canonicalize_decimal(total_usable_area)
        total_placed_area = canonicalize_decimal(total_placed_area)
        gross_waste = canonicalize_decimal(total_sheet_area - total_placed_area)
        usable_waste = canonicalize_decimal(total_usable_area - total_placed_area)

        # Separate, isolated rounding policy strictly for ratio division metrics
        with ratio_metrics_context():
            gross_util = (
                canonicalize_decimal(total_placed_area / total_sheet_area)
                if total_sheet_area > 0
                else Decimal("0")
            )
            usable_util = (
                canonicalize_decimal(total_placed_area / total_usable_area)
                if total_usable_area > 0
                else Decimal("0")
            )
            gross_waste_ratio = (
                canonicalize_decimal(Decimal("1") - gross_util)
                if total_sheet_area > 0
                else Decimal("0")
            )
            usable_waste_ratio = (
                canonicalize_decimal(Decimal("1") - usable_util)
                if total_usable_area > 0
                else Decimal("0")
            )

        metrics = LayoutMetrics(
            sheets_used=len(solution.sheets),
            placements_count=total_placements,
            total_sheet_area_mm2=total_sheet_area,
            total_usable_area_mm2=total_usable_area,
            total_placed_part_area_mm2=total_placed_area,
            gross_waste_area_mm2=gross_waste,
            usable_waste_area_mm2=usable_waste,
            gross_utilization_ratio=gross_util,
            usable_utilization_ratio=usable_util,
            gross_waste_ratio=gross_waste_ratio,
            usable_waste_ratio=usable_waste_ratio,
            guillotine_stages_by_sheet=guillotine_stages_by_sheet,
        )

        return ValidationReport(
            is_valid=(len(violations) == 0),
            violations=tuple(violations),
            metrics=metrics,
        )


def validate_payload(problem_raw: Any, solution_raw: Any) -> ValidationReport:
    """Parse raw dicts and validate solution, returning contract errors cleanly.

    The problem is parsed and fully validated (contract, physical, and arithmetic
    domain) before the solution is interpreted. If the problem is invalid, only its
    violations are reported with empty metrics, exactly as `validate_solution` does
    for direct dataclasses (REV15-R2-04).
    """
    try:
        problem = parse_problem(problem_raw)
    except ContractValidationError as err:
        return ValidationReport(is_valid=False, violations=tuple(err.violations))

    problem_violations = validate_problem_spec(problem)
    if problem_violations:
        return ValidationReport(is_valid=False, violations=tuple(problem_violations))

    try:
        solution = parse_solution(solution_raw)
    except ContractValidationError as err:
        return ValidationReport(is_valid=False, violations=tuple(err.violations))

    return validate_solution(problem, solution)


def validate_fixture_dict(fixture: dict[str, Any]) -> ValidationReport:
    """Validate a provisional fixture dictionary containing `problem` and `solution`."""
    if not isinstance(fixture, dict):
        return ValidationReport(
            is_valid=False,
            violations=(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="Fixture must be a JSON object.",
                ),
            ),
        )
    if "problem" not in fixture or "solution" not in fixture:
        return ValidationReport(
            is_valid=False,
            violations=(
                Violation(
                    code=ViolationCode.INVALID_CONTRACT,
                    message="Fixture must contain 'problem' and 'solution' keys.",
                ),
            ),
        )
    return validate_payload(fixture["problem"], fixture["solution"])


def validate_fixture_file(path: str | Path) -> ValidationReport:
    """Load a provisional JSON fixture file with exact Decimal parsing and validate it."""
    raw = load_json_exact(path)
    return validate_fixture_dict(raw)
