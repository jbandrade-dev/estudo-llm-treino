"""Shared helpers for the #16 nesting solvers.

Everything here works on canonical-mm `Decimal` values from the #15 reference
contract (`0.2.0-provisional`).  The reference validator is the only oracle:
no solver in this package accepts a layout that `validate_solution` rejects.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import (
    Clamped,
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from pathlib import Path

_REFERENCE_DIR = Path(__file__).resolve().parents[2] / "reference"
if str(_REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_REFERENCE_DIR))

from nesting_validator import (  # noqa: E402
    PROVISIONAL_CONTRACT_VERSION,
    Grain,
    PartSpec,
    Placement,
    ProblemSpec,
    SheetLayout,
    SheetSpec,
    SolutionSpec,
    Unit,
    ValidationReport,
    canonicalize_decimal,
    validate_solution,
)

ZERO = Decimal("0")


@contextmanager
def solver_context():
    """Private exact context for solver arithmetic (CCP-0001 migration item 5).

    Same shape as the validator's exact context: 120 digits, every rounding
    and range signal trapped, so a solver can never silently round a
    coordinate.  Built fresh on every call; the ambient context is untouched.
    """
    ctx = Context(
        prec=120,
        Emin=-999999,
        Emax=999999,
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
    with localcontext(ctx) as active:
        yield active


@dataclass(frozen=True)
class Orientation:
    rotation_deg: int
    width: Decimal
    height: Decimal


@dataclass(frozen=True)
class Item:
    """One physical copy of a part."""

    part: PartSpec
    copy_index: int

    @property
    def part_id(self) -> str:
        return self.part.part_id

    @property
    def placement_id(self) -> str:
        return f"{self.part.part_id}#{self.copy_index + 1}"

    @property
    def area(self) -> Decimal:
        return canonicalize_decimal(self.part.width_mm) * canonicalize_decimal(self.part.height_mm)


@dataclass
class PlacedRect:
    item: Item
    rotation_deg: int
    x0: Decimal
    y0: Decimal
    x1: Decimal
    y1: Decimal


@dataclass
class SheetState:
    """A sheet instance being filled by a solver."""

    spec: SheetSpec
    placed: list[PlacedRect]

    @property
    def kerf(self) -> Decimal:
        return canonicalize_decimal(self.spec.kerf_mm)


def grain_ok(sheet: SheetSpec, part: PartSpec, rotation_deg: int) -> bool:
    if sheet.grain == Grain.NONE or part.grain == Grain.NONE:
        return True
    eff = part.grain
    if rotation_deg in (90, 270):
        eff = Grain.Y if part.grain == Grain.X else Grain.X
    return eff == sheet.grain


def orientations(part: PartSpec, sheet: SheetSpec) -> list[Orientation]:
    """Distinct orientations of `part` that respect rotation and grain on `sheet`.

    180/270 are dropped: on a rectangle they give the same footprint and the
    same effective grain as 0/90, so they add nothing to the search.
    """
    w = canonicalize_decimal(part.width_mm)
    h = canonicalize_decimal(part.height_mm)
    out: list[Orientation] = []
    angles = (0, 90) if part.allow_rotation else (0,)
    for ang in angles:
        if not grain_ok(sheet, part, ang):
            continue
        ew, eh = (h, w) if ang == 90 else (w, h)
        if any(o.width == ew and o.height == eh for o in out):
            continue
        out.append(Orientation(ang, ew, eh))
    return out


def fitting_orientations(part: PartSpec, sheet: SheetSpec) -> list[Orientation]:
    uw = sheet.usable_width_mm
    uh = sheet.usable_height_mm
    return [o for o in orientations(part, sheet) if o.width <= uw and o.height <= uh]


def expand_items(problem: ProblemSpec) -> list[Item]:
    items: list[Item] = []
    for part in problem.parts:
        for k in range(part.quantity):
            items.append(Item(part, k))
    return items


def stock_limits(problem: ProblemSpec) -> dict[str, int]:
    """Sheet instances available per sheet_id (`quantity=None` = unlimited).

    Unlimited stock is capped at the number of items: no solution can use more
    non-empty sheets than there are items.
    """
    n_items = sum(p.quantity for p in problem.parts)
    return {
        s.sheet_id: (s.quantity if s.quantity is not None else max(n_items, 1))
        for s in problem.sheets
    }


def separated(a: PlacedRect, x0: Decimal, y0: Decimal, x1: Decimal, y1: Decimal, kerf: Decimal) -> bool:
    """Reference kerf rule: max(gap_x, gap_y) >= kerf (and no interior overlap)."""
    gap_x = max(x0 - a.x1, a.x0 - x1)
    gap_y = max(y0 - a.y1, a.y0 - y1)
    return max(gap_x, gap_y) >= kerf


def area_lower_bound_sheets(problem: ProblemSpec) -> int | None:
    """Smallest sheet count whose largest usable areas cover the total part area.

    A *necessary* bound only: reaching it never proves a packing exists.
    Returns None when even the whole stock cannot cover the area (which *is*
    a valid infeasibility proof).
    """
    total = sum((p.area_mm2 * p.quantity for p in problem.parts), ZERO)
    if total <= 0:
        return 0
    limits = stock_limits(problem)
    areas: list[Decimal] = []
    for s in problem.sheets:
        areas.extend([s.usable_area_mm2] * limits[s.sheet_id])
    areas.sort(reverse=True)
    acc = ZERO
    for k, a in enumerate(areas, start=1):
        acc += a
        if acc >= total:
            return k
    return None


def build_solution(states: list[SheetState], solution_id: str) -> SolutionSpec:
    layouts = []
    n = 0
    for st in states:
        if not st.placed:
            continue
        n += 1
        placements = tuple(
            Placement(
                placement_id=r.item.placement_id,
                part_id=r.item.part_id,
                x_mm=canonicalize_decimal(r.x0),
                y_mm=canonicalize_decimal(r.y0),
                rotation_deg=r.rotation_deg,
            )
            for r in sorted(st.placed, key=lambda r: (r.y0, r.x0, r.item.placement_id))
        )
        layouts.append(
            SheetLayout(
                sheet_instance_id=f"S{n}",
                sheet_id=st.spec.sheet_id,
                placements=placements,
                cuts=None,
            )
        )
    return SolutionSpec(unit=Unit.MM, sheets=tuple(layouts), solution_id=solution_id)


def objective(states_or_solution, problem: ProblemSpec) -> tuple[int, Decimal]:
    """Lexicographic objective: (sheets used, gross area of used sheets)."""
    sheet_map = problem.sheet_map()
    if isinstance(states_or_solution, SolutionSpec):
        specs = [sheet_map[l.sheet_id] for l in states_or_solution.sheets if l.placements]
    else:
        specs = [st.spec for st in states_or_solution if st.placed]
    return len(specs), sum((s.gross_area_mm2 for s in specs), ZERO)


def check(problem: ProblemSpec, solution: SolutionSpec) -> ValidationReport:
    return validate_solution(problem, solution)


__all__ = [
    "PROVISIONAL_CONTRACT_VERSION",
    "Item",
    "Orientation",
    "PlacedRect",
    "SheetState",
    "ZERO",
    "area_lower_bound_sheets",
    "build_solution",
    "check",
    "expand_items",
    "fitting_orientations",
    "grain_ok",
    "objective",
    "orientations",
    "separated",
    "solver_context",
    "stock_limits",
]
