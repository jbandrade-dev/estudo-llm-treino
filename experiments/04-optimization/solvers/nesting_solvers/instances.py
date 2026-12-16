"""Seeded synthetic instance generator for the #16 benchmark.

Instances are local, provisional (`0.2.0-provisional`) and synthetic: they
exercise kerf, trim, grain, rotation flags, guillotine stage limits and
multiple stock types.  They are not real cutting jobs.
"""

from __future__ import annotations

import random
from decimal import Decimal

from .api import ProblemSpec  # re-exported reference type
from nesting_validator import Grain, PartSpec, SheetSpec, TrimBorders, Unit

SIZE_CLASSES = {
    "tiny": (3, 6),
    "small": (7, 12),
    "medium": (15, 30),
    "large": (40, 80),
}


def _mm(v) -> Decimal:
    return Decimal(str(v))


def generate_instance(seed: int, size_class: str) -> ProblemSpec:
    """Deterministic instance for (seed, size_class); stdlib `random.Random` only."""
    lo, hi = SIZE_CLASSES[size_class]
    rng = random.Random(f"04B|{size_class}|{seed}")
    n_items_target = rng.randint(lo, hi)

    kerf = _mm(rng.choice([0, 3, 4]))
    trim_v = _mm(rng.choice([0, 5, 10]))
    trim = TrimBorders(trim_v, trim_v, trim_v, trim_v)
    sheet_grain = rng.choice([Grain.NONE, Grain.NONE, Grain.X])
    guill = rng.random() < 0.8
    stages = rng.choice([None, 2, 3, 4]) if guill else None
    if size_class in ("tiny", "small"):
        dims = [(1000, 600), (800, 800)]
    else:
        dims = [(2750, 1830), (2440, 1220)]
    sheets = [
        SheetSpec(
            sheet_id="A",
            width_mm=_mm(dims[0][0]),
            height_mm=_mm(dims[0][1]),
            grain=sheet_grain,
            kerf_mm=kerf,
            trim_mm=trim,
            guillotine_required=guill,
            max_guillotine_stages=stages,
            quantity=None if rng.random() < 0.5 else n_items_target,
        )
    ]
    if rng.random() < 0.35:
        sheets.append(
            SheetSpec(
                sheet_id="B",
                width_mm=_mm(dims[1][0]),
                height_mm=_mm(dims[1][1]),
                grain=sheet_grain,
                kerf_mm=kerf,
                trim_mm=trim,
                guillotine_required=guill,
                max_guillotine_stages=stages,
                quantity=max(1, n_items_target // 3),
            )
        )
    uw = min(s.usable_width_mm for s in sheets)
    uh = min(s.usable_height_mm for s in sheets)
    parts = []
    remaining = n_items_target
    pid = 0
    step = 10 if size_class in ("tiny", "small") else 5
    while remaining > 0:
        pid += 1
        q = min(remaining, rng.choice([1, 1, 1, 2, 2, 3, 4]))
        remaining -= q
        w = _mm(rng.randrange(int(uw) // 8, int(uw) // 2 + 1, step))
        h = _mm(rng.randrange(int(uh) // 8, int(uh) // 2 + 1, step))
        w = max(w, _mm(step))
        h = max(h, _mm(step))
        grain = Grain.NONE
        if sheet_grain != Grain.NONE and rng.random() < 0.4:
            grain = rng.choice([Grain.X, Grain.Y])
        allow_rot = rng.random() < 0.7
        if grain == Grain.Y and not allow_rot:
            grain = Grain.X  # keep the part placeable at 0 degrees
        if grain == Grain.Y and h > uw:
            grain = Grain.NONE
        parts.append(
            PartSpec(
                part_id=f"p{pid:02d}",
                width_mm=w,
                height_mm=h,
                quantity=q,
                allow_rotation=allow_rot,
                grain=grain,
            )
        )
    return ProblemSpec(unit=Unit.MM, sheets=tuple(sheets), parts=tuple(parts),
                       problem_id=f"gen_{size_class}_{seed:03d}")


def generate_suite(seeds_per_class: dict[str, int]) -> list[ProblemSpec]:
    out = []
    for cls, n in seeds_per_class.items():
        for s in range(n):
            out.append(generate_instance(s, cls))
    return out


__all__ = ["SIZE_CLASSES", "generate_instance", "generate_suite"]
