"""Constructive heuristics: shelf first-fit (FFDH) and guillotine free-rectangles.

Both build layouts that are guillotine by construction, with every gap that a
cut will cross being at least the sheet kerf.  They never decide feasibility
on their own: the caller validates each candidate with the #15 validator and
discards any that fail (for instance on a stage limit).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal

from .common import (
    Item,
    PlacedRect,
    SheetState,
    ZERO,
    fitting_orientations,
    stock_limits,
)


class _Deadline(Exception):
    pass


def _sheet_order(problem):
    """New sheets are opened from the largest usable area first (ties: input order)."""
    return sorted(
        enumerate(problem.sheets),
        key=lambda t: (-t[1].usable_area_mm2, t[0]),
    )


def _open_sheet(problem, used: dict[str, int], item: Item, limits):
    for _, spec in _sheet_order(problem):
        if used[spec.sheet_id] >= limits[spec.sheet_id]:
            continue
        if fitting_orientations(item.part, spec):
            used[spec.sheet_id] += 1
            return spec
    return None


# ---------------------------------------------------------------------------
# First-fit decreasing height (shelf, 2-stage guillotine)
# ---------------------------------------------------------------------------


@dataclass
class _Shelf:
    y0: Decimal
    height: Decimal
    x_next: Decimal


def _shelf_key(item: Item):
    w = item.part.width_mm
    h = item.part.height_mm
    if item.part.allow_rotation:
        short, long_ = min(w, h), max(w, h)
    else:
        short, long_ = h, w
    return (-short, -long_, item.part_id, item.copy_index)


def first_fit(problem, items: list[Item], deadline: float | None = None):
    """FFDH: shelves of fixed height; each item goes to the first shelf it fits.

    Orientation: lay the item flat (shorter side as height) when rotation and
    grain allow, otherwise the other allowed orientation.  Returns the sheet
    states, or None if some item cannot be placed with the remaining stock.
    """
    limits = stock_limits(problem)
    used = {s.sheet_id: 0 for s in problem.sheets}
    states: list[SheetState] = []
    shelves: list[list[_Shelf]] = []

    for item in sorted(items, key=_shelf_key):
        if deadline is not None and time.monotonic() > deadline:
            raise _Deadline
        placed = False
        for st, sh_list in zip(states, shelves):
            if _ffdh_place(st, sh_list, item):
                placed = True
                break
        if placed:
            continue
        spec = _open_sheet(problem, used, item, limits)
        if spec is None:
            return None
        st = SheetState(spec, [])
        sh_list: list[_Shelf] = []
        states.append(st)
        shelves.append(sh_list)
        if not _ffdh_place(st, sh_list, item):
            return None
    return states


def _ffdh_orients(item: Item, spec):
    ors = fitting_orientations(item.part, spec)
    # flat first: smaller height preferred
    return sorted(ors, key=lambda o: (o.height, -o.width, o.rotation_deg))


def _ffdh_place(st: SheetState, shelves: list[_Shelf], item: Item) -> bool:
    spec = st.spec
    k = st.kerf
    ux1 = spec.usable_x1
    uy1 = spec.usable_y1
    stages = spec.max_guillotine_stages if spec.guillotine_required else None
    if stages == 0 and st.placed:
        return False
    for o in _ffdh_orients(item, spec):
        for sh in shelves:
            if o.height <= sh.height and sh.x_next + o.width <= ux1:
                if stages == 1 and len(shelves) > 1:
                    continue
                st.placed.append(
                    PlacedRect(item, o.rotation_deg, sh.x_next, sh.y0, sh.x_next + o.width, sh.y0 + o.height)
                )
                sh.x_next = sh.x_next + o.width + k
                return True
    # new shelf
    if stages is not None and stages <= 1 and shelves:
        return False
    for o in _ffdh_orients(item, spec):
        y0 = spec.usable_y0 if not shelves else shelves[-1].y0 + shelves[-1].height + k
        if y0 + o.height <= uy1 and spec.usable_x0 + o.width <= ux1:
            shelves.append(_Shelf(y0, o.height, spec.usable_x0 + o.width + k))
            st.placed.append(
                PlacedRect(item, o.rotation_deg, spec.usable_x0, y0, spec.usable_x0 + o.width, y0 + o.height)
            )
            return True
    return False


# ---------------------------------------------------------------------------
# Guillotine free-rectangle packing (Jylanki-style, kerf-aware)
# ---------------------------------------------------------------------------

SORT_KEYS = {
    "area_desc": lambda it: (-it.area, it.part_id, it.copy_index),
    "long_side_desc": lambda it: (
        -max(it.part.width_mm, it.part.height_mm),
        -min(it.part.width_mm, it.part.height_mm),
        it.part_id,
        it.copy_index,
    ),
    "perimeter_desc": lambda it: (-(it.part.width_mm + it.part.height_mm), it.part_id, it.copy_index),
    "height_desc": lambda it: (-it.part.height_mm, -it.part.width_mm, it.part_id, it.copy_index),
}

SPLIT_RULES = ("shorter_leftover", "longer_leftover", "horizontal", "vertical")


@dataclass
class _Free:
    x0: Decimal
    y0: Decimal
    w: Decimal
    h: Decimal


def guillotine_pack(problem, items: list[Item], sort_key: str, split_rule: str, deadline: float | None = None):
    """Best-short-side-fit into guillotine free rectangles.

    A placed item at the bottom-left of a free rectangle splits it into a right
    and a top remainder, each starting one kerf away from the item, so the
    two cuts that separate it are always edge-to-edge with a full kerf band.
    """
    limits = stock_limits(problem)
    used = {s.sheet_id: 0 for s in problem.sheets}
    states: list[SheetState] = []
    frees: list[list[_Free]] = []

    for item in sorted(items, key=SORT_KEYS[sort_key]):
        if deadline is not None and time.monotonic() > deadline:
            raise _Deadline
        best = None
        for si, (st, fl) in enumerate(zip(states, frees)):
            cand = _best_fit(st, fl, item)
            if cand is not None and (best is None or cand[0] < best[0]):
                best = (cand[0], si, cand[1], cand[2])
        if best is None:
            spec = _open_sheet(problem, used, item, limits)
            if spec is None:
                return None
            st = SheetState(spec, [])
            fl = [_Free(spec.usable_x0, spec.usable_y0, spec.usable_width_mm, spec.usable_height_mm)]
            states.append(st)
            frees.append(fl)
            cand = _best_fit(st, fl, item)
            if cand is None:
                return None
            best = (cand[0], len(states) - 1, cand[1], cand[2])
        _, si, fi, o = best
        _place_split(states[si], frees[si], fi, item, o, split_rule)
    return states


def _best_fit(st: SheetState, fl: list[_Free], item: Item):
    best = None
    for fi, fr in enumerate(fl):
        for o in fitting_orientations(item.part, st.spec):
            if o.width <= fr.w and o.height <= fr.h:
                lw = fr.w - o.width
                lh = fr.h - o.height
                score = (min(lw, lh), max(lw, lh), fi, o.rotation_deg)
                if best is None or score < best[0]:
                    best = (score, fi, o)
    return best


def _place_split(st: SheetState, fl: list[_Free], fi: int, item: Item, o, rule: str):
    fr = fl.pop(fi)
    k = st.kerf
    x0, y0 = fr.x0, fr.y0
    st.placed.append(PlacedRect(item, o.rotation_deg, x0, y0, x0 + o.width, y0 + o.height))
    rw = fr.w - o.width - k  # width right of the item after the kerf band
    th = fr.h - o.height - k  # height above the item after the kerf band
    lw = fr.w - o.width
    lh = fr.h - o.height
    if rule == "shorter_leftover":
        horizontal = lw <= lh
    elif rule == "longer_leftover":
        horizontal = lw > lh
    elif rule == "horizontal":
        horizontal = True
    else:
        horizontal = False
    # horizontal split: full-width top piece, right piece only as tall as the item
    if horizontal:
        right = _Free(x0 + o.width + k, y0, rw, o.height)
        top = _Free(x0, y0 + o.height + k, fr.w, th)
    else:
        right = _Free(x0 + o.width + k, y0, rw, fr.h)
        top = _Free(x0, y0 + o.height + k, o.width, th)
    for piece in (right, top):
        if piece.w > ZERO and piece.h > ZERO:
            fl.append(piece)


__all__ = ["SORT_KEYS", "SPLIT_RULES", "first_fit", "guillotine_pack"]
