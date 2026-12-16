"""Small exact solver: complete branch and bound over normal-pattern positions.

Pure Python, CPU only, meant for small instances.  It fills the issue's
"CP-SAT pequeno" role: OR-Tools is not in the hash-locked CI requirements, so
there is no CP-SAT backend in this package (see README, "CP-SAT").

Completeness argument
---------------------
Take any valid layout and push every part left, then down, until it touches
the trim line or sits exactly one kerf away from a part it would otherwise
violate (the reference kerf rule is max(gap_x, gap_y) >= kerf).  The result
is still valid and every x coordinate equals `usable_x0 + sum(w_j + kerf)`
over some subset of *other* parts in some orientation (likewise for y): the
classic normal patterns of Herz / Christofides-Whitlock, shifted by kerf.
For a guillotine layout the same compaction is done inside each sub-panel of
its cut tree, so it stays guillotine with no more stages.  Hence enumerating
only normal-pattern coordinates loses no feasible (or optimal) layout.

The search assigns items (largest first) to open sheets at normal positions,
or opens a new sheet.  Leaves are checked by the #15 validator (which owns
guillotine separability and stage limits).  Pruning:
* lexicographic objective (sheet count, gross area) against the incumbent;
* remaining part area vs free usable area of open sheets plus the largest
  sheets that could still be opened;
* identical copies of a part are placed in increasing (sheet, y, x) order.
"""

from __future__ import annotations

import time
from decimal import Decimal

from .common import (
    Item,
    PlacedRect,
    SheetState,
    ZERO,
    build_solution,
    check,
    fitting_orientations,
    stock_limits,
)

EXACT_MAX_ITEMS = 12


def _split(rects, vertical: bool, kerf: Decimal):
    """Maximal parallel edge-to-edge cuts (kerf wide) along one axis."""
    if vertical:
        ordered = sorted(rects, key=lambda r: (r[0], r[2], r[1], r[3]))
        lo, hi = 0, 2
    else:
        ordered = sorted(rects, key=lambda r: (r[1], r[3], r[0], r[2]))
        lo, hi = 1, 3
    comps = []
    cur = [ordered[0]]
    run = ordered[0][hi]
    for r in ordered[1:]:
        if r[lo] - run >= kerf:
            comps.append(cur)
            cur = [r]
            run = r[hi]
        else:
            cur.append(r)
            if r[hi] > run:
                run = r[hi]
    comps.append(cur)
    return comps


def min_guillotine_stages(rects, kerf: Decimal):
    """Minimum alternating guillotine stages for axis-aligned rects, or None.

    Independent re-implementation used only for *pruning* partial layouts.
    "Exists a cut tree with <= s stages" is monotone under removing parts (a
    tree for a set restricts to any subset), and greedy maximal splitting per
    stage is exact for the stage count, so a partial layout that fails here
    can never be completed into one that passes.  The final verdict on every
    leaf still comes from the #15 validator.
    """
    if len(rects) <= 1:
        return 0
    best = None
    for first_vertical in (True, False):
        groups = [list(rects)]
        vertical = first_vertical
        stages = 0
        ok = True
        while True:
            multi = [g for g in groups if len(g) > 1]
            if not multi:
                break
            nxt = []
            for g in multi:
                parts = _split(g, vertical, kerf)
                if len(parts) == 1:
                    ok = False
                    break
                nxt.extend(parts)
            if not ok:
                break
            stages += 1
            groups = nxt
            vertical = not vertical
        if ok and (best is None or stages < best):
            best = stages
    return best


class SearchTimeout(Exception):
    pass


def _normal_positions(start: Decimal, end: Decimal, kerf: Decimal, lengths: list[list[Decimal]]) -> list[Decimal]:
    """Subset sums start + sum(len + kerf), each item contributing at most one length."""
    pts = {start}
    for opts in lengths:
        new = set(pts)
        for p in pts:
            for ln in opts:
                q = p + ln + kerf
                if q < end:
                    new.add(q)
        pts = new
    return sorted(pts)


class ExactSolver:
    def __init__(self, problem, items: list[Item], deadline: float, incumbent=None, guillotine_pruning: bool = True):
        self.guillotine_pruning = guillotine_pruning
        self.pruned_guillotine = 0
        self.problem = problem
        self.items = sorted(items, key=lambda it: (-it.area, it.part_id, it.copy_index))
        self.deadline = deadline
        self.limits = stock_limits(problem)
        self.best_obj = incumbent[0] if incumbent else None
        self.best_solution = incumbent[1] if incumbent else None
        self.improved = False
        self.nodes = 0
        self.leaves_rejected = 0
        self._positions = {}
        for spec in problem.sheets:
            k = spec.kerf_mm
            xs = _normal_positions(
                spec.usable_x0,
                spec.usable_x1,
                k,
                [sorted({o.width for o in fitting_orientations(it.part, spec)}) for it in self.items],
            )
            ys = _normal_positions(
                spec.usable_y0,
                spec.usable_y1,
                k,
                [sorted({o.height for o in fitting_orientations(it.part, spec)}) for it in self.items],
            )
            self._positions[spec.sheet_id] = (xs, ys)
        self._suffix_area = [ZERO] * (len(self.items) + 1)
        for i in range(len(self.items) - 1, -1, -1):
            self._suffix_area[i] = self._suffix_area[i + 1] + self.items[i].area

    # ------------------------------------------------------------------
    def run(self) -> bool:
        """Return True if the search finished (result is proven)."""
        self._dfs(0, [], {s.sheet_id: 0 for s in self.problem.sheets}, {})
        return True

    def _better(self, obj) -> bool:
        return self.best_obj is None or obj < self.best_obj

    def _dfs(self, i: int, states: list[SheetState], used: dict[str, int], last_pos: dict[str, tuple]):
        self.nodes += 1
        if time.monotonic() > self.deadline:
            raise SearchTimeout
        count = len(states)
        area = sum((st.spec.gross_area_mm2 for st in states), ZERO)
        if not self._better((count, area)) and not (self.best_obj is None):
            return
        if i == len(self.items):
            sol = build_solution(states, "exact")
            rep = check(self.problem, sol)
            if rep.is_valid:
                self.best_obj = (count, area)
                self.best_solution = (sol, rep)
                self.improved = True
            else:
                self.leaves_rejected += 1
            return
        if not self._area_feasible(i, states, used, count, area):
            return
        item = self.items[i]
        prev = last_pos.get(item.part_id) if item.copy_index > 0 else None
        # 1) place on an open sheet
        for si, st in enumerate(states):
            xs, ys = self._positions[st.spec.sheet_id]
            for o in fitting_orientations(item.part, st.spec):
                for y in ys:
                    if y + o.height > st.spec.usable_y1:
                        break
                    for x in xs:
                        if x + o.width > st.spec.usable_x1:
                            break
                        key = (si, y, x)
                        if prev is not None and key <= prev:
                            continue
                        if self._fits(st, x, y, x + o.width, y + o.height):
                            st.placed.append(PlacedRect(item, o.rotation_deg, x, y, x + o.width, y + o.height))
                            if not self._guillotine_ok(st):
                                st.placed.pop()
                                continue
                            last_pos[item.part_id] = key
                            self._dfs(i + 1, states, used, last_pos)
                            st.placed.pop()
                            if prev is None:
                                last_pos.pop(item.part_id, None)
                            else:
                                last_pos[item.part_id] = prev
        # 2) open a new sheet (one branch per sheet type); item goes at its origin
        #    candidates as well, via the same normal positions.
        seen_types = set()
        for spec in self.problem.sheets:
            if spec.sheet_id in seen_types or used[spec.sheet_id] >= self.limits[spec.sheet_id]:
                continue
            seen_types.add(spec.sheet_id)
            if not fitting_orientations(item.part, spec):
                continue
            new_obj = (count + 1, area + spec.gross_area_mm2)
            if self.best_obj is not None and not new_obj < self.best_obj:
                continue
            st = SheetState(spec, [])
            states.append(st)
            used[spec.sheet_id] += 1
            si = len(states) - 1
            xs, ys = self._positions[spec.sheet_id]
            for o in fitting_orientations(item.part, spec):
                for y in ys:
                    if y + o.height > spec.usable_y1:
                        break
                    for x in xs:
                        if x + o.width > spec.usable_x1:
                            break
                        key = (si, y, x)
                        if prev is not None and key <= prev:
                            continue
                        st.placed.append(PlacedRect(item, o.rotation_deg, x, y, x + o.width, y + o.height))
                        last_pos[item.part_id] = key
                        self._dfs(i + 1, states, used, last_pos)
                        st.placed.pop()
                        if prev is None:
                            last_pos.pop(item.part_id, None)
                        else:
                            last_pos[item.part_id] = prev
            used[spec.sheet_id] -= 1
            states.pop()

    def _guillotine_ok(self, st: SheetState) -> bool:
        spec = st.spec
        if not self.guillotine_pruning or not spec.guillotine_required or len(st.placed) < 2:
            return True
        stages = min_guillotine_stages([(r.x0, r.y0, r.x1, r.y1) for r in st.placed], st.kerf)
        if stages is None or (spec.max_guillotine_stages is not None and stages > spec.max_guillotine_stages):
            self.pruned_guillotine += 1
            return False
        return True

    @staticmethod
    def _fits(st: SheetState, x0, y0, x1, y1) -> bool:
        k = st.kerf
        for r in st.placed:
            gap_x = max(x0 - r.x1, r.x0 - x1)
            gap_y = max(y0 - r.y1, r.y0 - y1)
            if max(gap_x, gap_y) < k:
                return False
        return True

    def _area_feasible(self, i, states, used, count, area) -> bool:
        remaining = self._suffix_area[i]
        free = sum(
            (st.spec.usable_area_mm2 - sum((r.item.area for r in st.placed), ZERO) for st in states),
            ZERO,
        )
        if remaining <= free:
            return True
        # need extra sheets: cheapest count first, from the largest usable areas still in stock
        avail = []
        for spec in self.problem.sheets:
            avail.extend([spec] * (self.limits[spec.sheet_id] - used[spec.sheet_id]))
        avail.sort(key=lambda s: -s.usable_area_mm2)
        extra = 0
        for spec in avail:
            free += spec.usable_area_mm2
            extra += 1
            if remaining <= free:
                break
        else:
            return False
        if self.best_obj is not None and count + extra > self.best_obj[0]:
            return False
        return True


__all__ = ["EXACT_MAX_ITEMS", "ExactSolver", "SearchTimeout", "min_guillotine_stages"]
