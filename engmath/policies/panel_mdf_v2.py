"""PANEL_MDF_V2: dimensional resolution policy on top of PANEL_MDF_V1 (issue #23).

V1 (engmath/engine.py) is not changed. V2 reuses V1's validation and geometry,
and adds a fabrication-oriented dimensional policy:

* Resolution: every input length and every output length is an integer
  multiple of RESOLUTION_MM (0.5 mm). Inputs that are not are rejected,
  never rounded silently.
* Rounding: equal splits (bays, door leaves) never round an individual piece
  on its own. The total is converted to resolution units, divided with
  integer arithmetic, and the leftover units are distributed (see below),
  so the sum of the parts equals the total exactly.
* Leftovers: the leftover units (fewer than the number of parts) are given
  one each to the leftmost parts. Parts differ by at most one unit.
* Tolerance: TOLERANCE_MM (±0.5 mm), reported once as tolerance_mm, is the
  declared cut tolerance of every nominal output dimension. It is informational: V2 does not authorise
  manufacturing.

Status: PROPOSTO (docs/adr/0007-panel-mdf-v2.md). Not a manufacturing
authorisation; professional verification remains mandatory.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from engmath.engine import ValidationError, dec, money, number, validate

POLICY_VERSION = "PANEL_MDF_V2"
BASE_POLICY_VERSION = "PANEL_MDF_V1"
RESOLUTION_MM = Decimal("0.5")
TOLERANCE_MM = Decimal("0.5")
SHELF_SIDE_CLEARANCE_MM = Decimal(2)   # per side, same as V1
SHELF_DEPTH_SETBACK_MM = Decimal(20)   # same as V1
LENGTH_FIELDS = ("width_mm", "height_mm", "depth_mm", "panel_mm", "back_mm", "gap_mm")

__all__ = [
    "POLICY_VERSION", "RESOLUTION_MM", "TOLERANCE_MM", "ValidationError",
    "to_units", "split_even", "calculate_cabinet_v2",
]


def to_units(value: Any, key: str = "value") -> int:
    """Exact number of RESOLUTION_MM units in value; reject non-multiples."""
    v = dec(value)
    q, r = divmod(v, RESOLUTION_MM)
    if r != 0:
        raise ValidationError(f"{key} must be a multiple of {number(RESOLUTION_MM)} mm")
    return int(q)


def _from_units(units: int) -> Decimal:
    return RESOLUTION_MM * units


def split_even(total: Any, n: int) -> list[Decimal]:
    """Split total into n parts on the resolution grid.

    sum(parts) == total exactly, max(parts) - min(parts) <= RESOLUTION_MM,
    leftover units go to the leftmost parts. Raises ValidationError when
    total is not on the grid, n < 1, or a part would be non-positive.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValidationError("number of parts must be an integer >= 1")
    units = to_units(total, "total")
    base, extra = divmod(units, n)
    if base < 1:
        raise ValidationError("parts would be below resolution")
    return [_from_units(base + (1 if i < extra else 0)) for i in range(n)]


def validate_v2(spec: dict) -> dict:
    s = validate(spec)  # V1 ranges, feasibility and types
    for k in LENGTH_FIELDS:
        to_units(s[k], k)
    return s


def _group(sizes: list[tuple[Decimal, Decimal]]) -> list[tuple[int, Decimal, Decimal]]:
    """Group equal (length, width) pairs, keeping first-seen order."""
    out: list[list] = []
    for length, width in sizes:
        for g in out:
            if g[1] == length and g[2] == width:
                g[0] += 1
                break
        else:
            out.append([1, length, width])
    return [tuple(g) for g in out]


def calculate_cabinet_v2(spec: dict) -> dict:
    s = validate_v2(spec)
    W, H, D, t = (s[k] for k in ("width_mm", "height_mm", "depth_mm", "panel_mm"))
    bt, gap = s["back_mm"], s["gap_mm"]
    n_div, n_doors = s["dividers"], s["doors"]
    inner_h = H - 2 * t
    inner_w = W - 2 * t
    bays = split_even(W - (n_div + 2) * t, n_div + 1)
    shelf_d = D - SHELF_DEPTH_SETBACK_MM
    doors = split_even(W - gap * (n_doors + 1), n_doors) if n_doors else []
    door_h = H - 2 * gap
    pieces: list[dict] = []

    def add(part, qty, h_mm, w_mm, thickness_mm, band_per_part_mm, group="carcass", bay=None):
        if qty == 0:
            return
        if min(h_mm, w_mm, thickness_mm) <= 0:
            raise ValidationError("Non-positive piece dimension")
        for k, v in (("length", h_mm), ("width", w_mm)):
            to_units(v, k)  # invariant: every output on the grid
        row = {"part": part, "qty": qty, "length_mm": number(h_mm),
               "width_mm": number(w_mm), "thickness_mm": number(thickness_mm),
               "edge_band_per_part_mm": number(band_per_part_mm), "group": group}
        pieces.append(row)

    sides_h = H if s["assembly"] == "entre_laterais" else inner_h
    top_w = inner_w if s["assembly"] == "entre_laterais" else W
    add("lateral", 2, sides_h, D, t, sides_h)
    add("tampo_base", 2, top_w, D, t, top_w)
    add("divisoria", n_div, inner_h, D, t, inner_h)
    if s["shelves_per_bay"]:
        shelf_sizes = [(b - 2 * SHELF_SIDE_CLEARANCE_MM, shelf_d) for b in bays]
        for qty, length, width in _group(shelf_sizes):
            add("prateleira", qty * s["shelves_per_bay"], length, width, t, length)
    if bt:
        add("fundo_aplicado", 1, H, W, bt, Decimal(0), "back")
    for qty, length, width in _group([(door_h, w) for w in doors]):
        add("porta_sobreposta", qty, length, width, t, 2 * (length + width), "doors")

    panel_area = back_area = band_mm = Decimal(0)
    count = 0
    for p in pieces:
        area = dec(p["length_mm"]) * dec(p["width_mm"]) * p["qty"] / Decimal(1_000_000)
        if p["group"] == "back":
            back_area += area
        else:
            panel_area += area
        band_mm += dec(p["edge_band_per_part_mm"]) * p["qty"]
        count += p["qty"]
    band_m = band_mm / 1000
    waste_factor = 1 + s["waste_pct"] / 100
    board = (panel_area * s["panel_cost_m2"] + back_area * s["back_cost_m2"]) * waste_factor
    edge = band_m * s["edge_cost_m"]
    return {
        "policy": POLICY_VERSION,
        "base_policy": BASE_POLICY_VERSION,
        "resolution_mm": number(RESOLUTION_MM),
        "tolerance_mm": number(TOLERANCE_MM),
        "dimensions": {
            "external_width_mm": number(W), "carcass_height_mm": number(H),
            "carcass_depth_mm": number(D),
            "total_depth_with_back_and_doors_mm": number(D + bt + (t if n_doors else 0)),
            "opening_height_mm": number(inner_h),
            "bays_mm": [number(b) for b in bays],
            "door_widths_mm": [number(d) for d in doors],
        },
        "pieces": pieces,
        "totals": {
            "pieces": count, "panel_area_m2": number(panel_area),
            "back_area_m2": number(back_area), "edge_band_m": number(band_m),
            "estimated_board_cost_brl": money(board),
            "estimated_edge_cost_brl": money(edge),
            "estimated_material_cost_brl": money(board + edge),
        },
        "scope_warnings": [
            "Não é projeto executivo: sem ferragens, furação, fixação ou verificação estrutural.",
            "Sem plano de corte/nesting, kerf, aproveitamento real de chapas ou frete.",
            "Fitas de borda estimadas linearmente; sem compensação de espessura no plano de corte.",
            "Fundo aplicado atrás do corpo; portas sobrepostas na frente; afastamento da prateleira de 20 mm.",
            "Validação humana da política construtiva obrigatória antes de fabricação.",
            "PANEL_MDF_V2 (PROPOSTO): cotas na grade de 0,5 mm, tolerância declarada de ±0,5 mm, "
            "sobras de vãos e portas nos primeiros itens da esquerda. Não autoriza fabricação.",
        ],
    }
