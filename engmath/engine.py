"""Deterministic and auditable dimensional engineering model (PANEL_MDF_V1).

Scope: modular rectangular cabinet, simplified cabinetry cut list.
Out of scope: joinery, drilling, sheet nesting, machine kerf, tolerances,
material structural validation, doors' hinges, actual installation.
Do NOT send these dimensions directly to manufacturing without an approved
construction policy and professional verification.
"""
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

POLICY_VERSION = "PANEL_MDF_V1"
REQUIRED = (
    "width_mm", "height_mm", "depth_mm", "panel_mm", "assembly", "back_mm",
    "dividers", "shelves_per_bay", "doors", "gap_mm", "panel_cost_m2",
    "back_cost_m2", "edge_cost_m", "waste_pct",
)

class ValidationError(ValueError):
    pass

def dec(value: Any) -> Decimal:
    try:
        v = Decimal(str(value))
        if not v.is_finite():
            raise ValueError("non finite")
        return v
    except Exception as ex:
        raise ValidationError("Invalid numeric value") from ex

def number(v: Decimal) -> str:
    return format(v.normalize(), "f")

def money(v: Decimal) -> str:
    return str(v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

def _integer(x: Any, key: str) -> int:
    if isinstance(x, bool) or dec(x) % 1:
        raise ValidationError(f"{key} must be an integer")
    return int(dec(x))

def validate(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValidationError("Specification must be an object")
    missing = [k for k in REQUIRED if k not in spec or spec[k] is None]
    if missing:
        raise ValidationError(f"Missing required fields: {','.join(missing)}")
    unknown = sorted(set(spec) - set(REQUIRED))
    if unknown:
        raise ValidationError(f"Unknown fields: {','.join(unknown)}")
    s = dict(spec)
    for k in ("width_mm","height_mm","depth_mm","panel_mm","back_mm","gap_mm","panel_cost_m2","back_cost_m2","edge_cost_m","waste_pct"):
        s[k] = dec(s[k])
    for k in ("dividers","shelves_per_bay","doors"):
        s[k] = _integer(s[k], k)
    if s["assembly"] not in ("entre_laterais", "tampo_sobre_laterais"):
        raise ValidationError("assembly must be entre_laterais or tampo_sobre_laterais")
    if not Decimal(300) <= s["width_mm"] <= Decimal(2400):
        raise ValidationError("width_mm outside supported range 300..2400")
    if not Decimal(450) <= s["height_mm"] <= Decimal(2600):
        raise ValidationError("height_mm outside supported range 450..2600")
    if not Decimal(200) <= s["depth_mm"] <= Decimal(800):
        raise ValidationError("depth_mm outside supported range 200..800")
    if s["panel_mm"] not in (Decimal(15), Decimal(18), Decimal(25)):
        raise ValidationError("panel_mm unsupported")
    if s["back_mm"] not in (Decimal(0), Decimal(3), Decimal(6)):
        raise ValidationError("back_mm unsupported")
    if not 0 <= s["dividers"] <= 3 or not 0 <= s["shelves_per_bay"] <= 6:
        raise ValidationError("divider/shelf count outside approved range")
    if s["doors"] not in (0, 1, 2, 3, 4):
        raise ValidationError("doors outside approved range")
    if not Decimal(2) <= s["gap_mm"] <= Decimal(5):
        raise ValidationError("gap_mm outside approved range 2..5")
    if any(s[k] < 0 for k in ("panel_cost_m2", "back_cost_m2", "edge_cost_m", "waste_pct")):
        raise ValidationError("prices and waste must be non-negative")
    if s["waste_pct"] > 30:
        raise ValidationError("waste_pct over 30 not supported")
    inner_w = s["width_mm"] - s["panel_mm"] * (2 + s["dividers"])
    bays = 1 + s["dividers"]
    opening = inner_w / bays
    if opening < 220:
        raise ValidationError("opening width below 220mm")
    if (s["height_mm"] - 2 * s["panel_mm"]) < 350:
        raise ValidationError("internal height below 350mm")
    if s["depth_mm"] <= 20:
        raise ValidationError("insufficient shelf depth")
    if s["doors"]:
        door_w = (s["width_mm"] - s["gap_mm"] * (s["doors"] + 1)) / s["doors"]
        if not 180 <= door_w <= 650:
            raise ValidationError("door leaf width outside approved range 180..650mm")
    return s

def calculate_cabinet(spec: dict) -> dict:
    s = validate(spec)
    W,H,D,t = (s[k] for k in ("width_mm","height_mm","depth_mm","panel_mm"))
    bt = s["back_mm"]
    inner_h = H - 2*t
    inner_w = W - 2*t
    opening = (inner_w - s["dividers"]*t) / (s["dividers"] + 1)
    shelf_w = opening - 4  # 2 mm clearance each side by explicit policy
    shelf_d = D - 20      # 20 mm from front/rear reference by explicit policy
    pieces: list[dict] = []

    def add(part: str, qty: int, h_mm: Decimal, w_mm: Decimal, thickness_mm: Decimal, band_per_part_mm: Decimal, group: str="carcass"):
        if qty == 0:
            return
        if min(h_mm,w_mm,thickness_mm) <= 0:
            raise ValidationError("Non-positive piece dimension")
        pieces.append({"part":part,"qty":qty,"length_mm":number(h_mm),
                       "width_mm":number(w_mm),"thickness_mm":number(thickness_mm),
                       "edge_band_per_part_mm":number(band_per_part_mm),"group":group})

    sides_h = H if s["assembly"] == "entre_laterais" else inner_h
    top_w = inner_w if s["assembly"] == "entre_laterais" else W
    add("lateral",2,sides_h,D,t,sides_h)
    add("tampo_base",2,top_w,D,t,top_w)
    add("divisoria",s["dividers"],inner_h,D,t,inner_h)
    add("prateleira",(s["dividers"]+1)*s["shelves_per_bay"],shelf_w,shelf_d,t,shelf_w)
    if bt:
        add("fundo_aplicado",1,H,W,bt,Decimal(0),"back")
    if s["doors"]:
        door_w=(W-s["gap_mm"]*(s["doors"]+1))/s["doors"]
        door_h=H-2*s["gap_mm"]
        add("porta_sobreposta",s["doors"],door_h,door_w,t,2*(door_h+door_w),"doors")

    panel_area = Decimal(0)
    back_area = Decimal(0)
    band_mm = Decimal(0)
    count = 0
    for p in pieces:
        area = dec(p["length_mm"])*dec(p["width_mm"])*p["qty"]/Decimal(1_000_000)
        if p["group"]=="back":
            back_area += area
        else:
            panel_area += area
        band_mm += dec(p["edge_band_per_part_mm"])*p["qty"]
        count += p["qty"]
    band_m = band_mm / 1000
    waste_factor = 1+s["waste_pct"]/100
    board_estimate = (panel_area*s["panel_cost_m2"] + back_area*s["back_cost_m2"]) * waste_factor
    edge_estimate = band_m*s["edge_cost_m"]
    quote = board_estimate + edge_estimate
    return {
        "policy": POLICY_VERSION,
        "dimensions": {
            "external_width_mm":number(W),"carcass_height_mm":number(H),
            "carcass_depth_mm":number(D),
            "total_depth_with_back_and_doors_mm":number(D+bt+(t if s["doors"] else 0)),
            "opening_width_mm":number(opening), "opening_height_mm":number(inner_h),
        },
        "pieces": pieces,
        "totals": {
            "pieces":count,"panel_area_m2":number(panel_area),
            "back_area_m2":number(back_area),"edge_band_m":number(band_m),
            "estimated_board_cost_brl":money(board_estimate),
            "estimated_edge_cost_brl":money(edge_estimate),
            "estimated_material_cost_brl":money(quote),
        },
        "scope_warnings": [
            "Não é projeto executivo: sem ferragens, furação, fixação ou verificação estrutural.",
            "Sem plano de corte/nesting, kerf, aproveitamento real de chapas ou frete.",
            "Fitas de borda estimadas linearmente; sem compensação de espessura no plano de corte.",
            "Fundo aplicado atrás do corpo; portas sobrepostas na frente; afastamento da prateleira de 20 mm.",
            "Validação humana da política construtiva obrigatória antes de fabricação.",
        ],
    }

def dispatch(response: dict) -> dict:
    if response.get("action") != "calculate" or response.get("tool") != "cabinet_cutlist_v1":
        raise ValidationError("Only approved calculate/tool action is executable")
    return calculate_cabinet(response["args"])
