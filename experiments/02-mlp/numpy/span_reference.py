"""Analytical reference: useful span (vão) width, independent of any model.

Cabinet of external width W (mm), panel thickness t (mm), n vertical dividers
of the same thickness t. Two side panels + n dividers give n+1 spans:

    span = (W - (n + 2) * t) / (n + 1)

Unrounded (rounding policy is out of scope; see #23). Educational formula,
not a manufacturing rule. Domain limits below are PROVISIONAL.
"""
from __future__ import annotations

import math

# Provisional in-domain ranges (mm / count); experimental, not industrial.
DOMAIN = {
    "width_mm": (400.0, 1200.0),
    "thickness_mm": (12.0, 25.0),
    "dividers": (0, 5),
}


class InvalidGeometry(ValueError):
    pass


def span_width(width_mm: float, thickness_mm: float, dividers: int) -> float:
    """Useful span width in mm (plain float arithmetic, no deliberate rounding).

    Raises InvalidGeometry otherwise. Float evaluation is not decimal-exact;
    resolution/tolerance policy belongs to #23.
    """
    for name, v in (("width_mm", width_mm), ("thickness_mm", thickness_mm)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise InvalidGeometry(f"{name} must be a finite number")
        if v <= 0:
            raise InvalidGeometry(f"{name} must be > 0")
    if isinstance(dividers, bool) or not isinstance(dividers, int) or dividers < 0:
        raise InvalidGeometry("dividers must be an integer >= 0")
    span = (width_mm - (dividers + 2) * thickness_mm) / (dividers + 1)
    if span <= 0:
        raise InvalidGeometry("panels leave no positive span")
    return span


def in_domain(width_mm: float, thickness_mm: float, dividers: int) -> bool:
    """True only for well-typed, finite values inside the provisional DOMAIN.

    Types follow span_width (no bool, no non-integer dividers); the domain is an
    experimental range only, span_width itself stays unbounded (extrapolation).
    """
    for v in (width_mm, thickness_mm):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    if isinstance(dividers, bool) or not isinstance(dividers, int):
        return False
    (w0, w1), (t0, t1), (d0, d1) = DOMAIN.values()
    return w0 <= width_mm <= w1 and t0 <= thickness_mm <= t1 and d0 <= dividers <= d1
