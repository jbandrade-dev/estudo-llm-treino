"""Validação numérica comum (aceita int, float e Decimal exato de load_json_strict; recusa bool e não finitos)."""

import math
from decimal import Decimal


def is_count(value):
    """Inteiro >= 0 (bool não conta). Decimal integral também não: contadores devem ser int exatos."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_limit(value):
    """Número finito >= 0 (int, float ou Decimal)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, Decimal):
        return value.is_finite() and value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0
    return isinstance(value, int) and value >= 0

