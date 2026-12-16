"""Nesting heuristics and small exact solver for issue #16 (04B).

Consumes the #15 reference contract (`0.2.0-provisional`, PROVISIONAL_LOCAL_ONLY)
and uses its validator as the only acceptance oracle.  CPU only, stdlib only.
Passing validation is a geometric check; it does not authorize fabrication.
"""

from .api import METHODS, STATUSES, SolveResult, solution_to_dict, solve
from .common import PROVISIONAL_CONTRACT_VERSION, area_lower_bound_sheets
from .exact import EXACT_MAX_ITEMS

__all__ = [
    "EXACT_MAX_ITEMS",
    "METHODS",
    "PROVISIONAL_CONTRACT_VERSION",
    "STATUSES",
    "SolveResult",
    "area_lower_bound_sheets",
    "solution_to_dict",
    "solve",
]
