"""Public entry point: `solve(problem, method, time_limit_s=..., seed=...)`.

Invariants (checked by the tests):
* a returned `solution` always has `report.is_valid is True` (reference #15
  validator, contract 0.2.0-provisional); invalid candidates are discarded;
* `INFEASIBLE` is only returned by `exact`, and only with a proof: the validator's necessary
  conditions failing (a single part fits no sheet, or the whole stock has
  less usable area than the parts), or a complete exact search with no
  timeout.  Area alone never makes an instance FEASIBLE;
* when the exact search times out it falls back to the best valid heuristic
  layout (`fallback_used=True`, status FEASIBLE), or UNKNOWN if none exists;
* an invalid problem returns UNKNOWN with no solution and its violations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from .common import (
    PROVISIONAL_CONTRACT_VERSION,
    area_lower_bound_sheets,
    build_solution,
    check,
    expand_items,
    objective,
    solver_context,
)
from .exact import EXACT_MAX_ITEMS, ExactSolver, SearchTimeout
from .heuristics import SORT_KEYS, SPLIT_RULES, _Deadline, first_fit, guillotine_pack

import sys
from pathlib import Path

_REFERENCE_DIR = Path(__file__).resolve().parents[2] / "reference"
if str(_REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_REFERENCE_DIR))

from nesting_validator import (  # noqa: E402
    ProblemSpec,
    SolutionSpec,
    ValidationReport,
    check_problem_necessary_conditions,
    format_decimal,
    ratio_metrics_context,
    validate_problem_spec,
)

METHODS = ("first_fit", "guillotine", "exact")
STATUSES = ("OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN")


@dataclass
class SolveResult:
    method: str
    status: str
    solution: SolutionSpec | None
    report: ValidationReport | None
    sheets_used: int | None
    lower_bound_sheets: int | None
    gap: Decimal | None
    gross_waste_mm2: Decimal | None
    elapsed_s: float
    timed_out: bool = False
    fallback_used: bool = False
    infeasibility_proof: str | None = None
    notes: list[str] = field(default_factory=list)
    problem_violations: list[Any] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def proven_optimal(self) -> bool:
        return self.status == "OPTIMAL"

    @property
    def proven_infeasible(self) -> bool:
        return self.status == "INFEASIBLE"

    def to_dict(self, include_solution: bool = False) -> dict[str, Any]:
        out = {
            "method": self.method,
            "status": self.status,
            "sheets_used": self.sheets_used,
            "lower_bound_sheets": self.lower_bound_sheets,
            "gap": None if self.gap is None else format_decimal(self.gap),
            "gross_waste_mm2": None if self.gross_waste_mm2 is None else format_decimal(self.gross_waste_mm2),
            "elapsed_s": round(self.elapsed_s, 4),
            "timed_out": self.timed_out,
            "fallback_used": self.fallback_used,
            "infeasibility_proof": self.infeasibility_proof,
            "validator_is_valid": None if self.report is None else self.report.is_valid,
            "validator_error_codes": None if self.report is None else self.report.error_codes,
            "contract_version": PROVISIONAL_CONTRACT_VERSION,
            "notes": list(self.notes),
            "problem_violation_codes": sorted({v.code.value for v in self.problem_violations}),
            "stats": dict(self.stats),
        }
        if include_solution and self.solution is not None:
            out["solution"] = solution_to_dict(self.solution)
        if self.report is not None and self.report.is_valid:
            out["metrics"] = self.report.metrics.to_dict()
        return out


def solution_to_dict(solution: SolutionSpec) -> dict[str, Any]:
    """JSON form accepted by `parse_solution` (lengths as exact decimal strings)."""
    return {
        "solution_id": solution.solution_id,
        "unit": solution.unit.value,
        "sheets": [
            {
                "sheet_instance_id": l.sheet_instance_id,
                "sheet_id": l.sheet_id,
                "placements": [
                    {
                        "placement_id": p.placement_id,
                        "part_id": p.part_id,
                        "x": format_decimal(p.x_mm),
                        "y": format_decimal(p.y_mm),
                        "rotation_deg": p.rotation_deg,
                    }
                    for p in l.placements
                ],
            }
            for l in solution.sheets
        ],
    }


def _gap(used: int, lb: int | None) -> Decimal | None:
    if lb is None or used == 0:
        return None
    with ratio_metrics_context():
        return Decimal(used - lb) / Decimal(used)


def _finish(method, t0, lb, best, status, **kw) -> SolveResult:
    sol, rep = best if best else (None, None)
    used = None if sol is None else len(sol.sheets)
    return SolveResult(
        method=method,
        status=status,
        solution=sol,
        report=rep,
        sheets_used=used,
        lower_bound_sheets=lb,
        gap=None if used is None else _gap(used, lb),
        gross_waste_mm2=None if rep is None else rep.metrics.gross_waste_area_mm2,
        elapsed_s=time.monotonic() - t0,
        **kw,
    )


def _validated(problem, states, sid):
    if states is None:
        return None
    sol = build_solution(states, sid)
    rep = check(problem, sol)
    return (sol, rep) if rep.is_valid else ("rejected", rep)


def _run_heuristics(problem, items, method, deadline, stats):
    """Return best valid (solution, report) for `method` heuristics, or None."""
    best = None
    best_obj = None
    rejected = 0
    variants: list[tuple[str, Any]] = []
    if method in ("first_fit", "exact"):
        variants.append(("first_fit", lambda: first_fit(problem, items, deadline)))
    if method in ("guillotine", "exact"):
        for sk in SORT_KEYS:
            for sr in SPLIT_RULES:
                variants.append(
                    (f"guillotine:{sk}:{sr}", lambda sk=sk, sr=sr: guillotine_pack(problem, items, sk, sr, deadline))
                )
    timed_out = False
    for name, fn in variants:
        try:
            states = fn()
        except _Deadline:
            timed_out = True
            break
        res = _validated(problem, states, f"{method}:{name}")
        if res is None:
            continue
        if res[0] == "rejected":
            rejected += 1
            continue
        obj = objective(res[0], problem)
        if best_obj is None or obj < best_obj:
            best, best_obj = res, obj
            stats["best_variant"] = name
    stats["variants_tried"] = len(variants)
    stats["candidates_rejected_by_validator"] = rejected
    return best, best_obj, timed_out


def solve(problem: ProblemSpec, method: str, *, time_limit_s: float = 5.0, seed: int = 0,
          _exact_guillotine_pruning: bool = True) -> SolveResult:
    """Solve a #15 `ProblemSpec` with one method under a wall-clock budget.

    `seed` is recorded for reproducibility; all current methods are
    deterministic and do not consume randomness.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if not (isinstance(time_limit_s, (int, float)) and time_limit_s > 0):
        raise ValueError("time_limit_s must be a positive number")
    t0 = time.monotonic()
    deadline = t0 + float(time_limit_s)
    stats: dict[str, Any] = {"seed": seed, "time_limit_s": float(time_limit_s)}

    pviol = validate_problem_spec(problem)
    if pviol:
        return _finish(method, t0, None, None, "UNKNOWN", problem_violations=list(pviol),
                       notes=["invalid problem: not solved"], stats=stats)

    with solver_context():
        lb = area_lower_bound_sheets(problem)
        nec = check_problem_necessary_conditions(problem)
        if nec or lb is None:
            # A failed necessary condition is a proof of infeasibility, but only
            # the exact method is allowed to *declare* INFEASIBLE; heuristics
            # report UNKNOWN and attach the evidence.
            if method == "exact":
                return _finish(method, t0, lb, None, "INFEASIBLE", infeasibility_proof="necessary_conditions",
                               problem_violations=list(nec), stats=stats)
            return _finish(method, t0, lb, None, "UNKNOWN", problem_violations=list(nec), stats=stats,
                           notes=["necessary conditions fail (see problem_violation_codes); "
                                  "heuristics do not declare infeasibility"])
        items = expand_items(problem)

        best, best_obj, h_timeout = _run_heuristics(problem, items, method, deadline, stats)
        if method != "exact":
            if best is None:
                return _finish(method, t0, lb, None, "UNKNOWN", timed_out=h_timeout,
                               notes=["heuristic found no valid layout (not a proof of infeasibility)"],
                               stats=stats)
            status = "OPTIMAL" if best_obj[0] == lb and _single_type(problem) else "FEASIBLE"
            if status == "OPTIMAL":
                stats["optimality_proof"] = "sheets_used equals area lower bound (single sheet type)"
            return _finish(method, t0, lb, best, status, timed_out=h_timeout, stats=stats)

        # exact
        if len(items) > EXACT_MAX_ITEMS:
            stats["exact_skipped"] = f"{len(items)} items > EXACT_MAX_ITEMS={EXACT_MAX_ITEMS}"
            if best is None:
                return _finish(method, t0, lb, None, "UNKNOWN", fallback_used=True,
                               notes=["instance too large for exact search; no heuristic layout"], stats=stats)
            status = "OPTIMAL" if best_obj[0] == lb and _single_type(problem) else "FEASIBLE"
            return _finish(method, t0, lb, best, status, fallback_used=True,
                           notes=["instance too large for exact search; heuristic fallback"], stats=stats)
        incumbent = (best_obj, best) if best is not None else None
        solver = ExactSolver(problem, items, deadline, incumbent, guillotine_pruning=_exact_guillotine_pruning)
        try:
            solver.run()
            finished = True
        except SearchTimeout:
            finished = False
        stats["nodes"] = solver.nodes
        stats["leaves_rejected_by_validator"] = solver.leaves_rejected
        stats["exact_improved_heuristic"] = solver.improved
        stats["pruned_partial_guillotine"] = solver.pruned_guillotine
        best = solver.best_solution
        if finished:
            if best is None:
                return _finish(method, t0, lb, None, "INFEASIBLE", infeasibility_proof="exhaustive_search",
                               stats=stats)
            return _finish(method, t0, lb, best, "OPTIMAL", fallback_used=False, stats=stats)
        if best is None:
            return _finish(method, t0, lb, None, "UNKNOWN", timed_out=True, stats=stats,
                           notes=["exact search timed out with no valid layout"])
        obj = objective(best[0], problem)
        status = "OPTIMAL" if obj[0] == lb and _single_type(problem) else "FEASIBLE"
        return _finish(method, t0, lb, best, status, timed_out=True,
                       fallback_used=not solver.improved, stats=stats)


def _single_type(problem) -> bool:
    return len(problem.sheets) == 1


__all__ = ["METHODS", "STATUSES", "SolveResult", "solution_to_dict", "solve"]
