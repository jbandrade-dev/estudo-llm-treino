"""04B benchmark: every method on the same instances with the same time budget.

Usage (repo root, CPU only, stdlib only):

    python experiments/04-optimization/solvers/benchmark.py --time-limit 2 \
        --out experiments/04-optimization/reports/

Instances: the 11 feasible/impossible fixtures of #15 plus a seeded synthetic
suite (`nesting_solvers.instances`).  Every returned layout is re-validated by
the #15 validator before it is recorded; the report keeps the raw problem and
solution dicts so anyone can re-check them with `validate_payload`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

SOLVERS_DIR = Path(__file__).resolve().parent
if str(SOLVERS_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVERS_DIR))

from nesting_solvers import METHODS, PROVISIONAL_CONTRACT_VERSION, solution_to_dict, solve  # noqa: E402
from nesting_solvers.instances import generate_instance  # noqa: E402
from nesting_validator import (  # noqa: E402
    format_decimal,
    parse_problem,
    validate_payload,
)

SCHEMA_VERSION = "engmath.04b.benchmark/1"
REPO_ROOT = SOLVERS_DIR.parents[2]
FIXTURES_DIR = SOLVERS_DIR.parent / "reference" / "fixtures"
DEFAULT_SUITE = {"tiny": 10, "small": 10, "medium": 6, "large": 4}


def problem_to_dict(problem) -> dict:
    """Raw JSON form of a ProblemSpec accepted by `parse_problem` (unit mm)."""
    def d(v):
        return format_decimal(v)

    return {
        "problem_id": problem.problem_id,
        "unit": "mm",
        "sheets": [
            {
                "sheet_id": s.sheet_id,
                "width": d(s.width_mm),
                "height": d(s.height_mm),
                "grain": s.grain.value,
                "kerf": d(s.kerf_mm),
                "trim": {
                    "left": d(s.trim_mm.left),
                    "right": d(s.trim_mm.right),
                    "top": d(s.trim_mm.top),
                    "bottom": d(s.trim_mm.bottom),
                },
                "guillotine_required": s.guillotine_required,
                "max_guillotine_stages": s.max_guillotine_stages,
                "quantity": s.quantity,
            }
            for s in problem.sheets
        ],
        "parts": [
            {
                "part_id": p.part_id,
                "width": d(p.width_mm),
                "height": d(p.height_mm),
                "quantity": p.quantity,
                "allow_rotation": p.allow_rotation,
                "grain": p.grain.value,
            }
            for p in problem.parts
        ],
    }


def _git_sha(path: str | None = None) -> str | None:
    """HEAD SHA, or the last commit touching `path` (CCP-0001 item 7: validator SHA)."""
    cmd = ["git", "rev-parse", "HEAD"] if path is None else ["git", "log", "-1", "--format=%H", "--", path]
    try:
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip() or None
    except Exception:
        return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_instances(suite: dict[str, int]):
    out = []
    for f in sorted(FIXTURES_DIR.glob("*.json")):
        if not (f.name.startswith("feasible_") or f.name.startswith("impossible_")):
            continue
        raw = json.loads(f.read_text(encoding="utf-8"), parse_float=str)
        out.append(
            {
                "instance_id": raw["fixture_id"],
                "source": "fixture_15",
                "fixture_sha256": _sha256(f),
                "expected_problem_feasible": raw["expected_problem_feasible"],
                "problem": raw["problem"],
            }
        )
    for cls, n in suite.items():
        for seed in range(n):
            p = generate_instance(seed, cls)
            out.append(
                {
                    "instance_id": p.problem_id,
                    "source": f"generated:{cls}:seed={seed}",
                    "expected_problem_feasible": None,
                    "problem": problem_to_dict(p),
                }
            )
    return out


def run(time_limit_s: float, suite: dict[str, int], seed: int = 0) -> dict:
    instances = load_instances(suite)
    t_start = time.monotonic()
    for inst in instances:
        problem = parse_problem(inst["problem"])
        inst["results"] = {}
        for method in METHODS:
            r = solve(problem, method, time_limit_s=time_limit_s, seed=seed)
            entry = r.to_dict()
            entry["solution"] = solution_to_dict(r.solution) if r.solution is not None else None
            if entry["solution"] is not None:
                # independent re-check through the raw-dict path
                rep = validate_payload(inst["problem"], entry["solution"])
                if not rep.is_valid:
                    raise AssertionError(f"{inst['instance_id']}/{method}: accepted layout fails validate_payload")
                entry["revalidated_raw"] = True
            inst["results"][method] = entry
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": PROVISIONAL_CONTRACT_VERSION,
        "validator_contract_version": PROVISIONAL_CONTRACT_VERSION,
        "validator_git_sha": _git_sha("experiments/04-optimization/reference"),
        "format_status": "PROVISIONAL_LOCAL_ONLY",
        "time_limit_s": float(time_limit_s),
        "methods": list(METHODS),
        "seed": seed,
        "suite": suite,
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_only": True,
        "command": "python experiments/04-optimization/solvers/benchmark.py "
                   f"--time-limit {time_limit_s:g} --out experiments/04-optimization/reports/",
        "wall_time_s": round(time.monotonic() - t_start, 2),
        "objective": "lexicographic (sheets used, gross area of used sheets); waste = gross sheet area - part area",
        "notes": [
            "Synthetic instances; not real cutting jobs. Passing validation does not authorize fabrication.",
            "lower_bound_sheets is an area bound (necessary only); it never proves feasibility.",
            "gap = (sheets_used - lower_bound_sheets) / sheets_used.",
        ],
        "instances": instances,
        "summary": summarize(instances),
    }


def summarize(instances) -> dict:
    summary = {}
    all_solved = [
        i for i in instances
        if all(i["results"][m]["solution"] is not None for m in METHODS)
    ]
    for m in METHODS:
        rs = [i["results"][m] for i in instances]
        gaps = [Decimal(r["gap"]) for r in rs if r["gap"] is not None]
        summary[m] = {
            "instances": len(rs),
            "valid_solutions": sum(r["solution"] is not None for r in rs),
            "optimal": sum(r["status"] == "OPTIMAL" for r in rs),
            "infeasible_proven": sum(r["status"] == "INFEASIBLE" for r in rs),
            "unknown": sum(r["status"] == "UNKNOWN" for r in rs),
            "timed_out": sum(bool(r["timed_out"]) for r in rs),
            "fallback_used": sum(bool(r["fallback_used"]) for r in rs),
            "invalid_accepted": 0,
            "common_instances": len(all_solved),
            "common_total_sheets": sum(i["results"][m]["sheets_used"] for i in all_solved),
            "common_total_gross_waste_mm2": format_decimal(
                sum((Decimal(i["results"][m]["gross_waste_mm2"]) for i in all_solved), Decimal(0))
            ),
            "mean_gap_vs_area_lb": None if not gaps else format_decimal(
                (sum(gaps, Decimal(0)) / len(gaps)).quantize(Decimal("0.0001"))
            ),
            "total_elapsed_s": round(sum(r["elapsed_s"] for r in rs), 3),
        }
    return summary


def to_markdown(report: dict) -> str:
    L = []
    L.append("# 04B: heurísticas vs solver exato de nesting (#16)\n")
    L.append(f"- Contrato: `{report['contract_version']}` ({report['format_status']}); validador #15 como oráculo.")
    L.append(f"- Orçamento: **{report['time_limit_s']:g} s por método por instância** (mesmo para todos), CPU, seed {report['seed']}.")
    L.append(f"- Validador #15: `{report['validator_contract_version']}` @ `{report['validator_git_sha']}`.")
    L.append(f"- Git SHA: `{report['git_sha']}`; Python {report['python']}; wall {report['wall_time_s']} s.")
    L.append(f"- Comando: `{report['command']}`")
    L.append("- Instâncias: 11 fixtures da #15 (5 feasible, 6 impossible) + suíte sintética semeada " + json.dumps(report["suite"]) + ".")
    L.append("- LB de chapas é só por área (condição necessária): nunca prova viabilidade.\n")
    L.append("## Resumo por método\n")
    L.append("| método | soluções válidas | OPTIMAL | INFEASIBLE provado | UNKNOWN | timeout | fallback | chapas (instâncias comuns) | desperdício bruto mm² (comuns) | gap médio vs LB | tempo total s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for m, s in report["summary"].items():
        L.append(
            f"| {m} | {s['valid_solutions']}/{s['instances']} | {s['optimal']} | {s['infeasible_proven']} | {s['unknown']} | "
            f"{s['timed_out']} | {s['fallback_used']} | {s['common_total_sheets']} ({s['common_instances']}) | "
            f"{s['common_total_gross_waste_mm2']} | {s['mean_gap_vs_area_lb']} | {s['total_elapsed_s']} |"
        )
    L.append("\nNenhuma solução aceita tem violações: todas foram revalidadas por `validate_solution` e por `validate_payload` no dict cru.\n")
    L.append("## Por instância\n")
    L.append("| instância | esperado | LB | " + " | ".join(report["methods"]) + " |")
    L.append("|---|---|---|" + "---|" * len(report["methods"]))
    for inst in report["instances"]:
        exp = inst["expected_problem_feasible"]
        exp_s = "-" if exp is None else ("feasible" if exp else "impossible")
        lb = next(iter(inst["results"].values()))["lower_bound_sheets"]
        cells = []
        for m in report["methods"]:
            r = inst["results"][m]
            flag = ("T" if r["timed_out"] else "") + ("F" if r["fallback_used"] else "")
            cells.append(f"{r['status']} {r['sheets_used'] if r['sheets_used'] is not None else '-'} ({r['elapsed_s']:.2f}s{' ' + flag if flag else ''})")
        L.append(f"| {inst['instance_id']} | {exp_s} | {lb if lb is not None else '-'} | " + " | ".join(cells) + " |")
    L.append("\nLegenda: `STATUS chapas (tempo, T=timeout, F=fallback heurístico)`.\n")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--time-limit", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", type=str, default=None,
                    help='JSON dict size_class->count, default ' + json.dumps(DEFAULT_SUITE))
    args = ap.parse_args(argv)
    suite = json.loads(args.suite) if args.suite else dict(DEFAULT_SUITE)
    report = run(args.time_limit, suite, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    jp = args.out / "04b_benchmark.json"
    jp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    mp = args.out / "04b_benchmark.md"
    mp.write_text(to_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    print(f"wrote {jp} ({_sha256(jp)})")
    print(f"wrote {mp} ({_sha256(mp)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
