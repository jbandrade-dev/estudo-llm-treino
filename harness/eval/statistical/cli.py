"""CLI: python -m harness.eval.statistical evaluate|table ... (CPU, sem rede).

Exit 0 = gate PASS, ou resultado só diagnóstico (extensão não ACEITA, ou papel stress/smoke);
exit 1 = gate ativo e não PASS (FAIL/INCONCLUSIVO/INVALIDATED), ou relatório inválido; 2 = uso (argparse).
"""

import argparse
import json
import sys

from . import gate

EXIT_OK = 0
EXIT_FAIL = 1


def _parser():
    p = argparse.ArgumentParser(prog="python -m harness.eval.statistical", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate", help="aplica o gate a um relatório de `python -m harness.eval score --out`")
    e.add_argument("report", help="JSON engmath_eval_report/0.1-provisional")
    e.add_argument("--decision", required=True, choices=gate.DECISIONS,
                   help="decisão do dono sobre a extensão, conforme registrada no ADR-0003 (explícita, sem default)")
    e.add_argument("--role", default="test", choices=gate.ROLES)
    e.add_argument("--planned-all", type=int, default=gate.PLANNED_DENOMINATORS["all"])
    e.add_argument("--planned-calculate", type=int, default=gate.PLANNED_DENOMINATORS["calculate_eligible"])
    e.add_argument("--out")
    t = sub.add_parser("table", help="n mínimo e falhas máximas por alvo (referência, sem dados)")
    t.add_argument("--out")
    return p


def _emit(obj, out_path, out):
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    out.write(text)


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    if args.command == "table":
        _emit(gate.table(), args.out, out)
        return EXIT_OK
    try:
        with open(args.report, "r", encoding="utf-8") as f:
            report = json.load(f)
        res = gate.evaluate(report, decision=args.decision, role=args.role,
                            planned={"all": args.planned_all, "calculate_eligible": args.planned_calculate})
    except (gate.GateError, OSError, UnicodeDecodeError, ValueError) as exc:
        out.write("FAIL: %s\n" % exc)
        return EXIT_FAIL
    _emit(res, args.out, out)
    return EXIT_FAIL if res["blocks_promotion"] else EXIT_OK
