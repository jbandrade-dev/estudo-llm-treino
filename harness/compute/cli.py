"""CLI: python -m harness.compute preflight|check-budget|smoke|verify-hf-checkpoint (CPU, sem rede, dry-run)."""

import argparse
import json
import sys
from pathlib import Path

from harness.schemas.validate import load_json_strict

from . import adapters, budget, checkpoint, preflight, smoke
from .numbers import is_limit

EXIT_OK = 0
EXIT_REFUSED = 1   # recusado / FAIL
# 2 é reservado ao argparse
EXIT_BLOCKED = 3   # bloqueado pelo ambiente (credencial, GPU, quota, medição)


def _default(o):
    return str(o)  # Decimal exato vindo de load_json_strict


def _emit(out, report, fmt):
    if fmt == "json":
        out.write(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True, default=_default) + "\n")
        return
    out.write("%s\n" % report.get("status"))
    for e in report.get("errors", []):
        out.write("  %s %s: %s\n" % (e["code"], e.get("field", ""), e["message"]))
    for w in report.get("warnings", []):
        out.write("  aviso %s: %s\n" % (w["code"], w["message"]))


def _load(path, what):
    try:
        return load_json_strict(path), None
    except (OSError, ValueError) as exc:
        return None, {"code": "E_INPUT", "field": what, "message": "%s ilegível: %s" % (what, type(exc).__name__)}


def _parser():
    p = argparse.ArgumentParser(prog="python -m harness.compute", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, helptext in (("preflight", "orçamento + fatos do dispositivo (dry-run)"),
                           ("check-budget", "só a decisão de orçamento/autorização")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--job", required=True, help="pedido compute_job/1 (JSON)")
        s.add_argument("--authorization", help="bloco authorization ou RunManifest v1 (JSON); ausente => recusado")
        s.add_argument("--format", choices=("text", "json"), default="text")
        if name == "preflight":
            s.add_argument("--workdir", default=".", help="onde checkpoints serão gravados (mede disco)")
            s.add_argument("--quota-seconds", type=float, help="quota GPU Kaggle restante, informada pelo operador")
    sm = sub.add_parser("smoke", help="resume vs contínuo + mutações (CPU, segundos)")
    sm.add_argument("--steps", type=int, default=12)
    sm.add_argument("--resume-at", type=int, default=5)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--rtol", type=float, default=1e-12)
    sm.add_argument("--atol", type=float, default=0.0)
    sm.add_argument("--out", help="grava o relatório JSON neste caminho")
    sm.add_argument("--format", choices=("text", "json"), default="text")
    hf = sub.add_parser("verify-hf-checkpoint", help="confere checkpoint-N do HF Trainer (optimizer/scheduler/RNG/cursor)")
    hf.add_argument("path")
    hf.add_argument("--format", choices=("text", "json"), default="text")
    return p


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    if args.command in ("preflight", "check-budget"):
        job, jerr = _load(args.job, "job")
        auth, aerr = (None, None) if args.authorization is None else _load(args.authorization, "authorization")
        input_errors = [e for e in (jerr, aerr) if e]
        quota = getattr(args, "quota_seconds", None)
        if quota is not None and not is_limit(quota):
            input_errors.append({"code": "E_INPUT", "field": "quota_seconds", "message": "quota deve ser número finito >= 0"})
        if auth is not None:
            auth, extract_errors = budget.extract_authorization(auth)
            input_errors += extract_errors
        if input_errors:
            report = {"status": "REFUSED", "errors": input_errors, "warnings": []}
            _emit(out, report, args.format)
            return EXIT_REFUSED
        if args.command == "check-budget":
            report = budget.check_budget(job, auth)
        else:
            device = job.get("device") if isinstance(job, dict) else None
            if device not in budget.DEVICES:
                report = budget.check_budget(job, auth)
            else:
                adapter = adapters.make_adapter(device, workdir=args.workdir,
                                                quota_remaining_seconds=args.quota_seconds)
                report = preflight.run_preflight(job, auth, adapter)
        _emit(out, report, args.format)
        return {"ALLOW": EXIT_OK, "PASS": EXIT_OK, "BLOCKED": EXIT_BLOCKED}.get(report["status"], EXIT_REFUSED)
    if args.command == "smoke":
        report = smoke.resume_vs_continuous(args.steps, args.resume_at, args.seed, args.rtol, args.atol)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.format == "json":
            out.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        else:
            out.write("%s smoke resume vs contínuo (%ss)\n" % (report["status"], report["seconds"]))
            for k, v in report["checks"].items():
                out.write("  %s %s\n" % ("ok  " if v else "FAIL", k))
            out.write("  estado final sha256 %s\n" % report["resumed_state_sha256"])
        return EXIT_OK if report["status"] == "PASS" else EXIT_REFUSED
    if args.command == "verify-hf-checkpoint":
        report = checkpoint.verify_hf_checkpoint(args.path)
        if args.format == "json":
            out.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        else:
            out.write("%s %s faltando=%s\n" % (report["status"], report["path_name"], report["missing"]))
        return EXIT_OK if report["status"] == "PASS" else EXIT_REFUSED
    return EXIT_REFUSED
