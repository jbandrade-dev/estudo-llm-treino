"""CLI: python -m harness.data audit|fill-manifest|run-dataset ..."""

import argparse
import json
import sys
from pathlib import Path

from . import audit as audit_mod
from . import build, contract

EXIT_OK = 0
EXIT_FAIL = 1  # exit 2 é reservado ao argparse


def _parser():
    p = argparse.ArgumentParser(prog="python -m harness.data", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit", help="audita manifesto e arquivos (CPU, sem rede)")
    a.add_argument("manifest")
    a.add_argument("--base-dir", help="raiz dos caminhos do manifesto (padrão: raiz do repositório)")
    a.add_argument("--format", choices=("text", "json"), default="text")
    f = sub.add_parser("fill-manifest", help="preenche sha256/bytes/records/classes de um manifesto-modelo")
    f.add_argument("template")
    f.add_argument("--base-dir", help="raiz dos caminhos do manifesto (padrão: raiz do repositório)")
    f.add_argument("--out", required=True)
    r = sub.add_parser("run-dataset", help="imprime o bloco `dataset` do RunManifest v1")
    r.add_argument("manifest")
    return p


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    if args.command == "audit":
        report = audit_mod.audit(args.manifest, args.base_dir)
        if args.format == "json":
            out.write(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
        else:
            out.write("%s %s\n" % (report["status"], args.manifest))
            for e in report["errors"]:
                out.write("  %s [%s] %s\n" % (e["code"], e["where"], e["message"]))
            for w in report["warnings"]:
                out.write("  aviso %s [%s] %s\n" % (w["code"], w["where"], w["message"]))
            for lim in report["limitations"]:
                out.write("  limite: %s\n" % lim)
        return EXIT_OK if report["status"] == audit_mod.STATUS_OK else EXIT_FAIL
    if args.command == "fill-manifest":
        doc, errors = contract.load_manifest(args.template)
        if errors:
            out.write("FAIL %s\n" % errors[0]["message"])
            return EXIT_FAIL
        try:
            filled = build.fill_manifest(doc, args.base_dir or contract.discover_root(args.template))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            out.write("FAIL %s\n" % exc)
            return EXIT_FAIL
        errs = contract.validate_manifest(filled)
        if errs:
            out.write("FAIL %s: %s\n" % (errs[0]["code"], errs[0]["message"]))
            return EXIT_FAIL
        try:
            Path(args.out).write_bytes(build.dumps_manifest(filled))
        except (OSError, ValueError) as exc:
            out.write("FAIL %s\n" % exc)
            return EXIT_FAIL
        out.write("OK %s\n" % args.out)
        return EXIT_OK
    try:
        block = contract.to_run_manifest_dataset(args.manifest)
    except ValueError as exc:
        out.write("FAIL %s\n" % exc)
        return EXIT_FAIL
    out.write(json.dumps(block, indent=2, sort_keys=True) + "\n")
    return EXIT_OK
