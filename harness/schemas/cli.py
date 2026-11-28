"""CLI: python -m harness.schemas validate-run ARQUIVO [--kind ...] [--format text|json]."""

import argparse
import json
import sys

from . import validate as v

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2  # reservado ao argparse
EXIT_PENDENTE = 3

_EXIT = {v.STATUS_OK: EXIT_OK, v.STATUS_FAIL: EXIT_FAIL, v.STATUS_PENDENTE: EXIT_PENDENTE}


def _build_parser():
    parser = argparse.ArgumentParser(prog="python -m harness.schemas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("validate-run", help="valida RunManifest, ExperimentSpec ou Review (CPU, sem rede)")
    run.add_argument("file", help="caminho do JSON")
    run.add_argument("--kind", choices=sorted(v.SCHEMA_FILES),
                     help="tipo esperado; por padrão deduzido de schema_version (padrão: run_manifest)")
    run.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _text_writer(out):
    encoding = getattr(out, "encoding", None) or "utf-8"

    def write(line):
        # Surrogate isolado ou caractere fora da codificação do stdout vira escape \uXXXX, nunca traceback.
        out.write(line.encode(encoding, "backslashreplace").decode(encoding))
    return write


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _build_parser().parse_args(argv)
    result = v.validate_file(args.file, args.kind)
    report = {
        "validator": v.VALIDATOR_VERSION,
        "error_catalog": v.ERROR_CATALOG_VERSION,
        "file": args.file,
        **result,
    }
    if args.format == "json":
        # ensure_ascii: saída ASCII serializável em qualquer stdout (inclusive surrogates); Unicode válido volta igual no parse.
        out.write(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
    else:
        write = _text_writer(out)
        write("%s %s (%s)\n" % (report["status"], args.file, report["kind"]))
        for err in report["errors"]:
            write("  %s %s: %s\n" % (err["code"], err["path"], err["message"]))
        for reason in report["pending"]:
            write("  PENDENTE: %s\n" % reason)
    return _EXIT[report["status"]]
