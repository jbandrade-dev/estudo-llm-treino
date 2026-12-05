"""CLI: python -m harness.eval score|paired ... (CPU, sem rede).

Exit 0 = OK, 1 = falha/INVALID, 2 = uso (argparse).
"""

import argparse
import json
import sys

from . import paired, scorer

EXIT_OK = 0
EXIT_FAIL = 1


def _parser():
    p = argparse.ArgumentParser(prog="python -m harness.eval", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="pontua predições contra um split do manifesto (#5) com purpose=evaluate")
    s.add_argument("manifest")
    s.add_argument("split")
    s.add_argument("predictions", help="JSONL {id, response}")
    s.add_argument("--base-dir")
    s.add_argument("--out", help="grava o relatório JSON completo")
    c = sub.add_parser("paired", help="compara dois arquivos de predição no mesmo split")
    c.add_argument("manifest")
    c.add_argument("split")
    c.add_argument("pred_a")
    c.add_argument("pred_b")
    c.add_argument("--metric", default="functional",
                   choices=("functional", "action_correct", "json_valid", "exact", "safe"))
    c.add_argument("--base-dir")
    c.add_argument("--seed", type=int, default=3407)
    c.add_argument("--n-resamples", type=int, default=2000)
    c.add_argument("--out")
    return p


def _emit(obj, out_path, out):
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return text


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    from harness.data.access import DataContractError

    try:
        if args.command == "score":
            rep = scorer.score_split(args.manifest, args.split, args.predictions, base_dir=args.base_dir)
            _emit(rep, args.out, out)
            summary = {"status": rep["status"], "denominators": rep["denominators"], "rates_pct": rep["rates_pct"]}
            out.write(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            return EXIT_OK if rep["status"] == scorer.STATUS_OK else EXIT_FAIL
        ra = scorer.score_split(args.manifest, args.split, args.pred_a, base_dir=args.base_dir)
        rb = scorer.score_split(args.manifest, args.split, args.pred_b, base_dir=args.base_dir)
        if scorer.STATUS_INVALID in (ra["status"], rb["status"]):
            out.write("INVALID: predições duplicadas ou com id desconhecido\n")
            return EXIT_FAIL
        res = paired.paired_compare(scorer.binary_outcomes(ra, args.metric), scorer.binary_outcomes(rb, args.metric),
                                    n_resamples=args.n_resamples, seed=args.seed)
        res["metric"] = args.metric
        out.write(_emit(res, args.out, out))
        return EXIT_OK
    except (DataContractError, scorer.ScoringError, paired.PairingError, OSError, UnicodeDecodeError) as exc:
        out.write("FAIL: %s\n" % exc)
        return EXIT_FAIL
