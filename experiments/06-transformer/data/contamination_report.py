"""Relatório de contaminação da trilha 06 (issue #17), CPU, sem rede.

Mede sobreposição de n-gramas de palavras (n=13 entre splits do mesmo corpus,
n=8 contra o EngMath-01) e grava ``reports/06a_data_report.json``.

    python -m engmath.generate --out /tmp/engmath_data --seed 3407
    python experiments/06-transformer/data/contamination_report.py --engmath-dir /tmp/engmath_data

Ler test/val aqui é avaliação (sem ajuste de nada); o EngMath-01 é gerado
localmente e não é versionado (ver data/README.md da raiz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CORPORA = ("general", "technical")
SPLITS = ("train", "val", "test")
_WORD = re.compile(r"\w+")


def grams(text: str, n: int) -> set[str]:
    w = _WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def load(corpus: str, split: str) -> list[str]:
    return [json.loads(line)["text"] for line in (HERE / corpus / ("%s.jsonl" % split)).read_text(encoding="utf-8").splitlines()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engmath-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    report = {"method": "sobreposição exata de n-gramas de palavras (\\w+, minúsculas)", "within_corpus": {}, "cross_corpus": {}}
    texts = {(c, s): load(c, s) for c in CORPORA for s in SPLITS}
    for c in CORPORA:
        train13 = set().union(*(grams(t, 13) for t in texts[(c, "train")]))
        for s in ("val", "test"):
            g = set().union(*(grams(t, 13) for t in texts[(c, s)]))
            report["within_corpus"]["%s/%s_vs_train" % (c, s)] = {"n": 13, "grams": len(g), "shared_with_train": len(g & train13)}
    exact_general = {t for s in SPLITS for t in texts[("general", s)]}
    exact_technical = {t for s in SPLITS for t in texts[("technical", s)]}
    report["cross_corpus"]["exact_text_shared"] = len(exact_general & exact_technical)
    if args.engmath_dir is not None:
        ours = set()
        for k, ts in texts.items():
            for t in ts:
                ours |= grams(t, 8)
        em = {}
        for s in ("train", "val", "test", "stress"):
            p = args.engmath_dir / ("%s.jsonl" % s)
            raw = p.read_bytes()
            g = set().union(*(grams(line, 8) for line in raw.decode("utf-8").splitlines()))
            em[s] = {"sha256": hashlib.sha256(raw).hexdigest(), "grams": len(g), "shared_with_06_corpora": len(g & ours)}
        report["engmath01_seed3407"] = {"n": 8, "splits": em}
    out = HERE / "reports" / "06a_data_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
