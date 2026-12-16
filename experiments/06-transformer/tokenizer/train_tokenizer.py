"""Treina o BPE byte-level da trilha 06 só nos splits train (issue #17).

    python experiments/06-transformer/tokenizer/train_tokenizer.py

Lê os splits por ``harness.data.access.open_split`` (purpose="train" para o
treino; val/test só com purpose="validate"/"evaluate", apenas para medir
bytes/token, nunca para ajustar merges). Grava ``artifacts/bpe8k.json`` e
``reports/06a_tokenizer_report.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = HERE.parents[2]
for p in (str(REPO), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness.data import access  # noqa: E402
from tokenizer.bpe import FIRST_MERGE_ID, train_bpe  # noqa: E402

VOCAB_SIZE = 8192
DATA_REL = "experiments/06-transformer/data"
CORPORA = {
    "general": "%s/general/manifest.json" % DATA_REL,
    "technical": "%s/technical/manifest.json" % DATA_REL,
}
EVAL_PURPOSE = {"val": "validate", "test": "evaluate"}
# Amostras técnicas para o relatório (não entram no treino).
TECH_PROBES = [
    "σ = F/A = 12,5 MPa; ΔL = α·L₀·ΔT ≤ 0,3 mm; Ø25 ± 0,1 mm; 90° e 3×10⁻⁶ /°C.",
    '{"largura_mm": 600, "altura_mm": 450, "espessura_mm": 18}',
    "E = ½·C·V² com C = 4,7 μF e R = 220 Ω; √(a² + b²) ≈ 3,1416·π",
    "MAIÚSCULAS, minúsculas e CamelCase: AçãoCoração, NBR-6118, x_max_mm",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    p = path.resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:  # --out fora do repositório
        return str(p)


def load(manifest_rel: str, split: str, purpose: str) -> list[str]:
    return [r["text"] for r in access.open_split(REPO / manifest_rel, split, purpose=purpose)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    ap.add_argument("--out", type=Path, default=HERE / "artifacts" / "bpe8k.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    train_texts = []
    sources = {}
    for name, rel in CORPORA.items():
        texts = load(rel, "train", "train")
        train_texts.extend(texts)
        doc = json.loads((REPO / rel).read_text(encoding="utf-8"))
        tr = next(s for s in doc["splits"] if s["name"] == "train")
        sources[name] = {"dataset_id": doc["dataset_id"], "manifest": rel, "manifest_sha256": sha256_file(REPO / rel), "train_split_sha256": tr["sha256"],
                         "train_records": len(texts)}
    tok = train_bpe(train_texts, args.vocab_size)
    t_train = time.time() - t0
    tok.metadata = {
        "issue": 17,
        "trained_on": "train splits only",
        "sources": sources,
        "vocab_size_requested": args.vocab_size,
        "python": platform.python_version(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    art_sha = tok.save(args.out)

    stats = {}
    used = Counter()
    for name, rel in CORPORA.items():
        for split, purpose in (("train", "train"), ("val", "validate"), ("test", "evaluate")):
            texts = load(rel, split, purpose)
            n_bytes = n_tok = n_chars = 0
            roundtrip_fail = 0
            for t in texts:
                ids = tok.encode(t)
                if tok.decode(ids) != t:
                    roundtrip_fail += 1
                n_bytes += len(t.encode("utf-8"))
                n_chars += len(t)
                n_tok += len(ids)
                if split == "train":
                    used.update(ids)
            stats["%s/%s" % (name, split)] = {
                "records": len(texts), "bytes": n_bytes, "chars": n_chars, "tokens": n_tok,
                "bytes_per_token": n_bytes / n_tok, "chars_per_token": round(n_chars / n_tok, 4),
                "roundtrip_failures": roundtrip_fail,
            }
    probes = []
    for p in TECH_PROBES:
        ids = tok.encode(p)
        probes.append({"text": p, "tokens": len(ids), "bytes_per_token": round(len(p.encode("utf-8")) / len(ids), 4),
                       "roundtrip": tok.decode(ids) == p,
                       "pieces": [tok.token_bytes(i).decode("utf-8", "backslashreplace") for i in ids]})
    trained_on = [{"dataset_id": s["dataset_id"], "split": "train", "role": "train", "sha256": s["train_split_sha256"]}
                  for s in sources.values()]
    metrics = {}
    for key, v in stats.items():
        name, split = key.split("/")
        metrics.setdefault(sources[name]["dataset_id"], {})[split] = {
            "bytes": v["bytes"], "tokens": v["tokens"], "bytes_per_token": v["bytes_per_token"]}
    merged_used = sum(1 for i in range(FIRST_MERGE_ID, tok.vocab_size) if used[i] > 0)
    report = {
        "artifact_path": _rel(args.out),
        "trained_on": trained_on,
        "metrics": metrics,
        "artifact_sha256": art_sha,
        "vocab_size": tok.vocab_size,
        "merges": len(tok.merges),
        "train_seconds": round(t_train, 1),
        "sources": sources,
        "splits": stats,
        "coverage": {
            "merged_tokens_used_in_train": merged_used,
            "merged_tokens_total": len(tok.merges),
            "byte_tokens_used_in_train": sum(1 for i in range(3, FIRST_MERGE_ID) if used[i] > 0),
        },
        "technical_probes": probes,
        "notes": "bytes_per_token de val/test é só medida de compressão (sem ajuste); o tokenizer é lossless por construção (byte-level).",
    }
    rep_path = HERE / "reports" / "06a_tokenizer_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_bytes((json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"artifact_sha256": art_sha, "train_seconds": report["train_seconds"],
                      "bpt": {k: v["bytes_per_token"] for k, v in stats.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
