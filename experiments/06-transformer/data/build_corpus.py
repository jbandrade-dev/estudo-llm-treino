"""Monta o corpus geral PT-BR da trilha 06 (issue #17) a partir do pacote NLTK
``machado`` (Machado de Assis, Obra Completa, domínio público).

Determinístico e offline: recebe o zip já baixado e confere o SHA-256 fixado.

    curl -sSfo /tmp/machado.zip https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/machado.zip
    python experiments/06-transformer/data/build_corpus.py --zip /tmp/machado.zip

Transformações (versão ``machado-ptbr/1``), todas registradas no manifesto:
1. Só as categorias ``romance`` e ``contos`` (obra original em prosa; sem
   traduções, crônica, crítica, teatro e poesia, para manter o corpus pequeno).
2. Decodifica cp1252, CRLF -> LF, NBSP -> espaço, NFC. Caixa, pontuação e
   ortografia da edição (pré-Acordo de 1990) são preservadas.
3. Remove o cabeçalho de catálogo (linha de catálogo, título, "Texto-fonte",
   referência da edição, "Publicado originalmente ...").
4. Desfaz a quebra de linha rígida dentro de parágrafos (linhas unidas por um
   espaço); parágrafos separados por linha em branco.
5. Dedup exata global de parágrafos com >= 80 caracteres na forma normalizada
   da auditoria (#5), mantendo a primeira ocorrência na ordem dos arquivos.
6. Split por documento (arquivo = obra), estratificado por categoria, pela
   ordem de sha256("machado-ptbr/1:" + doc_id): ~10% test, ~10% val, resto train.
7. Registros = blocos de parágrafos consecutivos com até ~2000 caracteres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from harness.data.audit import normalize_text  # noqa: E402

ZIP_SHA256 = "772463b1553c1b0ff1fc0360768b31f59b488f7a52d44cc92c3e31ca289acce9"
ZIP_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/machado.zip"
INDEX_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml"
TRANSFORM_VERSION = "machado-ptbr/1"
CATEGORIES = ("romance", "contos")
DEDUP_MIN_CHARS = 80
CHUNK_CHARS = 2000
OUT_DIR = HERE / "general"
REL_OUT = "experiments/06-transformer/data/general"
_HEADER_END = re.compile(r"^Publicado originalmente", re.IGNORECASE)
_HEADER_SOURCE = re.compile(r"^Texto(-fonte| de referência)", re.IGNORECASE)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def clean_text(raw: bytes) -> str:
    t = raw.decode("cp1252")
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    return unicodedata.normalize("NFC", t)


def paragraphs(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n[ \t]*\n", text):
        lines = [ln.strip() for ln in block.split("\n")]
        para = " ".join(ln for ln in lines if ln)
        para = re.sub(r"[ \t]+", " ", para).strip()
        if para:
            out.append(para)
    return out


def strip_header(paras: list[str]) -> tuple[list[str], bool]:
    """Remove o cabeçalho de catálogo. Devolve (parágrafos, achou_fim_do_cabeçalho)."""
    for i, p in enumerate(paras[:15]):
        if _HEADER_END.match(p):
            return paras[i + 1:], True
    for i, p in enumerate(paras[:10]):
        if _HEADER_SOURCE.match(p):
            # sem "Publicado originalmente": corta a fonte e a referência seguinte
            return paras[i + 2:], False
    return paras[2:], False  # linha de catálogo + título


def chunk(paras: list[str], limit: int = CHUNK_CHARS) -> list[str]:
    chunks, cur, size = [], [], 0
    for p in paras:
        if cur and size + len(p) + 1 > limit:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(p)
        size += len(p) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def split_of(doc_ids: list[str]) -> dict[str, str]:
    order = sorted(doc_ids, key=lambda d: hashlib.sha256((TRANSFORM_VERSION + ":" + d).encode()).hexdigest())
    n = len(order)
    n_test = max(1, round(n * 0.10))
    n_val = max(1, round(n * 0.10))
    out = {}
    for i, d in enumerate(order):
        out[d] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def build(zip_path: Path, out_dir: Path) -> dict:
    raw_zip = zip_path.read_bytes()
    got = sha256_bytes(raw_zip)
    if got != ZIP_SHA256:
        raise SystemExit("sha256 do zip %s != fixado %s" % (got, ZIP_SHA256))
    zf = zipfile.ZipFile(zip_path)
    docs = []  # (doc_id, category, title, paragraphs, source_sha256)
    header_miss = []
    for name in sorted(zf.namelist()):
        parts = name.split("/")
        if len(parts) != 3 or parts[0] != "machado" or parts[1] not in CATEGORIES or not parts[2].endswith(".txt"):
            continue
        data = zf.read(name)
        text = clean_text(data)
        paras = paragraphs(text)
        title = paras[1] if len(paras) > 1 else parts[2]
        body, ok = strip_header(paras)
        if not ok:
            header_miss.append(parts[2])
        doc_id = "%s/%s" % (parts[1], parts[2][:-4])
        docs.append((doc_id, parts[1], title, body, sha256_bytes(data)))
    seen: set[str] = set()
    removed = 0
    deduped = []
    for doc_id, cat, title, body, src in docs:
        keep = []
        for p in body:
            key = normalize_text(p)
            if len(key) >= DEDUP_MIN_CHARS:
                if key in seen:
                    removed += 1
                    continue
                seen.add(key)
            keep.append(p)
        deduped.append((doc_id, cat, title, keep, src))
    assignment = {}
    for cat in CATEGORIES:
        assignment.update(split_of([d[0] for d in deduped if d[1] == cat]))
    rows = {"train": [], "val": [], "test": []}
    doc_table = []
    empty_docs = []
    for doc_id, cat, title, keep, src in deduped:
        chunks = chunk(keep)
        if not chunks:
            empty_docs.append(doc_id)
            continue
        split = assignment[doc_id]
        for i, c in enumerate(chunks):
            rows[split].append({"id": "%s#%04d" % (doc_id, i), "doc": doc_id, "category": cat, "text": c})
        doc_table.append({"doc": doc_id, "category": cat, "title": title, "split": split, "records": len(chunks),
                          "chars": sum(len(c) for c in chunks), "source_sha256": src})
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rs)
        (out_dir / ("%s.jsonl" % split)).write_bytes(payload.encode("utf-8"))
    report = {
        "transform_version": TRANSFORM_VERSION,
        "source": {"url": ZIP_URL, "sha256": ZIP_SHA256, "index_url": INDEX_URL, "license_in_index": "Public Domain"},
        "categories": list(CATEGORIES),
        "documents": len(doc_table),
        "documents_empty_after_dedup": empty_docs,
        "header_end_not_found": header_miss,
        "dedup": {"min_normalized_chars": DEDUP_MIN_CHARS, "paragraphs_removed": removed},
        "chunk_chars": CHUNK_CHARS,
        "doc_table": doc_table,
    }
    (out_dir / "build_report.json").write_bytes(
        (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    rep = build(args.zip, args.out)
    print(json.dumps({k: rep[k] for k in ("documents", "dedup", "header_end_not_found")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
