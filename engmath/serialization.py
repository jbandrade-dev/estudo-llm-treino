"""Serialização JSONL determinística e auditoria de finais de linha (#41).

Contrato de escrita (novos artefatos): UTF-8 sem BOM, um objeto JSON por linha,
``json.dumps(obj, ensure_ascii=False, separators=(",", ":"))``, terminador LF
(``\\n``) em todas as linhas, inclusive a última. O arquivo é aberto com
``newline="\\n"`` para que o Python não traduza ``\\n`` em ``os.linesep``
(no Windows, ``open("w")`` sem ``newline`` grava CRLF).

Auditoria: ``sha256_raw`` é o hash dos bytes como estão no disco e é o único
que vale como evidência. ``sha256_lf_normalized`` converte CRLF e CR isolado em
LF e garante um LF final, servindo apenas para afirmar *equivalência após
normalização*; ele nunca substitui o hash bruto registrado.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

ENCODING = "utf-8"
NEWLINE = "\n"


def dumps_record(obj) -> str:
    """Uma linha JSONL canônica, sem terminador."""
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if "\n" in line or "\r" in line:  # json.dumps escapa; defesa contra regressão
        raise ValueError("registro serializado contém quebra de linha literal")
    return line


def write_jsonl(path, records: Iterable) -> int:
    """Grava ``records`` em ``path`` no contrato UTF-8 + LF. Retorna nº de linhas."""
    n = 0
    with open(path, "w", encoding=ENCODING, newline=NEWLINE) as f:
        for obj in records:
            f.write(dumps_record(obj) + NEWLINE)
            n += 1
    return n


def write_text_lf(path, text: str) -> None:
    """Grava texto em UTF-8 sem traduzir ``\\n`` (manifestos, relatórios)."""
    with open(path, "w", encoding=ENCODING, newline=NEWLINE) as f:
        f.write(text)


def sha256_raw(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_lf(data: bytes) -> bytes:
    """CRLF e CR isolado viram LF; acrescenta LF final se faltar (arquivo não vazio)."""
    out = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if out and not out.endswith(b"\n"):
        out += b"\n"
    return out


def sha256_lf_normalized(data: bytes) -> str:
    return hashlib.sha256(normalize_lf(data)).hexdigest()


def line_ending_profile(data: bytes) -> dict:
    """Descreve o formato efetivo dos bytes.

    ``style``: ``"lf"``, ``"crlf"``, ``"cr"``, ``"mixed"`` ou ``"none"`` (sem
    terminador algum). ``final_newline``: se o último byte encerra uma linha.
    """
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    cr = data.count(b"\r") - crlf
    kinds = [k for k, c in (("lf", lf), ("crlf", crlf), ("cr", cr)) if c]
    style = kinds[0] if len(kinds) == 1 else ("none" if not kinds else "mixed")
    return {
        "style": style,
        "lf": lf,
        "crlf": crlf,
        "cr": cr,
        "final_newline": data.endswith(b"\n") or data.endswith(b"\r"),
        "bom": data.startswith(b"\xef\xbb\xbf"),
    }


def is_canonical(data: bytes) -> bool:
    """Bytes já no contrato: UTF-8 válido, sem BOM, só LF, LF final (ou vazio)."""
    if not data:
        return True
    p = line_ending_profile(data)
    if p["bom"] or p["style"] != "lf" or not p["final_newline"]:
        return False
    try:
        data.decode(ENCODING)
    except UnicodeDecodeError:
        return False
    return True


def describe_file(path) -> dict:
    """Ficha de auditoria: bytes, hash bruto, hash normalizado e formato."""
    data = Path(path).read_bytes()
    return {
        "bytes": len(data),
        "sha256": sha256_raw(data),
        "sha256_lf_normalized": sha256_lf_normalized(data),
        "line_endings": line_ending_profile(data),
        "canonical": is_canonical(data),
    }
