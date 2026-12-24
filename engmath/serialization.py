"""Escrita JSONL determinística (#41).

Contrato para novos artefatos: UTF-8 sem BOM, um objeto JSON por linha
(``json.dumps(obj, ensure_ascii=False, separators=(",", ":"))``, sem
``sort_keys`` para não mudar bytes históricos), LF em toda linha, inclusive a
última. Os arquivos são abertos com ``newline="\\n"`` e ``encoding`` explícito:
sem isso o Windows traduz ``\\n`` em CRLF e usa a codificação local.

Hashes e auditoria de finais de linha ficam em ``harness.data.hashing``
(hash bruto = autoridade; hash LF-normalizado = só equivalência).
"""
from __future__ import annotations

import json

ENCODING = "utf-8"
NEWLINE = "\n"
SERIALIZATION = {"format": "jsonl", "encoding": "utf-8", "line_ending": "lf", "bom": False}


def dumps_record(obj) -> str:
    """Uma linha JSONL canônica, sem terminador."""
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if "\n" in line or "\r" in line:  # json.dumps escapa; defesa contra regressão
        raise ValueError("registro serializado contém quebra de linha literal")
    return line


def write_text_lf(path, text: str) -> None:
    """Grava texto em UTF-8 sem traduzir ``\\n`` (manifestos, relatórios)."""
    with open(path, "w", encoding=ENCODING, newline=NEWLINE) as f:
        f.write(text)
