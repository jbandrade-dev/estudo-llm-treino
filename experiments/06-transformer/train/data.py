"""Corpora da #17 lidos pelo contrato da #5 (`harness.data.access.open_split`) e tokenizados (sem torch).

`train` e `val` só com purpose train/validate; `test` (holdout) só com purpose="evaluate", e este módulo
recusa usar `test` para montar fluxo de treino.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from harness.data import access

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
CORPORA = {
    "general": "experiments/06-transformer/data/general/manifest.json",
    "technical": "experiments/06-transformer/data/technical/manifest.json",
}
PURPOSE = {"train": "train", "val": "validate", "test": "evaluate"}


@dataclass
class Split:
    corpus: str
    split: str
    ids: list = field(default_factory=list)       # ids dos registros
    texts: list = field(default_factory=list)
    tokens: list = field(default_factory=list)    # list[list[int]]
    sha256: str = ""                              # hash dos textos na ordem lida

    @property
    def n_tokens(self) -> int:
        return sum(len(t) for t in self.tokens)

    @property
    def n_bytes(self) -> int:
        return sum(len(t.encode("utf-8")) for t in self.texts)


def load_split(corpus: str, split: str, tokenizer, *, purpose: str | None = None) -> Split:
    if corpus not in CORPORA or split not in PURPOSE:
        raise KeyError("corpus/split desconhecido: %s/%s" % (corpus, split))
    purpose = purpose or PURPOSE[split]
    records = access.open_split(REPO / CORPORA[corpus], split, purpose=purpose, base_dir=REPO)
    out = Split(corpus=corpus, split=split)
    h = hashlib.sha256()
    for r in records:
        text = r["text"]
        out.ids.append(r["id"])
        out.texts.append(text)
        out.tokens.append(tokenizer.encode(text))
        h.update(text.encode("utf-8"))
        h.update(b"\x00")
    out.sha256 = h.hexdigest()
    return out


def training_docs(splits) -> list:
    """Documentos tokenizados para o fluxo de treino; recusa qualquer split que não seja train."""
    docs = []
    for s in splits:
        if s.split != "train":
            raise ValueError("fluxo de treino só aceita split train (recebido %s/%s)" % (s.corpus, s.split))
        docs.extend(s.tokens)
    return docs
