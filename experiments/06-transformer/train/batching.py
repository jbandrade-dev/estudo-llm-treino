"""Fluxo de tokens de treino, amostragem determinística por passo e janelas de avaliação (sem torch).

Treino: cada documento vira `ids + [eos]` e os documentos são concatenados num único fluxo uint16. O lote do
passo `s` usa offsets sorteados por `numpy.random.default_rng([seed, s])`, então o cursor de dados é só o
número do próximo lote: retomar no passo `s` reproduz exatamente os mesmos lotes.

Avaliação: cada documento é `[bos] + ids`; cada token de `ids` é previsto exatamente uma vez, em janelas
não sobrepostas de até `seq_len` posições (a primeira janela tem o BOS como contexto, as seguintes começam
no token anterior ao primeiro alvo). Nenhum alvo é pad, BOS ou EOS, então os bytes do texto casam com os
alvos e o BPB independe do tokenizer.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

IGNORE_INDEX = -100


def build_stream(docs_ids: Iterable[Sequence[int]], eos_id: int) -> np.ndarray:
    parts = []
    for ids in docs_ids:
        parts.append(np.asarray(list(ids) + [eos_id], dtype=np.int64))
    if not parts:
        raise ValueError("nenhum documento")
    stream = np.concatenate(parts)
    if stream.min() < 0 or stream.max() > np.iinfo(np.uint16).max:
        raise ValueError("ids fora de uint16")
    return stream.astype(np.uint16)


def sample_offsets(seed: int, step: int, n_tokens: int, seq_len: int, batch_size: int) -> np.ndarray:
    """Offsets do lote do passo `step`; cada janela tem seq_len + 1 tokens."""
    high = n_tokens - seq_len - 1
    if high < 1:
        raise ValueError("fluxo menor que seq_len + 2 tokens")
    rng = np.random.default_rng([int(seed), int(step)])
    return rng.integers(0, high + 1, size=batch_size)


def make_batch(stream: np.ndarray, seed: int, step: int, seq_len: int, batch_size: int):
    """(idx, targets) int64 [B, T] do passo `step`; targets = idx deslocado de 1 (sem pad no treino)."""
    offs = sample_offsets(seed, step, len(stream), seq_len, batch_size)
    win = np.stack([stream[o:o + seq_len + 1] for o in offs]).astype(np.int64)
    return win[:, :-1], win[:, 1:]


def eval_windows(docs_ids: Sequence[Sequence[int]], bos_id: int, seq_len: int):
    """Lista de (doc_index, inp, tgt) cobrindo cada token de cada documento uma vez como alvo."""
    if seq_len < 1:
        raise ValueError("seq_len >= 1")
    out = []
    for d, ids in enumerate(docs_ids):
        seq = [bos_id] + list(ids)
        for start in range(0, len(ids), seq_len):
            tgt = seq[start + 1:start + seq_len + 1]
            inp = seq[start:start + len(tgt)]
            out.append((d, inp, tgt))
    return out


def pad_windows(windows, pad_id: int):
    """Empacota janelas de tamanhos diferentes: idx com pad_id, targets com IGNORE_INDEX."""
    T = max(len(w[1]) for w in windows)
    idx = np.full((len(windows), T), pad_id, dtype=np.int64)
    tgt = np.full((len(windows), T), IGNORE_INDEX, dtype=np.int64)
    docs = np.empty(len(windows), dtype=np.int64)
    for i, (d, inp, t) in enumerate(windows):
        idx[i, :len(inp)] = inp
        tgt[i, :len(t)] = t
        docs[i] = d
    return idx, tgt, docs
