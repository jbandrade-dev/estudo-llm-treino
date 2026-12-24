"""Baselines triviais por contagem no mesmo tokenizer: uniforme, unigrama e bigrama (sem torch).

Ajustados só no fluxo de treino. Unigrama com add-alpha sobre o vocabulário inteiro; bigrama com suavização
de Dirichlet para o unigrama: p(w|v) = (c(v,w) + k·p_uni(w)) / (c(v) + k). No início do documento o contexto
é o BOS (que nunca aparece no fluxo de treino, então cai no unigrama). Devolvem a soma da NLL (nats) por
documento sobre exatamente os mesmos alvos que o modelo (todo token do texto, sem BOS/EOS).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class UniformLM:
    name = "uniform"

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def doc_nll(self, ids: Sequence[int]) -> float:
        return len(ids) * math.log(self.vocab_size)


class UnigramLM:
    name = "unigram"

    def __init__(self, stream: np.ndarray, vocab_size: int, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha > 0")
        counts = np.bincount(np.asarray(stream, dtype=np.int64), minlength=vocab_size).astype(np.float64)
        if counts.shape[0] != vocab_size:
            raise ValueError("id fora do vocabulário")
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.prob = (counts + alpha) / (counts.sum() + alpha * vocab_size)
        self.logp = np.log(self.prob)

    def doc_nll(self, ids: Sequence[int]) -> float:
        ids = np.asarray(ids, dtype=np.int64)
        return float(-self.logp[ids].sum()) if ids.size else 0.0


class BigramLM:
    name = "bigram"

    def __init__(self, stream: np.ndarray, vocab_size: int, k: float = 10.0, unigram: UnigramLM | None = None):
        if k <= 0:
            raise ValueError("k > 0")
        s = np.asarray(stream, dtype=np.int64)
        self.vocab_size = vocab_size
        self.k = k
        self.unigram = unigram or UnigramLM(s, vocab_size)
        pair = s[:-1] * vocab_size + s[1:]
        keys, cnt = np.unique(pair, return_counts=True)
        self._pair_keys = keys
        self._pair_cnt = cnt.astype(np.float64)
        self._ctx_cnt = np.bincount(s[:-1], minlength=vocab_size).astype(np.float64)

    def _pair_count(self, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
        q = prev * self.vocab_size + nxt
        pos = np.searchsorted(self._pair_keys, q)
        pos = np.minimum(pos, len(self._pair_keys) - 1)
        hit = self._pair_keys[pos] == q
        return np.where(hit, self._pair_cnt[pos], 0.0)

    def doc_nll(self, ids: Sequence[int], bos_id: int = 1) -> float:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size == 0:
            return 0.0
        prev = np.concatenate([[bos_id], ids[:-1]])
        c_pair = self._pair_count(prev, ids)
        c_ctx = self._ctx_cnt[prev]
        p = (c_pair + self.k * self.unigram.prob[ids]) / (c_ctx + self.k)
        return float(-np.log(p).sum())
