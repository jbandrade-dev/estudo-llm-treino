"""NLL por documento do CausalLM nas janelas de `batching.eval_windows` (torch)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .batching import IGNORE_INDEX, eval_windows, pad_windows


@torch.no_grad()
def model_doc_nll(model, docs_ids, *, bos_id: int, pad_id: int, seq_len: int, batch_size: int = 16) -> list:
    """Soma da NLL (nats, float64) de cada documento; cada token do texto é alvo exatamente uma vez."""
    was = model.training
    model.eval()
    try:
        wins = eval_windows(docs_ids, bos_id, seq_len)
        wins.sort(key=lambda w: -len(w[1]))  # lotes com comprimentos parecidos
        totals = np.zeros(len(docs_ids), dtype=np.float64)
        counted = np.zeros(len(docs_ids), dtype=np.int64)
        for i in range(0, len(wins), batch_size):
            idx, tgt, docs = pad_windows(wins[i:i + batch_size], pad_id)
            logits, _ = model(torch.from_numpy(idx))
            t = torch.from_numpy(tgt)
            nll = F.cross_entropy(logits.double().reshape(-1, logits.size(-1)), t.reshape(-1),
                                  ignore_index=IGNORE_INDEX, reduction="none").reshape(t.shape)
            per_win = nll.sum(dim=1).numpy()
            n_tgt = (t != IGNORE_INDEX).sum(dim=1).numpy()
            np.add.at(totals, docs, per_win)
            np.add.at(counted, docs, n_tgt)
        expected = np.array([len(d) for d in docs_ids])
        if not np.array_equal(counted, expected):
            raise AssertionError("cobertura de alvos divergente")
        if not np.all(np.isfinite(totals)):
            raise FloatingPointError("NLL não finita")
        return [float(x) for x in totals]
    finally:
        model.train(was)


def mean_loss(doc_nll, docs_ids) -> float:
    n = sum(len(d) for d in docs_ids)
    return math.fsum(doc_nll) / n
