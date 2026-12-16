"""Bigram baseline: logits for the next token depend only on the current token."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_utils import IGNORE_INDEX
from .gpt import _loss_dtype


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.table.weight, 0.0, 0.02)  # near-uniform at init: loss ~ ln(V)

    def num_params(self) -> int:
        return self.table.weight.numel()

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        logits = self.table(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size).to(_loss_dtype(logits)), targets.reshape(-1), ignore_index=IGNORE_INDEX
            )
        return logits, loss
