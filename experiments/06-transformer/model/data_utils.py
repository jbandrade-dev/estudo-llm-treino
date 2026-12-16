"""Tokenizer protocol shared with #17 and a local byte-level fixture tokenizer.

Agreed with #17 (16/12/2026): pad_id=0, bos_id=1, eos_id=2, raw bytes at 3..258,
BPE merges after that; ids in [0, vocab_size); encode adds no BOS/EOS;
decode(encode(x)) == x. The model depends only on vocab_size. Nothing here
imports from experiments/06-transformer/tokenizer/.
"""
from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

IGNORE_INDEX = -100


@runtime_checkable
class TokenizerProtocol(Protocol):
    vocab_size: int
    pad_id: Optional[int]
    bos_id: Optional[int]
    eos_id: Optional[int]

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class ByteTokenizer:
    """Test fixture: one token per UTF-8 byte, same special-id layout as #17."""

    pad_id = 0
    bos_id = 1
    eos_id = 2
    offset = 3
    vocab_size = 259

    def encode(self, text: str) -> list[int]:
        return [b + self.offset for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int]) -> str:
        out = bytearray()
        for i in ids:
            i = int(i)
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} out of range")
            if i >= self.offset:
                out.append(i - self.offset)
        return out.decode("utf-8")


def shift_targets(ids, pad_id: Optional[int] = None):
    """Next-token pairs: idx = ids[..., :-1], targets = ids[..., 1:].

    Positions whose target is pad_id become IGNORE_INDEX. Works on lists,
    NumPy arrays and torch tensors (returns the same kind for arrays/tensors).
    """
    if isinstance(ids, (list, tuple)):
        ids = np.asarray(ids)
    if ids.shape[-1] < 2:
        raise ValueError("need at least 2 tokens to form a next-token pair")
    idx = ids[..., :-1]
    targets = ids[..., 1:].clone() if hasattr(ids, "clone") else ids[..., 1:].copy()
    if pad_id is not None:
        targets[targets == pad_id] = IGNORE_INDEX
    return idx, targets
