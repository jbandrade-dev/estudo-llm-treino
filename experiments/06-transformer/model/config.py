"""Model configuration, presets and an exact, torch-free parameter count."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

POS_KINDS = ("learned", "rope")


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    d_model: int
    n_layer: int
    n_head: int
    max_seq_len: int
    n_kv_head: Optional[int] = None  # None -> n_head (plain MHA); < n_head -> GQA
    d_ff: Optional[int] = None  # None -> 4 * d_model
    dropout: float = 0.0
    pos: str = "learned"  # "learned" absolute embeddings or "rope"
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_layer", "n_head", "max_seq_len"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        kv = self.kv_heads
        if not isinstance(kv, int) or kv <= 0 or self.n_head % kv:
            raise ValueError("n_kv_head must be a positive divisor of n_head")
        if self.ffn_dim <= 0:
            raise ValueError("d_ff must be positive")
        if self.pos not in POS_KINDS:
            raise ValueError(f"pos must be one of {POS_KINDS}")
        if self.pos == "rope" and self.head_dim % 2:
            raise ValueError("rope needs an even head_dim")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def kv_heads(self) -> int:
        return self.n_head if self.n_kv_head is None else self.n_kv_head

    @property
    def ffn_dim(self) -> int:
        return 4 * self.d_model if self.d_ff is None else self.d_ff

    def replace(self, **changes) -> "GPTConfig":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def param_shapes(cfg: GPTConfig) -> dict[str, tuple[int, ...]]:
    """Name -> shape for every trainable tensor, same names as the torch state_dict.

    With tied embeddings the head reuses tok_emb.weight and has no entry.
    """
    D, V, F = cfg.d_model, cfg.vocab_size, cfg.ffn_dim
    kv = cfg.kv_heads * cfg.head_dim
    shapes: dict[str, tuple[int, ...]] = {"tok_emb.weight": (V, D)}
    if cfg.pos == "learned":
        shapes["pos_emb.weight"] = (cfg.max_seq_len, D)
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        shapes[p + "norm1.weight"] = (D,)
        shapes[p + "attn.q_proj.weight"] = (D, D)
        shapes[p + "attn.k_proj.weight"] = (kv, D)
        shapes[p + "attn.v_proj.weight"] = (kv, D)
        shapes[p + "attn.o_proj.weight"] = (D, D)
        shapes[p + "norm2.weight"] = (D,)
        shapes[p + "mlp.up.weight"] = (F, D)
        shapes[p + "mlp.down.weight"] = (D, F)
    shapes["norm_f.weight"] = (D,)
    if not cfg.tie_embeddings:
        shapes["lm_head.weight"] = (V, D)
    return shapes


def count_params(cfg: GPTConfig, *, exclude_embeddings: bool = False) -> int:
    """Exact count of distinct trainable parameters (tied weights counted once)."""
    total = 0
    for name, shape in param_shapes(cfg).items():
        if exclude_embeddings and name in ("tok_emb.weight", "pos_emb.weight"):
            continue
        n = 1
        for s in shape:
            n *= s
        total += n
    return total


# vocab 8192 is the default assumed for the #17 tokenizer; any vocab works.
DEFAULT_VOCAB = 8192

PRESETS: dict[str, GPTConfig] = {
    # CPU test size: byte tokenizer fixture (256 bytes + 3 specials).
    "tiny": GPTConfig(vocab_size=259, d_model=64, n_layer=2, n_head=4, max_seq_len=64),
    "s5m": GPTConfig(vocab_size=DEFAULT_VOCAB, d_model=256, n_layer=6, n_head=4, max_seq_len=512),
    "m15m": GPTConfig(vocab_size=DEFAULT_VOCAB, d_model=384, n_layer=8, n_head=6, max_seq_len=512),
    "l30m": GPTConfig(
        vocab_size=DEFAULT_VOCAB, d_model=512, n_layer=8, n_head=8, n_kv_head=4, max_seq_len=512
    ),
}


def get_preset(name: str, **overrides) -> GPTConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    cfg = PRESETS[name]
    return cfg.replace(**overrides) if overrides else cfg
