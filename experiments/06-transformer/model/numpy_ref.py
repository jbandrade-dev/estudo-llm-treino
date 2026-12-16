"""Pure NumPy reference forward pass and loss (no torch).

Same math and parameter names as `model.gpt.CausalLM`, written for clarity, not
speed. CI has no torch, so this is what the CPU CI exercises: causality,
shapes, parameter count and loss. Locally, a torch test checks numerical parity
between the two implementations in float64.
"""
from __future__ import annotations

import math

import numpy as np

from .config import GPTConfig, param_shapes


def init_params_numpy(cfg: GPTConfig, seed: int = 0, dtype=np.float64) -> dict[str, np.ndarray]:
    """Random parameters with the torch init scheme (N(0, 0.02), scaled residual projections)."""
    rng = np.random.default_rng(seed)
    resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
    params: dict[str, np.ndarray] = {}
    for name, shape in param_shapes(cfg).items():
        if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name == "norm_f.weight":
            params[name] = np.ones(shape, dtype=dtype)
        elif name.endswith("o_proj.weight") or name.endswith("mlp.down.weight"):
            params[name] = rng.normal(0.0, resid_std, size=shape).astype(dtype)
        else:
            params[name] = rng.normal(0.0, 0.02, size=shape).astype(dtype)
    return params


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def rope_cache(head_dim: int, T: int, base: float, dtype=np.float64):
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.outer(np.arange(T, dtype=np.float64), inv_freq)  # [T, hd/2]
    ang = np.concatenate([ang, ang], axis=-1)  # [T, hd]
    return np.cos(ang).astype(dtype), np.sin(ang).astype(dtype)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: [B, H, T, hd]; rotate-half convention."""
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rot * sin


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def forward_numpy(params: dict[str, np.ndarray], cfg: GPTConfig, idx) -> np.ndarray:
    """idx: int array [B, T] -> logits [B, T, V] (dropout is never applied here)."""
    idx = np.asarray(idx)
    if idx.ndim != 2:
        raise ValueError("idx must be [B, T]")
    B, T = idx.shape
    if T > cfg.max_seq_len:
        raise ValueError(f"sequence length {T} exceeds max_seq_len {cfg.max_seq_len}")
    if idx.size and (idx.min() < 0 or idx.max() >= cfg.vocab_size):
        raise ValueError("token id out of range")
    H, KV, hd = cfg.n_head, cfg.kv_heads, cfg.head_dim
    x = params["tok_emb.weight"][idx]
    if cfg.pos == "learned":
        x = x + params["pos_emb.weight"][:T][None]
    else:
        cos, sin = rope_cache(hd, T, cfg.rope_base, x.dtype)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        h = rms_norm(x, params[p + "norm1.weight"], cfg.norm_eps)
        q = (h @ params[p + "attn.q_proj.weight"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        k = (h @ params[p + "attn.k_proj.weight"].T).reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
        v = (h @ params[p + "attn.v_proj.weight"].T).reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
        if cfg.pos == "rope":
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if KV != H:
            k = np.repeat(k, H // KV, axis=1)
            v = np.repeat(v, H // KV, axis=1)
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hd)
        att = np.where(mask, -np.inf, att)
        y = _softmax(att, axis=-1) @ v  # [B, H, T, hd]
        y = y.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
        x = x + y @ params[p + "attn.o_proj.weight"].T
        h = rms_norm(x, params[p + "norm2.weight"], cfg.norm_eps)
        x = x + gelu_tanh(h @ params[p + "mlp.up.weight"].T) @ params[p + "mlp.down.weight"].T
    x = rms_norm(x, params["norm_f.weight"], cfg.norm_eps)
    head = params["tok_emb.weight"] if cfg.tie_embeddings else params["lm_head.weight"]
    return x @ head.T


def cross_entropy_numpy(logits, targets, ignore_index: int = -100) -> float:
    """Mean token cross-entropy over positions whose target != ignore_index."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    V = logits.shape[-1]
    flat = logits.reshape(-1, V)
    t = targets.reshape(-1)
    keep = t != ignore_index
    if not np.any(keep):
        raise ValueError("no target positions to score")
    flat, t = flat[keep], t[keep]
    m = flat.max(axis=-1, keepdims=True)
    logz = (m + np.log(np.exp(flat - m).sum(axis=-1, keepdims=True)))[:, 0]
    return float(np.mean(logz - flat[np.arange(t.size), t]))
