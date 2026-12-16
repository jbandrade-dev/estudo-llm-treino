"""06B (#18): own decoder-only causal transformer, 5-30M parameters.

Torch-free modules (config, numpy_ref, data_utils) import without torch, so the
CPU CI (which has no torch) can check shapes, causality, parameter counts and
loss through the NumPy reference. `model.gpt` and `model.bigram` need torch.
"""
from .config import GPTConfig, PRESETS, count_params, get_preset  # noqa: F401

__all__ = ["GPTConfig", "PRESETS", "count_params", "get_preset"]
