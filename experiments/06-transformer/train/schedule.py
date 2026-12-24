"""Learning rate com warmup linear e decaimento cosseno até min_ratio * base_lr (função pura do passo)."""
from __future__ import annotations

import math


def lr_at(step: int, base_lr: float, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    """LR usado no passo `step` (0-based). Depois de total_steps fica em min_ratio * base_lr."""
    if step < 0 or warmup_steps < 0 or total_steps <= 0 or not 0.0 <= min_ratio <= 1.0 or base_lr < 0:
        raise ValueError("parâmetros de schedule inválidos")
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    span = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / span)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
