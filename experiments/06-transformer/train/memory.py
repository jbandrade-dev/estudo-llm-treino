"""Memória estática exata do treino (pesos, gradientes, AdamW) por preset; sem torch.

Ativações dependem do kernel de atenção e do dispositivo, então não são estimadas aqui: são medidas
(RSS em CPU por `throughput`, `torch.cuda.max_memory_allocated` em GPU quando houver autorização).
"""
from __future__ import annotations

from model.config import GPTConfig, count_params


def static_train_bytes(cfg: GPTConfig, param_bytes: int = 4, adam_state_bytes: int = 4) -> dict:
    n = count_params(cfg)
    return {"params": n, "weights_bytes": n * param_bytes, "grads_bytes": n * param_bytes,
            "adamw_bytes": 2 * n * adam_state_bytes, "total_bytes": n * (2 * param_bytes + 2 * adam_state_bytes)}
