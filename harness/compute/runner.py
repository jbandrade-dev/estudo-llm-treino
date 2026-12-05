"""Laço de execução com limites, parada antes do limite, checkpoint, timeout suave e retry <= 1.

Política (Compute Budget): parar e checkpointar *antes* de exceder max_steps/max_tokens/max_seconds; retry
no máximo 1 e somente após diagnóstico (callback `diagnose(exc)` devolvendo texto não vazio); custo pago 0.
O limite de tempo aqui é suave (checado entre passos, com margem do passo mais lento observado). O limite
rígido de um passo travado pertence ao processo externo (`timeout` do shell/CI ou o timeout do kernel
Kaggle); `hard_timeout_seconds` é registrado para esse fim.

Resultado usa run_state do CONVENTIONS: COMPLETED (alvo atingido; não é aprovação), BLOCKED (parou num
limite de orçamento com checkpoint salvo; retomar exige nova autorização) ou FAILED (erro sem retry válido).
"""

import time

from . import checkpoint as ckpt_mod
from .budget import MAX_RETRIES_CEILING
from .numbers import is_count, is_limit


class Limits:
    def __init__(self, max_steps, max_tokens, max_seconds, max_retries=0, time_margin=1.25):
        if not (is_count(max_steps) and is_count(max_tokens) and is_limit(max_seconds) and is_count(max_retries)):
            raise ValueError("limites inválidos")
        if max_retries > MAX_RETRIES_CEILING:
            raise ValueError("max_retries acima do teto de política (%d)" % MAX_RETRIES_CEILING)
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.max_seconds = float(max_seconds)
        self.max_retries = max_retries
        self.time_margin = time_margin

    @classmethod
    def from_authorization(cls, auth):
        return cls(auth["max_steps"], auth["max_tokens"], auth["max_seconds"], auth["max_retries"])


def run(trainer, target_steps, limits, ckpt_dir, checkpoint_every=0, keep_last=2, clock=time.monotonic,
        diagnose=None, tokens_per_step=None):
    """Treina até `target_steps` (passo absoluto) respeitando `limits` *nesta* sessão.

    Retoma automaticamente do último checkpoint verificado em `ckpt_dir`, se houver. Sempre grava checkpoint
    ao parar (alvo, limite ou falha após o último passo bom).
    """
    if not is_count(target_steps):
        raise ValueError("target_steps inválido")
    t0 = clock()
    events = []
    resumed_from = None
    latest = ckpt_mod.load_latest(ckpt_dir)
    if latest is not None:
        trainer.load_state_dict(latest[0])
        resumed_from = latest[0]["step"]
        events.append({"event": "resume", "step": resumed_from})
    steps = tokens = retries = 0
    slowest = 0.0
    last_saved = resumed_from
    state, reason = None, None

    def save():
        nonlocal last_saved
        if last_saved != trainer.step_count:
            ckpt_mod.save_checkpoint(ckpt_dir, trainer.state_dict(), keep_last=keep_last)
            last_saved = trainer.step_count
            events.append({"event": "checkpoint", "step": trainer.step_count})

    while trainer.step_count < target_steps:
        next_tokens = tokens_per_step if tokens_per_step is not None else trainer.batch_size
        elapsed = clock() - t0
        if steps + 1 > limits.max_steps:
            state, reason = "BLOCKED", "max_steps=%d atingido nesta sessão" % limits.max_steps
            break
        if tokens + next_tokens > limits.max_tokens:
            state, reason = "BLOCKED", "max_tokens=%d seria excedido" % limits.max_tokens
            break
        if elapsed + slowest * limits.time_margin > limits.max_seconds:
            state, reason = "BLOCKED", "max_seconds=%s seria excedido (margem do passo mais lento)" % limits.max_seconds
            break
        s0 = clock()
        try:
            out = trainer.train_step()
        except Exception as exc:  # noqa: BLE001 — qualquer falha passa pela política de retry
            diagnosis = diagnose(exc) if diagnose else None
            if retries < limits.max_retries and isinstance(diagnosis, str) and diagnosis.strip():
                retries += 1
                events.append({"event": "retry", "step": trainer.step_count, "error": type(exc).__name__,
                               "diagnosis": diagnosis.strip()})
                restored = ckpt_mod.load_latest(ckpt_dir)
                if restored is None:
                    trainer.reset()
                else:
                    trainer.load_state_dict(restored[0])
                continue
            state = "FAILED"
            reason = "%s sem retry válido (%s)" % (type(exc).__name__,
                                                  "teto de retry atingido" if retries >= limits.max_retries
                                                  else "sem diagnóstico")
            break
        steps += 1
        tokens += out.get("tokens", next_tokens)
        slowest = max(slowest, clock() - s0)
        if checkpoint_every and trainer.step_count % checkpoint_every == 0:
            save()
    else:
        state, reason = "COMPLETED", None
    if state != "FAILED":  # em FAILED o estado em memória pode estar parcial: não é salvo
        save()
    result = {
        "run_state": state,
        "step": trainer.step_count,
        "target_steps": target_steps,
        "resumed_from": resumed_from,
        "observed": {"steps": steps, "tokens": tokens, "seconds": round(clock() - t0, 6), "retries": retries,
                     "cost": 0},
        "events": events,
        # Em FAILED o estado em memória pode conter lixo parcial (ex.: NaN): o hash vale só p/ o checkpoint.
        "state_sha256": None if state == "FAILED" else ckpt_mod.state_digest(trainer.state_dict()),
        "last_checkpoint_step": last_saved,
    }
    if reason:
        result["reason"] = reason
    return result
