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


RUNNER_KEY = "x-runner"  # consumo acumulado gravado junto do estado do treinador


def trainer_state(state):
    """Estado do treinador sem a contabilidade do runner (para comparar com um state_dict)."""
    return {k: v for k, v in state.items() if k != RUNNER_KEY}


def _consumed_from(state):
    data = state.get(RUNNER_KEY) if isinstance(state, dict) else None
    if data is None:
        return {"steps": 0, "tokens": 0, "seconds": 0.0, "retries": 0}
    if not (isinstance(data, dict) and all(is_count(data.get(k)) for k in ("steps", "tokens", "retries"))
            and is_limit(data.get("seconds"))):
        raise ckpt_mod.CheckpointError("E_CKPT_STATE", "contabilidade %s inválida" % RUNNER_KEY)
    return {"steps": data["steps"], "tokens": data["tokens"], "seconds": float(data["seconds"]),
            "retries": data["retries"]}


def run(trainer, target_steps, limits, ckpt_dir, checkpoint_every=0, keep_last=2, clock=time.monotonic,
        diagnose=None, tokens_per_step=None):
    """Treina até `target_steps` (passo absoluto) respeitando `limits` sobre o consumo ACUMULADO da corrida.

    Retoma do último checkpoint verificado em `ckpt_dir`, se houver, inclusive o consumo já gasto em sessões
    anteriores (`x-runner`): repetir a mesma autorização não renova o orçamento; continuar exige
    autorização com limites maiores. Grava checkpoint ao parar, exceto quando um passo falhou (estado parcial).
    Se um passo consumir mais do que o previsto e ultrapassar um limite, o resultado é FAILED com
    `budget_exceeded: true` (violação registrada, nunca um BLOCKED limpo).
    """
    if not is_count(target_steps):
        raise ValueError("target_steps inválido")
    t0 = clock()
    events = []
    resumed_from = None
    latest = ckpt_mod.load_latest(ckpt_dir)
    prior = _consumed_from(latest[0] if latest else None)
    if latest is not None:
        trainer.load_state_dict(trainer_state(latest[0]))
        resumed_from = latest[0]["step"]
        events.append({"event": "resume", "step": resumed_from, "consumed_before": dict(prior)})
    steps = tokens = retries = 0
    slowest = 0.0
    largest_tokens = 0
    last_saved = resumed_from
    state, reason, exceeded = None, None, []

    def totals(now=None):
        now = clock() if now is None else now
        return {"steps": prior["steps"] + steps, "tokens": prior["tokens"] + tokens,
                "seconds": prior["seconds"] + (now - t0), "retries": prior["retries"] + retries}

    def save(now=None):
        nonlocal last_saved
        if last_saved != trainer.step_count:
            st = trainer.state_dict()
            t = totals(now)
            st[RUNNER_KEY] = {"steps": t["steps"], "tokens": t["tokens"], "seconds": round(t["seconds"], 6),
                              "retries": t["retries"]}
            ckpt_mod.save_checkpoint(ckpt_dir, st, keep_last=keep_last)
            last_saved = trainer.step_count
            events.append({"event": "checkpoint", "step": trainer.step_count})

    while trainer.step_count < target_steps:
        predicted = tokens_per_step if tokens_per_step is not None else trainer.batch_size
        next_tokens = max(predicted, largest_tokens)  # nunca prever abaixo do maior passo já observado
        t = totals()
        if t["steps"] + 1 > limits.max_steps:
            state, reason = "BLOCKED", "max_steps=%d atingido (acumulado)" % limits.max_steps
            break
        if t["tokens"] + next_tokens > limits.max_tokens:
            state, reason = "BLOCKED", "max_tokens=%d seria excedido (acumulado)" % limits.max_tokens
            break
        if t["seconds"] + slowest * limits.time_margin > limits.max_seconds:
            state, reason = "BLOCKED", "max_seconds=%s seria excedido (margem do passo mais lento)" % limits.max_seconds
            break
        s0 = clock()
        try:
            out = trainer.train_step()
        except Exception as exc:  # noqa: BLE001 — qualquer falha passa pela política de retry
            diagnosis = diagnose(exc) if diagnose else None
            if prior["retries"] + retries < limits.max_retries and isinstance(diagnosis, str) and diagnosis.strip():
                retries += 1
                events.append({"event": "retry", "step": trainer.step_count, "error": type(exc).__name__,
                               "diagnosis": diagnosis.strip()})
                restored = ckpt_mod.load_latest(ckpt_dir)
                if restored is None:
                    trainer.reset()
                else:
                    trainer.load_state_dict(trainer_state(restored[0]))
                continue
            state = "FAILED"
            reason = "%s sem retry válido (%s)" % (type(exc).__name__,
                                                  "teto de retry atingido" if prior["retries"] + retries >= limits.max_retries
                                                  else "sem diagnóstico")
            break
        used = out.get("tokens", predicted)
        if not is_count(used):
            state, reason = "FAILED", "passo devolveu contagem de tokens inválida: %r" % (used,)
            exceeded.append("tokens")
            break
        steps += 1
        tokens += used
        largest_tokens = max(largest_tokens, used)
        s1 = clock()
        slowest = max(slowest, s1 - s0)
        t = totals(s1)
        if t["tokens"] > limits.max_tokens:
            exceeded.append("tokens")
        if t["seconds"] > limits.max_seconds:
            exceeded.append("seconds")
        if exceeded:
            state = "FAILED"
            reason = "orçamento excedido após o passo %d: %s" % (trainer.step_count, ", ".join(
                "%s=%s > %s" % (k, t[k] if k == "tokens" else round(t[k], 6),
                                limits.max_tokens if k == "tokens" else limits.max_seconds) for k in exceeded))
            break
        if checkpoint_every and trainer.step_count % checkpoint_every == 0:
            save(s1)
    else:
        state, reason = "COMPLETED", None
    step_failed = state == "FAILED" and not exceeded
    end = clock()
    if not step_failed:  # após falha de passo o estado em memória pode estar parcial: não é salvo
        save(end)
    final = totals(end)
    result = {
        "run_state": state,
        "step": trainer.step_count,
        "target_steps": target_steps,
        "resumed_from": resumed_from,
        "budget_exceeded": bool(exceeded),
        "observed": {"steps": steps, "tokens": tokens, "seconds": round(end - t0, 6), "retries": retries,
                     "cost": 0},
        "cumulative": {"steps": final["steps"], "tokens": final["tokens"], "seconds": round(final["seconds"], 6),
                       "retries": final["retries"], "cost": 0},
        "events": events,
        # Em falha de passo o estado em memória pode conter lixo parcial (ex.: NaN): sem hash.
        "state_sha256": None if step_failed else ckpt_mod.state_digest(trainer.state_dict()),
        "last_checkpoint_step": last_saved,
    }
    if reason:
        result["reason"] = reason
    return result
