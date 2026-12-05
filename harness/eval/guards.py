"""Guardas de preflight de treino (E01, issue #6). Cada guarda é uma função pura que devolve `GuardResult`.

As guardas não conhecem o trainer: recebem o que o trainer realmente produziu (logits, labels, ids vistos pelo
sampler, contagens de steps) e comparam com uma referência calculada aqui. Lições BEE: guarda que não roda não
protege nada, por isso `GuardLog` registra a invocação e `GuardLog.verdict(required)` trata guarda ausente como falha.

Somente stdlib. Nenhuma guarda corrige dados; elas só reportam.
"""

import math
from collections import Counter
from dataclasses import dataclass, field

from . import IGNORE_INDEX
from .reference import ReferenceInputError, batch_mean_nll

PASS = "PASS"
FAIL = "FAIL"

# Guardas que um preflight de SFT causal precisa invocar antes de qualquer GPU (TRAINING_PROTOCOL).
REQUIRED_PREFLIGHT = (
    "loss_matches_reference",
    "causal_mask",
    "label_mask",
    "sampler_coverage",
    "truncation",
    "step_count",
)


@dataclass(frozen=True)
class GuardResult:
    name: str
    status: str
    details: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == PASS

    def as_dict(self):
        return {"name": self.name, "status": self.status, "details": self.details}


def _result(name, problems, **details):
    details = dict(details)
    if problems:
        details["problems"] = problems[:50]
        details["problem_count"] = len(problems)
    return GuardResult(name, FAIL if problems else PASS, details)


class GuardLog:
    """Registro de invocações. `verdict(required)` falha se alguma guarda exigida não rodou ou falhou."""

    def __init__(self):
        self.results = []

    def record(self, result):
        if not isinstance(result, GuardResult):
            raise TypeError("GuardLog só aceita GuardResult")
        self.results.append(result)
        return result

    def run(self, guard, *args, **kwargs):
        return self.record(guard(*args, **kwargs))

    def verdict(self, required=REQUIRED_PREFLIGHT):
        seen = {}
        for r in self.results:
            # Só PASS explícito conta como aprovação. Qualquer outro status (FAIL, SKIPPED, ERROR...) reprova a
            # guarda, e uma reprovação nunca é apagada por uma execução posterior bem-sucedida da mesma guarda.
            if seen.get(r.name, PASS) == PASS:
                seen[r.name] = r.status
        missing = [n for n in required if n not in seen]
        failed = sorted(n for n, s in seen.items() if s != PASS)
        status = PASS if not missing and not failed else FAIL
        return {"status": status, "missing": missing, "failed": failed,
                "invoked": sorted(seen), "results": [r.as_dict() for r in self.results]}


# ---------------------------------------------------------------------------------------------------------------
# 1. Loss do trainer x referência independente (t+1)


def loss_matches_reference(batch_logits, batch_labels, reported_loss, *, rtol=1e-4, atol=1e-6,
                           ignore_index=IGNORE_INDEX):
    """Compara a loss que o trainer reportou para um lote com a NLL média t+1 recalculada dos mesmos logits.

    Detecta deslocamento duplo de labels, redução errada (média de médias), máscara ignorada e loss de outro lote.
    """
    name = "loss_matches_reference"
    try:
        ref, n = batch_mean_nll(batch_logits, batch_labels, ignore_index)
    except ReferenceInputError as exc:
        return _result(name, ["referência não calculável: %s" % exc])
    try:
        rep = float(reported_loss)
    except (TypeError, ValueError):
        return _result(name, ["loss reportada não numérica"], reference=ref)
    problems = []
    if not math.isfinite(rep):
        problems.append("loss reportada não finita")
    elif abs(rep - ref) > atol + rtol * abs(ref):
        problems.append("loss reportada %.9g difere da referência %.9g" % (rep, ref))
    return _result(name, problems, reference=ref, reported=rep, scored_tokens=n, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------------------------------------------
# 2. Máscara causal: alterar o futuro não pode mudar logits do passado


def causal_mask(forward_fn, input_ids, *, vocab_size, positions=None, atol=1e-6):
    """`forward_fn(ids) -> logits T x V`. Para cada corte k, troca todos os tokens depois de k e exige que os logits
    das posições 0..k não mudem. Detecta atenção bidirecional ou vazamento de contexto futuro."""
    name = "causal_mask"
    ids = [int(x) for x in input_ids]
    if len(ids) < 2:
        return _result(name, ["sequência curta demais para testar causalidade"])
    if vocab_size < 2:
        return _result(name, ["vocab_size deve ser >= 2"])
    base = [[float(v) for v in row] for row in forward_fn(list(ids))]
    if len(base) != len(ids):
        return _result(name, ["forward_fn devolveu %d posições para %d tokens" % (len(base), len(ids))])
    cuts = list(positions) if positions is not None else list(range(len(ids) - 1))
    problems = []
    for k in cuts:
        if not 0 <= k < len(ids) - 1:
            problems.append("corte %d fora da sequência" % k)
            continue
        changed = ids[: k + 1] + [(t + 1) % vocab_size for t in ids[k + 1:]]
        out = [[float(v) for v in row] for row in forward_fn(changed)]
        for t in range(k + 1):
            diff = max(abs(a - b) for a, b in zip(base[t], out[t]))
            if diff > atol:
                problems.append("posição %d mudou (%.3g) ao alterar tokens após %d" % (t, diff, k))
                break
    return _result(name, problems, cuts_tested=len(cuts), atol=atol)


# ---------------------------------------------------------------------------------------------------------------
# 3. Máscara de labels em SFT completion-only


def label_mask(input_ids, labels, *, prompt_len, attention_mask=None, eos_id=None, ignore_index=IGNORE_INDEX):
    """Exige: prompt mascarado; completion com labels == input_ids (sem deslocamento prévio); padding mascarado;
    pelo menos um token pontuado; EOS pontuado se `eos_id` for dado."""
    name = "label_mask"
    ids = [int(x) for x in input_ids]
    lab = [int(x) for x in labels]
    att = [int(x) for x in attention_mask] if attention_mask is not None else [1] * len(ids)
    problems = []
    if not (len(ids) == len(lab) == len(att)):
        return _result(name, ["input_ids, labels e attention_mask com comprimentos diferentes"])
    if not 0 < prompt_len <= len(ids):
        return _result(name, ["prompt_len %d inválido para %d tokens" % (prompt_len, len(ids))])
    for t, (i, l, a) in enumerate(zip(ids, lab, att)):
        if a == 0:
            if l != ignore_index:
                problems.append("padding pontuado na posição %d" % t)
        elif t < prompt_len:
            if l != ignore_index:
                problems.append("prompt pontuado na posição %d" % t)
        elif l != i:
            problems.append("label %d != input_id %d na posição %d da completion (deslocado ou mascarado)" % (l, i, t))
    scored = [t for t, l in enumerate(lab) if l != ignore_index]
    if not scored:
        problems.append("nenhum token pontuado")
    if eos_id is not None and not any(lab[t] == eos_id for t in scored):
        problems.append("EOS não pontuado (completion truncada ou sem eos_token)")
    return _result(name, problems, scored_tokens=len(scored), prompt_len=prompt_len)


# ---------------------------------------------------------------------------------------------------------------
# 4. Cobertura do sampler


def sampler_coverage(dataset_ids, seen_ids, *, allow_partial_last_epoch=True, min_full_epochs=None):
    """`seen_ids`: ids na ordem em que o sampler os entregou. Divide em épocas de len(dataset_ids) e exige, por época,
    cada id exatamente uma vez (sem reposição, sem descarte, sem id estranho). A última época pode ser parcial se
    permitido, mas sem repetição. `min_full_epochs` exige esse número de épocas completas (orçamento que não vê o
    treino inteiro é descarte silencioso). Detecta amostragem com reposição e descarte silencioso de dados (lição BEE)."""
    name = "sampler_coverage"
    universe = [str(x) for x in dataset_ids]
    seen = [str(x) for x in seen_ids]
    problems = []
    dup_universe = [k for k, c in Counter(universe).items() if c > 1]
    if dup_universe:
        return _result(name, ["ids duplicados no dataset: %s" % dup_universe[:5]])
    n = len(universe)
    if n == 0:
        return _result(name, ["dataset vazio"])
    uset = set(universe)
    foreign = sorted(set(seen) - uset)
    if foreign:
        problems.append("ids fora do dataset: %s" % foreign[:5])
    epochs = [seen[i:i + n] for i in range(0, len(seen), n)]
    full = len(seen) // n
    for e, chunk in enumerate(epochs):
        c = Counter(chunk)
        rep = sorted(k for k, v in c.items() if v > 1)
        if rep:
            problems.append("época %d repete ids (amostragem com reposição?): %s" % (e, rep[:5]))
        if len(chunk) == n:
            missing = sorted(uset - set(chunk))
            if missing:
                problems.append("época %d não viu %d ids: %s" % (e, len(missing), missing[:5]))
        elif not allow_partial_last_epoch:
            problems.append("última época parcial (%d de %d) não permitida" % (len(chunk), n))
    if not seen:
        problems.append("sampler não entregou nenhum exemplo")
    if min_full_epochs is not None and full < min_full_epochs:
        problems.append("%d época(s) completa(s) < mínimo %d (exemplos nunca vistos: %d)"
                        % (full, min_full_epochs, len(uset - set(seen))))
    never = sorted(uset - set(seen))
    return _result(name, problems, dataset_size=n, delivered=len(seen), full_epochs=full,
                   partial_last_epoch=len(seen) % n, never_seen=len(never))


# ---------------------------------------------------------------------------------------------------------------
# 5. Truncamento de completion


def truncation(examples, *, max_length):
    """`examples`: iterável de dicts {id, prompt_tokens, completion_tokens} (contagens já tokenizadas, incluindo EOS
    na completion). Falha se algum exemplo não cabe inteiro em max_length ou tem completion vazia: SFT truncado
    ensina o modelo a parar no meio do JSON (lição BEE)."""
    name = "truncation"
    problems, n, longest = [], 0, 0
    for ex in examples:
        n += 1
        p, c = int(ex["prompt_tokens"]), int(ex["completion_tokens"])
        longest = max(longest, p + c)
        if c <= 0:
            problems.append("%s: completion vazia" % ex["id"])
        elif p + c > max_length:
            problems.append("%s: %d tokens > max_length %d (completion perderia %d tokens)"
                            % (ex["id"], p + c, max_length, min(c, p + c - max_length)))
    if n == 0:
        problems.append("nenhum exemplo verificado")
    return _result(name, problems, examples=n, longest=longest, max_length=max_length)


def token_lengths(rows, tokenize, render_prompt, render_completion):
    """Auxiliar para o preflight real: aplica o tokenizer do trainer e devolve o formato de `truncation`.
    `tokenize(text) -> lista de ids`; render_* reproduzem exatamente o texto que o trainer usa."""
    for r in rows:
        yield {"id": r["id"], "prompt_tokens": len(tokenize(render_prompt(r))),
               "completion_tokens": len(tokenize(render_completion(r)))}


# ---------------------------------------------------------------------------------------------------------------
# 6. Contagem de steps e de exemplos efetivos


def expected_optimizer_steps(n_examples, *, per_device_batch, grad_accum, world_size=1, epochs=None, max_steps=None):
    """Convenção declarada: micro-lotes por época = ceil(n / (batch * world)); steps por época =
    ceil(micro-lotes / grad_accum). `max_steps` (> 0) substitui épocas. `epochs` precisa ser inteiro (fracionário é
    recusado, não truncado). Retorna (steps, exemplos_consumidos)."""
    for k, v in (("n_examples", n_examples), ("per_device_batch", per_device_batch), ("grad_accum", grad_accum),
                 ("world_size", world_size)):
        if int(v) <= 0:
            raise ValueError("%s deve ser positivo" % k)
    per_step = per_device_batch * grad_accum * world_size
    if max_steps is not None and max_steps > 0:
        return int(max_steps), int(max_steps) * per_step
    if epochs is None or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("informe epochs > 0 ou max_steps > 0")
    if int(epochs) != epochs:
        # O Trainer do HF aceita épocas fracionárias com regra própria de arredondamento; aqui não se adivinha:
        # use max_steps (o que train_kaggle.py já faz) para orçamentos fracionários.
        raise ValueError("epochs fracionário (%r) não suportado; use max_steps" % (epochs,))
    micro = math.ceil(n_examples / (per_device_batch * world_size))
    steps_per_epoch = math.ceil(micro / grad_accum)
    return steps_per_epoch * int(epochs), n_examples * int(epochs)


def step_count(n_examples, *, per_device_batch, grad_accum, observed_steps, world_size=1, epochs=None,
               max_steps=None, observed_examples=None, min_epochs=None):
    """Compara steps (e opcionalmente exemplos) observados no log do trainer com o esperado. `min_epochs` exige que o
    orçamento de steps cubra pelo menos essa fração de épocas (ex.: 1.0 = ver todo o treino uma vez)."""
    name = "step_count"
    try:
        exp_steps, exp_examples = expected_optimizer_steps(
            n_examples, per_device_batch=per_device_batch, grad_accum=grad_accum, world_size=world_size,
            epochs=epochs, max_steps=max_steps)
    except ValueError as exc:
        return _result(name, [str(exc)])
    problems = []
    if int(observed_steps) != exp_steps:
        problems.append("steps observados %d != esperados %d" % (observed_steps, exp_steps))
    if observed_examples is not None and int(observed_examples) != exp_examples:
        problems.append("exemplos observados %d != esperados %d" % (observed_examples, exp_examples))
    eff_epochs = exp_examples / n_examples
    if min_epochs is not None and eff_epochs + 1e-12 < min_epochs:
        problems.append("orçamento cobre %.3f épocas < mínimo %.3f" % (eff_epochs, min_epochs))
    return _result(name, problems, expected_steps=exp_steps, expected_examples=exp_examples,
                   effective_epochs=round(eff_epochs, 6), observed_steps=int(observed_steps))
