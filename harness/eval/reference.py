"""Referência independente de NLL causal t+1 e BPB (bits por byte).

Convenção (a mesma das LMs causais do Hugging Face, declarada aqui para não depender dela): `labels` tem o mesmo
comprimento de `input_ids`; o logit da posição t prevê `labels[t+1]`; posições com `IGNORE_INDEX` (-100) não contam.
O deslocamento é feito UMA vez, aqui. Quem entrega labels já deslocados recebe uma loss diferente e a guarda
`loss_matches_reference` falha (lição BEE: deslocamento duplo).

`logits` é qualquer sequência T x V de números (lista de listas, array NumPy, tensor convertido com `.tolist()`).
Somente stdlib; precisão float64 do Python.
"""

import math

from . import IGNORE_INDEX

LN2 = math.log(2.0)


class ReferenceInputError(ValueError):
    """Entrada inconsistente para a referência (formas, rótulos fora do vocabulário, valores não finitos)."""


def log_softmax(row):
    vals = [float(x) for x in row]
    if not vals:
        raise ReferenceInputError("linha de logits vazia")
    if not all(math.isfinite(v) for v in vals):
        raise ReferenceInputError("logit não finito")
    m = max(vals)
    lse = m + math.log(math.fsum(math.exp(v - m) for v in vals))
    return [v - lse for v in vals]


def causal_nll(logits, labels, ignore_index=IGNORE_INDEX):
    """Retorna (soma_nll_em_nats, n_tokens_pontuados) para UMA sequência.

    Posição t (0..T-2) pontua labels[t+1]. labels[0] nunca é pontuado (não há contexto anterior).
    """
    logits = list(logits)
    labels = [int(x) for x in labels]
    if len(logits) != len(labels):
        raise ReferenceInputError("logits (%d) e labels (%d) com comprimentos diferentes" % (len(logits), len(labels)))
    total = []
    for t in range(len(labels) - 1):
        target = labels[t + 1]
        if target == ignore_index:
            continue
        lp = log_softmax(logits[t])
        if not 0 <= target < len(lp):
            raise ReferenceInputError("label %d fora do vocabulário (V=%d) na posição %d" % (target, len(lp), t + 1))
        total.append(-lp[target])
    return math.fsum(total), len(total)


def batch_mean_nll(batch_logits, batch_labels, ignore_index=IGNORE_INDEX):
    """Média por token pontuado sobre o lote inteiro (redução 'mean' de token, não média de médias por sequência)."""
    if len(batch_logits) != len(batch_labels):
        raise ReferenceInputError("lote de logits e de labels com tamanhos diferentes")
    s, n = 0.0, 0
    parts = []
    for lg, lb in zip(batch_logits, batch_labels):
        ps, pn = causal_nll(lg, lb, ignore_index)
        parts.append(ps)
        n += pn
    s = math.fsum(parts)
    if n == 0:
        raise ReferenceInputError("nenhum token pontuado no lote (todas as posições mascaradas)")
    return s / n, n


def utf8_bytes(text):
    """Contagem de bytes UTF-8 do texto pontuado, sem normalização implícita (NFC/NFKC/CRLF não são aplicados)."""
    if not isinstance(text, str):
        raise ReferenceInputError("texto deve ser str")
    return len(text.encode("utf-8"))


def bits_per_byte(sum_nll_nats, n_bytes):
    """BPB = soma da NLL (nats) / (ln 2 * bytes UTF-8 do MESMO texto). Independe do tokenizer."""
    if n_bytes <= 0:
        raise ReferenceInputError("n_bytes deve ser positivo")
    if not math.isfinite(sum_nll_nats) or sum_nll_nats < 0:
        raise ReferenceInputError("soma de NLL inválida")
    return sum_nll_nats / (LN2 * n_bytes)


def corpus_bpb(docs):
    """docs: iterável de (soma_nll_nats, texto). Retorna dict com bpb, bytes e documentos; BPB do corpus é razão
    de somas (não média de BPB por documento)."""
    nll, nbytes, ndocs = [], 0, 0
    for s, text in docs:
        nll.append(float(s))
        nbytes += utf8_bytes(text)
        ndocs += 1
    total = math.fsum(nll)
    return {"bpb": bits_per_byte(total, nbytes), "sum_nll_nats": total, "bytes": nbytes, "documents": ndocs,
            "normalization": "none (bytes UTF-8 do texto como recebido)"}
