"""Benchmark pareado e intervalos por bootstrap (diagnóstico).

Mesmo conjunto de ids, mesmo gold, mesmo prompt/política para os dois sistemas; ids divergentes invalidam a
comparação em vez de serem descartados. Os IC são bootstrap percentil com semente fixa, reamostrando CASOS (ou
documentos, no BPB), pareados entre sistemas. São diagnósticos: o gate estatístico (Clopper–Pearson) é da #25.
McNemar não é intervalo e não é calculado aqui; reportamos as contagens discordantes para quem precisar.
"""

import math
import random

from .reference import bits_per_byte


class PairingError(ValueError):
    pass


def _percentile(sorted_vals, q):
    """Percentil por interpolação linear (tipo 7), q em [0, 1]."""
    if not sorted_vals:
        raise ValueError("lista vazia")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _check(n_resamples, level):
    if n_resamples < 100:
        raise ValueError("n_resamples >= 100")
    if not 0.5 < level < 1:
        raise ValueError("level em (0.5, 1)")


def bootstrap_rate_ci(outcomes, *, n_resamples=2000, level=0.95, seed=3407):
    """outcomes: dict id -> 0/1 ou lista 0/1. Retorna taxa pontual e IC percentil."""
    vals = list(outcomes.values()) if isinstance(outcomes, dict) else list(outcomes)
    if not vals:
        raise ValueError("sem casos")
    _check(n_resamples, level)
    n = len(vals)
    rng = random.Random(seed)
    stats = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    a = (1 - level) / 2
    return {"n": n, "successes": sum(vals), "rate": sum(vals) / n, "ci_low": _percentile(stats, a),
            "ci_high": _percentile(stats, 1 - a), "level": level, "n_resamples": n_resamples, "seed": seed,
            "method": "bootstrap percentil (diagnóstico)"}


def paired_compare(a, b, *, n_resamples=2000, level=0.95, seed=3407, label_a="A", label_b="B"):
    """a, b: dict id -> 0/1 do MESMO conjunto de ids. Diferença = taxa(B) - taxa(A) com IC por bootstrap pareado."""
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise PairingError("conjuntos de ids diferentes (só %s: %s; só %s: %s)"
                           % (label_a, only_a[:5], label_b, only_b[:5]))
    if not a:
        raise PairingError("sem casos pareados")
    _check(n_resamples, level)
    ids = sorted(a)
    pa = [int(a[i]) for i in ids]
    pb = [int(b[i]) for i in ids]
    if any(v not in (0, 1) for v in pa + pb):
        raise PairingError("resultados devem ser 0/1")
    n = len(ids)
    diffs = [y - x for x, y in zip(pa, pb)]
    rng = random.Random(seed)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    q = (1 - level) / 2
    return {"n": n, "rate_" + label_a: sum(pa) / n, "rate_" + label_b: sum(pb) / n,
            "difference": sum(diffs) / n, "ci_low": _percentile(boot, q), "ci_high": _percentile(boot, 1 - q),
            "discordant": {"only_%s_correct" % label_a: sum(1 for x, y in zip(pa, pb) if x == 1 and y == 0),
                           "only_%s_correct" % label_b: sum(1 for x, y in zip(pa, pb) if x == 0 and y == 1)},
            "level": level, "n_resamples": n_resamples, "seed": seed,
            "method": "bootstrap pareado percentil (diagnóstico; gate estatístico é da #25)"}


def bootstrap_bpb_ci(docs, *, n_resamples=2000, level=0.95, seed=3407):
    """docs: lista de (soma_nll_nats, bytes). BPB do corpus = razão de somas; IC reamostra documentos."""
    docs = [(float(s), int(nb)) for s, nb in docs]
    if not docs:
        raise ValueError("sem documentos")
    if any(nb <= 0 for _, nb in docs):
        raise ValueError("documento com bytes <= 0")
    _check(n_resamples, level)
    n = len(docs)
    point = bits_per_byte(math.fsum(s for s, _ in docs), sum(nb for _, nb in docs))
    rng = random.Random(seed)
    stats = []
    for _ in range(n_resamples):
        pick = [docs[rng.randrange(n)] for _ in range(n)]
        stats.append(bits_per_byte(math.fsum(s for s, _ in pick), sum(nb for _, nb in pick)))
    stats.sort()
    q = (1 - level) / 2
    return {"documents": n, "bpb": point, "ci_low": _percentile(stats, q), "ci_high": _percentile(stats, 1 - q),
            "level": level, "n_resamples": n_resamples, "seed": seed,
            "method": "bootstrap percentil sobre documentos (diagnóstico)"}
