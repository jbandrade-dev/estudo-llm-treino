"""BPB por corpus e comparação pareada no mesmo texto (sem torch).

BPB = soma da NLL (nats) / (ln 2 · bytes UTF-8 do texto) — `harness.eval.reference.bits_per_byte`. Os IC
reamostram documentos (bootstrap percentil, semente fixa); na comparação, o mesmo sorteio de documentos vale
para os dois sistemas (pareado). São diagnósticos, não gate estatístico.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

from harness.eval.paired import bootstrap_bpb_ci
from harness.eval.reference import bits_per_byte


class PairingError(ValueError):
    pass


def corpus_bpb(nll: Sequence[float], nbytes: Sequence[int], *, n_resamples: int = 2000, seed: int = 3407) -> dict:
    if len(nll) != len(nbytes) or not nll:
        raise PairingError("listas vazias ou de tamanhos diferentes")
    out = bootstrap_bpb_ci(list(zip(nll, nbytes)), n_resamples=n_resamples, seed=seed)
    out["sum_nll_nats"] = math.fsum(nll)
    out["bytes"] = int(sum(nbytes))
    return out


def _pct(vals, q):
    pos = (len(vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def paired_bpb(nll_a: Sequence[float], nll_b: Sequence[float], nbytes: Sequence[int], *, label_a: str = "A",
               label_b: str = "B", n_resamples: int = 2000, level: float = 0.95, seed: int = 3407) -> dict:
    """Diferença BPB(B) − BPB(A) no MESMO texto (mesmos documentos, mesmos bytes), IC por bootstrap pareado."""
    n = len(nbytes)
    if n == 0 or len(nll_a) != n or len(nll_b) != n:
        raise PairingError("os dois sistemas precisam das mesmas %d entradas" % n)
    if any(b <= 0 for b in nbytes):
        raise PairingError("documento com bytes <= 0")
    if n_resamples < 100 or not 0.5 < level < 1:
        raise ValueError("n_resamples >= 100 e level em (0.5, 1)")
    a = bits_per_byte(math.fsum(nll_a), sum(nbytes))
    b = bits_per_byte(math.fsum(nll_b), sum(nbytes))
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        pick = [rng.randrange(n) for _ in range(n)]
        nb = sum(nbytes[i] for i in pick)
        diffs.append((math.fsum(nll_b[i] for i in pick) - math.fsum(nll_a[i] for i in pick)) / (math.log(2) * nb))
    diffs.sort()
    q = (1 - level) / 2
    wins_b = sum(1 for x, y, nb in zip(nll_a, nll_b, nbytes) if y < x)
    return {"documents": n, "bytes": int(sum(nbytes)), "bpb_" + label_a: a, "bpb_" + label_b: b,
            "difference": b - a, "ci_low": _pct(diffs, q), "ci_high": _pct(diffs, 1 - q),
            "docs_where_%s_better" % label_b: wins_b, "level": level, "n_resamples": n_resamples, "seed": seed,
            "method": "bootstrap pareado percentil sobre documentos (diagnóstico)"}
