"""Normalização numérica ajustada somente no split de treino.

fit_train_stats recusa qualquer split que não seja role=train. As estatísticas gravam o SHA-256 bruto do arquivo de
treino em que foram ajustadas, para a auditoria provar a origem. Val/test/holdout só usam apply_stats.
"""

import json
import math
import statistics

STATS_VERSION = "engmath-train-stats/1"


class NormalizationError(ValueError):
    pass


def fit_train_stats(rows, fields, *, role, source_sha256):
    """Ajusta média/desvio populacional/mín/máx por campo numérico. role precisa ser 'train'."""
    if role != "train":
        raise NormalizationError("normalização só pode ser ajustada no split de treino (role=%r)" % (role,))
    rows = list(rows)
    if not rows:
        raise NormalizationError("split de treino vazio")
    out = {}
    for f in fields:
        values = []
        for r in rows:
            v = r.get(f)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise NormalizationError("campo %r não numérico ou não finito" % f)
            values.append(float(v))
        out[f] = {"mean": statistics.fmean(values), "std": statistics.pstdev(values), "min": min(values), "max": max(values)}
    return {"stats_version": STATS_VERSION, "fitted_on": "train", "source_sha256": source_sha256, "n": len(rows), "fields": out}


def dumps_stats(stats):
    """Serialização canônica e portátil (UTF-8, LF, chaves ordenadas, sem espaços extras)."""
    return (json.dumps(stats, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def loads_stats(raw):
    try:
        stats = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise NormalizationError("stats inválido: %s" % exc)
    need = {"stats_version", "fitted_on", "source_sha256", "n", "fields"}
    if not isinstance(stats, dict) or set(stats) != need or stats["stats_version"] != STATS_VERSION or not isinstance(stats["fields"], dict):
        raise NormalizationError("stats com formato inesperado")
    return stats


def apply_stats(row, stats):
    """Padroniza os campos ajustados; desvio zero vira 0.0 (nunca divide por zero). Não altera a linha original."""
    out = dict(row)
    for f, st in stats["fields"].items():
        v = row[f]
        out[f] = 0.0 if st["std"] == 0 else (float(v) - st["mean"]) / st["std"]
    return out
