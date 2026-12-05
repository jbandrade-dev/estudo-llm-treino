"""Normalização numérica ajustada somente no split de treino.

fit_train_stats recusa qualquer split que não seja role=train. As estatísticas gravam o SHA-256 bruto do arquivo de
treino em que foram ajustadas, para a auditoria provar a origem. Val/test/holdout só usam apply_stats.
"""

from collections.abc import Mapping
import json
import math
import re
import statistics

STATS_VERSION = "engmath-train-stats/1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class NormalizationError(ValueError):
    pass


def _to_finite_float(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NormalizationError("%s não numérico ou não finito" % (label,))
    try:
        num = float(value)
    except OverflowError:
        raise NormalizationError("%s não numérico ou não finito" % (label,))
    if not math.isfinite(num):
        raise NormalizationError("%s não numérico ou não finito" % (label,))
    return num


def _reject_non_finite_json(token):
    raise ValueError("constante JSON não finita: %s" % (token,))


def _unique_keys_dict(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError("chave JSON duplicada: %r" % (key,))
        obj[key] = val
    return obj


_MISSING = object()


def _row_value(row, dotted):
    """Valor em `a.b.c`, seguindo só o caminho aninhado (mesma regra de hashing.get_path).

    Linha com chave literal que contém '.' é ambígua com o caminho aninhado e é rejeitada, nunca resolvida em silêncio.
    """
    if isinstance(row, Mapping) and any(isinstance(k, str) and "." in k for k in row):
        raise NormalizationError("linha com chave literal contendo '.' é ambígua com caminho aninhado: %r" % (
            next(k for k in row if isinstance(k, str) and "." in k),))
    cur = row
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return _MISSING
        if isinstance(cur, Mapping) and any(isinstance(k, str) and "." in k for k in cur):
            raise NormalizationError("objeto com chave literal contendo '.' é ambíguo: %r" % (dotted,))
        cur = cur[part]
    return cur


def _with_value(row, dotted, value):
    """Cópia de row com `dotted` substituído, copiando só os dicionários do caminho."""
    out = dict(row)
    parts = dotted.split(".")
    node = out
    for part in parts[:-1]:
        node[part] = dict(node[part])
        node = node[part]
    node[parts[-1]] = value
    return out


def _validate_field_stats(field_name, st, *, require_bounds):
    if not isinstance(field_name, str) or not isinstance(st, Mapping):
        raise NormalizationError("stats com formato inesperado")
    if require_bounds:
        if set(st) != {"mean", "std", "min", "max"}:
            raise NormalizationError("stats com formato inesperado")
    elif not {"mean", "std"}.issubset(st):
        raise NormalizationError("stats com formato inesperado")
    mean = _to_finite_float(st["mean"], "stats[%r].mean" % (field_name,))
    std = _to_finite_float(st["std"], "stats[%r].std" % (field_name,))
    if std < 0:
        raise NormalizationError("stats[%r].std negativo" % (field_name,))
    lo = _to_finite_float(st["min"], "stats[%r].min" % (field_name,)) if "min" in st else None
    hi = _to_finite_float(st["max"], "stats[%r].max" % (field_name,)) if "max" in st else None
    if lo is not None and hi is not None and lo > hi:
        raise NormalizationError("stats[%r] com min > max" % (field_name,))
    return mean, std


def fit_train_stats(rows, fields, *, role, source_sha256):
    """Ajusta média/desvio populacional/mín/máx por campo numérico. role precisa ser 'train'."""
    if role != "train":
        raise NormalizationError("normalização só pode ser ajustada no split de treino (role=%r)" % (role,))
    if not isinstance(source_sha256, str) or not _SHA256_RE.fullmatch(source_sha256):
        raise NormalizationError("source_sha256 inválido (esperado 64 hex minúsculos)")
    fields = list(fields)
    if not fields:
        raise NormalizationError("nenhum campo para normalizar")
    rows = list(rows)
    if not rows:
        raise NormalizationError("split de treino vazio")
    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping):
            raise NormalizationError("linha %d inválida para normalização" % (idx,))
    out = {}
    for f in fields:
        if not isinstance(f, str):
            raise NormalizationError("nome de campo inválido: %r" % (f,))
        values = [_to_finite_float(None if (v := _row_value(r, f)) is _MISSING else v, "campo %r" % (f,)) for r in rows]
        try:
            mean = statistics.fmean(values)
            std = statistics.pstdev(values)
        except OverflowError:
            raise NormalizationError("campo %r excede intervalo finito" % (f,))
        lo = min(values)
        hi = max(values)
        if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(lo) and math.isfinite(hi)):
            raise NormalizationError("campo %r produziu estatística não finita" % (f,))
        out[f] = {"mean": mean, "std": std, "min": lo, "max": hi}
    return {"stats_version": STATS_VERSION, "fitted_on": "train", "source_sha256": source_sha256, "n": len(rows), "fields": out}


def dumps_stats(stats):
    """Serialização canônica e portátil (UTF-8, LF, chaves ordenadas, sem espaços extras)."""
    try:
        raw = json.dumps(stats, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NormalizationError("stats inválido para serialização: %s" % (exc,))
    return (raw + "\n").encode("ascii")


def _finite_float_token(token):
    value = float(token)
    if value in (float("inf"), float("-inf")):
        raise ValueError("número não finito: %s" % token)
    return value


def loads_stats(raw):
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise NormalizationError("stats inválido: esperado bytes")
    try:
        text = bytes(raw).decode("utf-8")
        stats = json.loads(
            text,
            parse_constant=_reject_non_finite_json,
            parse_float=_finite_float_token,
            object_pairs_hook=_unique_keys_dict,
        )
    except (ValueError, OverflowError, RecursionError) as exc:
        raise NormalizationError("stats inválido: %s" % (exc,))
    need = {"stats_version", "fitted_on", "source_sha256", "n", "fields"}
    if (
        not isinstance(stats, dict)
        or set(stats) != need
        or stats["stats_version"] != STATS_VERSION
        or stats["fitted_on"] != "train"
        or not isinstance(stats["source_sha256"], str)
        or isinstance(stats["n"], bool)
        or not isinstance(stats["n"], int)
        or stats["n"] < 1
        or not isinstance(stats["fields"], dict)
    ):
        raise NormalizationError("stats com formato inesperado")
    for field_name, st in stats["fields"].items():
        _validate_field_stats(field_name, st, require_bounds=True)
    return stats


def apply_stats(row, stats):
    """Padroniza os campos ajustados; desvio zero vira 0.0 (nunca divide por zero). Não altera a linha original."""
    if not isinstance(row, Mapping) or not isinstance(stats, Mapping):
        raise NormalizationError("argumentos inválidos para apply_stats")
    if stats.get("stats_version") != STATS_VERSION:
        raise NormalizationError("stats com formato inesperado")
    if stats.get("fitted_on") != "train":
        raise NormalizationError("stats inválido: fitted_on=%r (esperado 'train')" % (stats.get("fitted_on"),))
    if "source_sha256" in stats and not isinstance(stats["source_sha256"], str):
        raise NormalizationError("stats com formato inesperado")
    if "n" in stats and (isinstance(stats["n"], bool) or not isinstance(stats["n"], int) or stats["n"] < 1):
        raise NormalizationError("stats com formato inesperado")
    fields = stats.get("fields")
    if not isinstance(fields, Mapping):
        raise NormalizationError("stats com formato inesperado")
    out = dict(row)
    for f, st in fields.items():
        mean, std = _validate_field_stats(f, st, require_bounds=False)
        raw = _row_value(row, f)
        if raw is _MISSING:
            raise NormalizationError("campo %r ausente na linha" % (f,))
        v = _to_finite_float(raw, "campo %r" % (f,))
        if std == 0:
            scaled = 0.0
        else:
            scaled = (v - mean) / std
            if not math.isfinite(scaled):
                raise NormalizationError("campo %r produziu valor normalizado não finito" % (f,))
        out = _with_value(out, f, scaled)
    return out
