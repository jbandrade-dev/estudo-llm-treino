"""Validação versionada de ExperimentSpec, RunManifest e Review.

Resultado de validação (OK / PENDENTE / FAIL) é vocabulário próprio e NÃO se
confunde com run_state, review_verdict, promotion ou issue_state (CONVENTIONS.md).
"""

import json
import math
import posixpath
import unicodedata
from functools import lru_cache
from pathlib import Path

from .minischema import validate as _schema_validate

VALIDATOR_VERSION = "engmath-validate-run/1"
ERROR_CATALOG_VERSION = "engmath-validation-errors/1"

STATUS_OK = "OK"
STATUS_PENDENTE = "PENDENTE"
STATUS_FAIL = "FAIL"

_SCHEMA_DIR = Path(__file__).resolve().parent
SCHEMA_FILES = {
    "run_manifest": {"1": "run_manifest.v1.schema.json"},
    "experiment_spec": {"1": "experiment_spec.v1.schema.json"},
    "review": {"1": "review.v1.schema.json"},
}

# Catálogo versionado: código estável -> descrição. Mudança de significado exige nova versão do catálogo.
ERROR_CODES = {
    "E_INVALID_JSON": "arquivo ausente, ilegível ou JSON inválido (inclui chave duplicada, NaN/Infinity e overflow como 1e999)",
    "E_NON_FINITE": "número não finito (NaN, Infinity) em documento já carregado, inclusive em extensões x-*",
    "E_KIND_MISMATCH": "schema_version do documento não corresponde ao tipo esperado",
    "E_UNSUPPORTED_SCHEMA_VERSION": "versão de schema desconhecida",
    "E_MISSING_HASH": "hash ou commit obrigatório ausente",
    "E_MISSING_DATASET": "dataset (revisão, manifesto ou arquivos) ausente",
    "E_MISSING_AUTHORIZATION": "autorização e limites de execução ausentes",
    "E_MISSING_METRIC": "métrica planejada ou reportada ausente",
    "E_MISSING_FIELD": "outro campo obrigatório ausente",
    "E_INVALID_HASH": "hash ou commit com formato inválido",
    "E_INVALID_FORMAT": "valor fora do formato esperado",
    "E_TYPE": "tipo incorreto",
    "E_VALUE_NOT_ALLOWED": "valor fora do vocabulário ou da constante permitida",
    "E_RANGE": "número fora do intervalo",
    "E_SIZE": "tamanho de texto ou lista inválido",
    "E_UNKNOWN_FIELD": "campo não previsto no schema",
    "E_HOLDOUT_TRAINING": "holdout declarado como usado em treino, ou mesmo hash/caminho em arquivos de treino e holdout",
    "E_GPU_NOT_AUTHORIZED": "dispositivo CUDA sem autorização de GPU",
    "E_BUDGET_EXCEEDED": "consumo observado acima do limite autorizado",
    "E_REVIEWER_NOT_INDEPENDENT": "revisor igual ao executor",
}

# Mesmo pattern de $defs/text nos três schemas: ao menos um caractere que não seja espaço Unicode
# nem invisível comum (ZWSP/ZWNJ/ZWJ, word joiner, BOM). Verificado em test_schemas.
NONBLANK_PATTERN = "[^\\s\\u200b-\\u200d\\u2060\\ufeff]"

_HASH_FIELDS = {"sha256", "manifest_sha256", "config_hash", "commit", "reviewed_commit"}
_OBSERVED_LIMITS = (
    ("steps", "max_steps"), ("tokens", "max_tokens"), ("seconds", "max_seconds"),
    ("retries", "max_retries"), ("cost", "max_cost"),
)


@lru_cache(maxsize=None)
def load_schema(kind, version="1"):
    with open(_SCHEMA_DIR / SCHEMA_FILES[kind][version], encoding="utf-8") as fh:
        return json.load(fh)


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("chave duplicada: %r" % (key,))
        out[key] = value
    return out


def _no_constant(name):
    raise ValueError("constante não permitida: %s" % name)


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):  # 1e999 / -1e999 estouram para ±inf
        raise ValueError("número não finito (overflow): %s" % text)
    return value


def load_json_strict(path):
    """Lê JSON rejeitando chaves duplicadas, NaN/Infinity e overflow (1e999). Levanta ValueError/OSError."""
    text = Path(path).read_bytes().decode("utf-8-sig")
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
                      parse_float=_finite_float)


def _non_finite_paths(doc):
    """Caminhos (JSON Pointer) de floats não finitos em qualquer posição, inclusive extensões x-*."""
    found, stack = [], [("", doc)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, float) and not math.isfinite(node):
            found.append(path or "/")
        elif isinstance(node, dict):
            stack.extend(("%s/%s" % (path, str(k).replace("~", "~0").replace("/", "~1")), x) for k, x in node.items())
        elif isinstance(node, list):
            stack.extend(("%s/%d" % (path, i), x) for i, x in enumerate(node))
    return sorted(found)


def _err(code, path, message):
    return {"code": code, "path": path, "message": message}


def _classify(v):
    parts = v.path.split("/")[1:]
    last = parts[-1].replace("~1", "/").replace("~0", "~") if parts else ""
    path = v.path
    kw = v.keyword
    if kw == "required":
        if last in _HASH_FIELDS or path == "/config":
            return "E_MISSING_HASH"
        if path.startswith("/dataset"):
            return "E_MISSING_DATASET"
        if path.startswith("/authorization"):
            return "E_MISSING_AUTHORIZATION"
        if last in ("metrics", "metrics_planned") or path.startswith("/metrics"):
            return "E_MISSING_METRIC"
        return "E_MISSING_FIELD"
    if kw == "pattern":
        if last in _HASH_FIELDS:
            return "E_INVALID_HASH"
        if v.expected != NONBLANK_PATTERN:
            return "E_INVALID_FORMAT"
        # texto só com espaços/invisíveis equivale a vazio: mesma classificação de minLength
        for prefix, code in (("/metrics", "E_MISSING_METRIC"), ("/dataset", "E_MISSING_DATASET"),
                             ("/authorization", "E_MISSING_AUTHORIZATION")):
            if path.startswith(prefix):
                return code
        return "E_SIZE"
    if path == "/dataset/holdout_used_for_training":
        return "E_HOLDOUT_TRAINING"
    if path == "/authorization/gpu_authorized" and kw == "const":
        return "E_GPU_NOT_AUTHORIZED"
    if kw == "additionalProperties":
        return "E_UNKNOWN_FIELD"
    if kw == "type":
        return "E_TYPE"
    if kw in ("enum", "const"):
        return "E_VALUE_NOT_ALLOWED"
    if kw in ("minimum", "maximum", "exclusiveMinimum"):
        return "E_RANGE"
    if kw in ("minItems", "minLength"):
        if path.startswith("/metrics"):
            return "E_MISSING_METRIC"
        if path.startswith("/dataset"):
            return "E_MISSING_DATASET"
        if path.startswith("/authorization"):
            return "E_MISSING_AUTHORIZATION"
    return "E_SIZE"


def _norm_path(path):
    return posixpath.normpath(unicodedata.normalize("NFKC", path).replace("\\", "/")).casefold()


def _holdout_collisions(files):
    """Colisão CONHECIDA de hash ou caminho entre treino e holdout.

    Só compara o que o manifesto declara; não prova ausência de vazamento (conteúdo, duplicatas
    quase idênticas, derivados). Verificação de arquivos reais é de camada posterior.
    """
    train = [(i, f) for i, f in enumerate(files) if f["role"] == "train"]
    errors = []
    for i, held in enumerate(files):
        if held["role"] != "holdout":
            continue
        for j, tr in train:
            if held["sha256"] == tr["sha256"]:
                what = "mesmo sha256"
            elif _norm_path(held["path"]) == _norm_path(tr["path"]):
                what = "mesmo caminho"
            else:
                continue
            errors.append(_err("E_HOLDOUT_TRAINING", "/dataset/files/%d" % i,
                               "%s em holdout (files/%d) e treino (files/%d)" % (what, i, j)))
    return errors


def _semantic_manifest(doc):
    errors = _holdout_collisions(doc["dataset"]["files"])
    # observed ausente/parcial = não informado (desconhecido), nunca zero nem prova de orçamento respeitado.
    auth, obs = doc["authorization"], doc.get("observed", {})
    for obs_key, limit_key in _OBSERVED_LIMITS:
        if obs_key in obs and obs[obs_key] > auth[limit_key]:
            errors.append(_err("E_BUDGET_EXCEEDED", "/observed/" + obs_key,
                               "observado %s > autorizado %s (%s)" % (obs[obs_key], auth[limit_key], limit_key)))
    if doc["run_state"] == "COMPLETED":
        missing = [m for m in doc["metrics_planned"] if m not in doc["metrics"]["names"]]
        for name in missing:
            errors.append(_err("E_MISSING_METRIC", "/metrics/names", "métrica planejada não reportada: %s" % name))
    return errors


def _semantic_review(doc):
    # Compara declarações, não autentica ninguém. NFKC unifica formas largas/compatíveis (ex.: "ＡＢ" == "AB").
    norm = lambda s: " ".join(unicodedata.normalize("NFKC", s).split()).casefold()  # noqa: E731
    if norm(doc["reviewer"]["identity"]) == norm(doc["executor"]["identity"]):
        return [_err("E_REVIEWER_NOT_INDEPENDENT", "/reviewer/identity", "revisor deve ser diferente do executor")]
    return []


_SEMANTICS = {"run_manifest": _semantic_manifest, "review": _semantic_review}


def _pending_reasons(doc):
    reasons = ["run_state=%s: evidência de conclusão ainda não existe" % doc["run_state"]]
    for key in ("observed", "metrics", "artifacts"):
        if key not in doc:
            reasons.append("ausente (esperado até COMPLETED): " + key)
    return reasons


def validate_document(doc, kind=None):
    """Valida um documento já carregado. Retorna dict com kind, status, errors, pending."""
    sv = doc.get("schema_version") if isinstance(doc, dict) else None
    family, _, version = sv.partition("/") if isinstance(sv, str) else (None, "", "")
    if kind is None:
        kind = family if family in SCHEMA_FILES else "run_manifest"
    result = {"kind": kind, "status": STATUS_FAIL, "errors": [], "pending": []}

    if family in SCHEMA_FILES and family != kind:
        result["errors"].append(_err("E_KIND_MISMATCH", "/schema_version",
                                     "documento é %s, esperado %s" % (family, kind)))
        return result
    if family == kind and version not in SCHEMA_FILES[kind]:
        result["errors"].append(_err("E_UNSUPPORTED_SCHEMA_VERSION", "/schema_version",
                                     "versão %r não suportada; suportadas: %s" % (version, ", ".join(sorted(SCHEMA_FILES[kind])))))
        return result

    for path in _non_finite_paths(doc):
        result["errors"].append(_err("E_NON_FINITE", path, "número não finito (NaN/Infinity)"))
    if result["errors"]:
        return result

    violations = _schema_validate(doc, load_schema(kind))
    seen = set()
    for v in violations:
        err = _err(_classify(v), v.path or "/", v.message)
        if (err["code"], err["path"]) not in seen:  # ex.: "" viola minLength e pattern ao mesmo tempo
            seen.add((err["code"], err["path"]))
            result["errors"].append(err)
    if not violations and kind in _SEMANTICS:
        result["errors"].extend(_SEMANTICS[kind](doc))

    if result["errors"]:
        return result
    if kind == "run_manifest" and doc["run_state"] in ("PLANNED", "RUNNING"):
        result["status"] = STATUS_PENDENTE
        result["pending"] = _pending_reasons(doc)
    else:
        result["status"] = STATUS_OK
    return result


def validate_file(path, kind=None):
    try:
        doc = load_json_strict(path)
    except (OSError, ValueError) as exc:  # UnicodeDecodeError e JSONDecodeError são ValueError
        return {"kind": kind or "run_manifest", "status": STATUS_FAIL, "pending": [],
                "errors": [_err("E_INVALID_JSON", "/", str(exc))]}
    return validate_document(doc, kind)
