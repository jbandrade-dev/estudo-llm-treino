"""Validação versionada de ExperimentSpec, RunManifest e Review.

Resultado de validação (OK / PENDENTE / FAIL) é vocabulário próprio e NÃO se
confunde com run_state, review_verdict, promotion ou issue_state (CONVENTIONS.md).
"""

import json
import math
import re
import sys
import unicodedata
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from .minischema import exact as _exact, validate as _schema_validate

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
    "E_INVALID_JSON": "arquivo ausente, ilegível ou JSON inválido (inclui chave duplicada, NaN/Infinity, número com mais de "
                      "400 caracteres e número não nulo fora da faixa finita de double, com qualquer expoente: overflow "
                      "como 1e999, underflow como 1e-999)",
    "E_NON_FINITE": "número não finito (NaN, Infinity) em documento já carregado, inclusive em extensões x-*",
    "E_INVALID_UNICODE": "texto ou chave com surrogate isolado (Unicode inválido), em qualquer posição, inclusive extensões x-*",
    "E_KIND_MISMATCH": "schema_version do documento não corresponde ao tipo esperado",
    "E_UNSUPPORTED_SCHEMA_VERSION": "versão de schema desconhecida",
    "E_MISSING_HASH": "hash ou commit obrigatório ausente",
    "E_MISSING_DATASET": "dataset (revisão, manifesto ou arquivos) ausente",
    "E_MISSING_AUTHORIZATION": "autorização e limites de execução ausentes",
    "E_MISSING_METRIC": "métrica planejada ou reportada ausente",
    "E_MISSING_FIELD": "outro campo obrigatório ausente",
    "E_INVALID_HASH": "hash ou commit com formato inválido",
    "E_INVALID_PATH": "caminho fora da política repo-relative portátil (absoluto, '\\', '.'/'..', segmento vazio, "
                      "alias ou nome reservado do Windows, caractere proibido)",
    "E_INVALID_FORMAT": "valor fora do formato esperado (inclui caractere de controle não permitido em texto ou nome)",
    "E_TYPE": "tipo incorreto",
    "E_VALUE_NOT_ALLOWED": "valor fora do vocabulário ou da constante permitida",
    "E_RANGE": "número fora do intervalo (inclui, em documento já carregado, fora da faixa de double normal)",
    "E_SIZE": "tamanho de texto ou lista inválido (inclui identidade com chave canônica vazia)",
    "E_UNKNOWN_FIELD": "campo não previsto no schema",
    "E_HOLDOUT_TRAINING": "holdout declarado como usado em treino, ou mesmo hash/caminho em arquivos de treino e holdout",
    "E_GPU_NOT_AUTHORIZED": "dispositivo CUDA sem autorização de GPU",
    "E_BUDGET_EXCEEDED": "consumo observado acima do limite autorizado",
    "E_REVIEWER_NOT_INDEPENDENT": "identidade declarada do revisor equivalente à do executor (canonicalizada; não autentica)",
}

# Classes de caracteres explícitas (\uXXXX, só BMP), idênticas em Python re e ECMA-262 com ou sem flag u:
# nada de \s, \d, \w, \p nem '.'. Os schemas repetem estes textos literalmente (verificado em test_schemas).
# O complemento fora do BMP é procedural (PROCEDURAL_PATTERNS, abaixo).
_C0_C1 = "\\u0000-\\u001f\\u007f-\\u009f"
_C0_C1_EXCEPT_TAB_LF_CR = "\\u0000-\\u0008\\u000b\\u000c\\u000e-\\u001f\\u007f-\\u009f"
_SPACES = "\\u0020\\u00a0\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000"  # Zs
_NON_ASCII_SPACES = "\\u00a0\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000"
_LINE_SEPARATORS = "\\u2028\\u2029"  # Zl, Zp
_BIDI_CONTROLS = "\\u202a-\\u202e\\u2066-\\u2069"  # embedding, override, isolate
# Cf do BMP + ignoráveis por padrão do BMP (CGJ, preenchedores Hangul, Khmer, seletores de variação, U+2065, U+FFF0-FFF8)
_FORMAT_AND_IGNORABLE = (
    "\\u00ad\\u034f\\u0600-\\u0605\\u061c\\u06dd\\u070f\\u0890\\u0891\\u08e2\\u115f\\u1160\\u17b4\\u17b5"
    "\\u180b-\\u180f\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u206f\\u3164\\ufe00-\\ufe0f\\ufeff\\uffa0\\ufff0-\\ufffb"
)
_NONCHARACTERS = "\\ufdd0-\\ufdef\\ufffe\\uffff"

# Texto significativo: ao menos um caractere fora de controles, espaços, separadores, formato/ignoráveis,
# braille em branco e não caracteres.
NONBLANK_PATTERN = "[^" + _C0_C1 + _SPACES + _LINE_SEPARATORS + _FORMAT_AND_IGNORABLE + "\\u2800" + _NONCHARACTERS + "]"
# Texto livre: tab/LF/CR permitidos; demais C0/C1, controles bidi e não caracteres proibidos.
TEXT_CHARS_PATTERN = "^[^" + _C0_C1_EXCEPT_TAB_LF_CR + _BIDI_CONTROLS + _NONCHARACTERS + "]*$"
# Nome/identificador (identidade, modelo, métrica, revisão): nenhum controle, separador, formato ou ignorável.
NAME_CHARS_PATTERN = "^[^" + _C0_C1 + _LINE_SEPARATORS + _FORMAT_AND_IGNORABLE + _NONCHARACTERS + "]*$"
# Caminho repo-relative portátil, só '/' como separador.
PATH_CHARS_PATTERN = ("^[^" + _C0_C1 + _LINE_SEPARATORS + _FORMAT_AND_IGNORABLE + _NONCHARACTERS + _NON_ASCII_SPACES
                      + '"*:<>?\\\\|]*$')
PATH_SEGMENTS_PATTERN = "^[^/]+(?:/[^/]+)*$"  # não absoluto, sem segmento vazio nem '/' final
# Nenhum segmento termina com '.' ou ' ' (cobre '.', '..' e aliases que o Windows remove) nem contém nome curto 8.3 (~N).
PATH_ALIASES_PATTERN = "^(?!(?:[^/]*/)*[^/]*(?:[. ](?:/|$)|~[0-9]))"
# Nenhum segmento é dispositivo reservado do Windows (com ou sem extensão, qualquer caixa).
PATH_DEVICES_PATTERN = (
    "^(?!(?:[^/]*/)*(?:[Cc][Oo][Nn](?:[Ii][Nn]\\$|[Oo][Uu][Tt]\\$)?|[Pp][Rr][Nn]|[Aa][Uu][Xx]|[Nn][Uu][Ll]"
    "|(?:[Cc][Oo][Mm]|[Ll][Pp][Tt])[0-9\\u00b9\\u00b2\\u00b3])(?:[. ][^/]*)?(?:/|$))"
)
PATH_PATTERNS = (PATH_CHARS_PATTERN, PATH_SEGMENTS_PATTERN, PATH_ALIASES_PATTERN, PATH_DEVICES_PATTERN)
PATH_MAX_LENGTH = 4096

# Fora do BMP (R3-02), mesma política. Um caractere suplementar é um code point em Python e em ECMA com flag u, mas
# um par de surrogates sem a flag: nenhuma classe tem o mesmo significado nos três, então os schemas continuam só BMP
# e o validador aplica estas faixas de forma procedural a todo valor sujeito ao pattern, com o mesmo código de erro.
# Formato (Cf) e ignoráveis por padrão suplementares (Unicode 16): Kaithi, controles de hieróglifos egípcios,
# taquigrafia, notação musical, tags e seletores de variação U+E0100-E01EF (bloco E0000-E0FFF inteiro).
SUPPLEMENTARY_FORMAT_AND_IGNORABLE = (
    (0x110BD, 0x110BD), (0x110CD, 0x110CD), (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
SUPPLEMENTARY_NONCHARACTERS = tuple((plane + 0xFFFE, plane + 0xFFFF) for plane in range(0x10000, 0x110000, 0x10000))


def _with_supplementary(pattern, ranges):
    head, close, tail = pattern.rpartition("]")  # última classe negada do pattern
    return head + "".join("\\U%08x-\\U%08x" % r for r in ranges) + close + tail


_SUPPLEMENTARY_ALL = SUPPLEMENTARY_FORMAT_AND_IGNORABLE + SUPPLEMENTARY_NONCHARACTERS
# Pattern do schema -> regex Python (escapes \U, não ECMA) com as faixas suplementares; só uso procedural.
PROCEDURAL_PATTERNS = {
    NONBLANK_PATTERN: _with_supplementary(NONBLANK_PATTERN, _SUPPLEMENTARY_ALL),
    TEXT_CHARS_PATTERN: _with_supplementary(TEXT_CHARS_PATTERN, SUPPLEMENTARY_NONCHARACTERS),
    NAME_CHARS_PATTERN: _with_supplementary(NAME_CHARS_PATTERN, _SUPPLEMENTARY_ALL),
    PATH_CHARS_PATTERN: _with_supplementary(PATH_CHARS_PATTERN, _SUPPLEMENTARY_ALL),
}

# Números do JSON bruto: valor decimal exato (sem arredondar para double), limitado em tamanho e à faixa finita de
# double normal, para que limites, contadores e gates signifiquem o mesmo em qualquer consumidor.
# Domínio lexical aceito: gramática de número do RFC 8259 (só dígitos ASCII), até 400 caracteres, e valor zero (qualquer
# expoente) ou de magnitude exata em [DBL_MIN, DBL_MAX]. O resto é rejeitado, nunca arredondado nem saturado.
MAX_NUMBER_CHARS = 400
_JSON_NUMBER = re.compile("(-?)(0|[1-9][0-9]*)(?:\\.([0-9]+))?(?:[eE]([-+]?[0-9]+))?")
_DBL_MAX = Decimal.from_float(sys.float_info.max)  # from_float: exato, sem consultar o contexto decimal
_DBL_MIN = Decimal.from_float(sys.float_info.min)  # menor double normal
# Faixa grosseira da ordem de grandeza decimal (10**e <= |x| < 10**(e+1)): fora dela o valor nem chega a Decimal.
_DBL_MAX_E10 = sys.float_info.max_10_exp  # 308
_DBL_MIN_E10 = sys.float_info.min_10_exp - 1  # -308

_SURROGATE = re.compile("[\\ud800-\\udfff]")
_HASH_FIELDS = {"sha256", "manifest_sha256", "config_hash", "commit", "reviewed_commit"}
_OBSERVED_LIMITS = (
    ("steps", "max_steps"), ("tokens", "max_tokens"), ("seconds", "max_seconds"),
    ("retries", "max_retries"), ("cost", "max_cost"),
)
# Ignoráveis por padrão (Default_Ignorable_Code_Point) além de Cc/Cf, inclusive fora do BMP.
_DEFAULT_IGNORABLE = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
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


def _magnitude(value):
    value = _exact(value)  # float -> Decimal exato: nada de comparação mista float/Decimal (FloatOperation)
    return value.copy_abs() if isinstance(value, Decimal) else abs(value)  # copy_abs não arredonda pelo contexto


def _range_problem(value):
    """None se o número finito é zero ou está na faixa de double normal; senão 'overflow' ou 'underflow'."""
    magnitude = _magnitude(value)
    if magnitude > _DBL_MAX:
        return "overflow"
    if magnitude and magnitude < _DBL_MIN:
        return "underflow"
    return None


def _number_token(text):
    if len(text) > MAX_NUMBER_CHARS:
        raise ValueError("número com mais de %d caracteres" % MAX_NUMBER_CHARS)
    match = _JSON_NUMBER.fullmatch(text)
    if match is None:
        raise ValueError("número fora da gramática JSON: %s" % text)
    return match


def _exact_decimal(text):
    """Token com fração ou expoente -> Decimal exato, sem depender do contexto decimal do chamador.

    A ordem de grandeza é calculada do texto antes da conversão: expoente que Decimal não representa
    (1e99999999999999999999) também é FAIL estruturado, e zero continua zero com qualquer expoente.
    """
    sign, whole, frac, exponent = _number_token(text).groups(default="")
    digits = (whole + frac).lstrip("0")
    if not digits:  # zero exato: o expoente não muda o valor e não é guardado
        return Decimal(sign + whole + ("." + frac if frac else ""))
    magnitude = int(exponent or "0") - len(frac) + len(digits) - 1
    if magnitude > _DBL_MAX_E10:
        raise ValueError("número fora da faixa finita de double (overflow): %s" % text)
    if magnitude < _DBL_MIN_E10:
        raise ValueError("número fora da faixa finita de double (underflow): %s" % text)
    value = Decimal(text)  # exato: 30.000000000000001 continua fracionário; expoente já limitado, sem sinal decimal
    problem = _range_problem(value)
    if problem:
        raise ValueError("número fora da faixa finita de double (%s): %s" % (problem, text))
    return value


def _bounded_int(text):
    _number_token(text)
    value = int(text)
    if _range_problem(value):
        raise ValueError("número fora da faixa finita de double (overflow): %d dígitos" % len(text.lstrip("-")))
    return value


def load_json_strict(path):
    """Lê JSON rejeitando chaves duplicadas, NaN/Infinity, números longos demais ou fora da faixa de double.

    Números com fração ou expoente viram Decimal exato (3.0 continua inteiro, como no draft); inteiros viram int.
    Não depende do contexto decimal do chamador (precisão, traps) nem altera seus flags. Levanta ValueError/OSError.
    """
    text = Path(path).read_bytes().decode("utf-8-sig")
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
                      parse_float=_exact_decimal, parse_int=_bounded_int)


def _is_finite(value):
    if isinstance(value, Decimal):
        return value.is_finite()
    return not isinstance(value, float) or math.isfinite(value)


def _pointer(path, token):
    return "%s/%s" % (path, str(token).replace("~", "~0").replace("/", "~1"))


def _value_errors(doc):
    """Números não finitos ou fora da faixa e surrogates isolados em qualquer posição, inclusive chaves e extensões x-*."""
    found, stack = [], [("", doc)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, bool) or node is None:
            continue
        if isinstance(node, str):
            if _SURROGATE.search(node):
                found.append(_err("E_INVALID_UNICODE", path or "/", "texto com surrogate isolado (Unicode inválido)"))
        elif isinstance(node, (int, float, Decimal)):
            if not _is_finite(node):
                found.append(_err("E_NON_FINITE", path or "/", "número não finito (NaN/Infinity)"))
            elif _range_problem(node):
                found.append(_err("E_RANGE", path or "/", "número fora da faixa finita de double (%s)" % _range_problem(node)))
        elif isinstance(node, dict):
            for key, child in node.items():
                child_path = _pointer(path, key)
                if isinstance(key, str) and _SURROGATE.search(key):
                    found.append(_err("E_INVALID_UNICODE", child_path, "chave com surrogate isolado (Unicode inválido)"))
                stack.append((child_path, child))
        elif isinstance(node, list):
            stack.extend((_pointer(path, i), x) for i, x in enumerate(node))
    return sorted(found, key=lambda e: (e["path"], e["code"]))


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
        if v.expected in PATH_PATTERNS:
            return "E_INVALID_PATH"
        if v.expected != NONBLANK_PATTERN:
            return "E_INVALID_FORMAT"
        # texto só com espaços/invisíveis/controles equivale a vazio: mesma classificação de minLength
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
    """Chave de colisão de caminho já aceito pela gramática portátil (sem '\\', '.', '..', aliases do Windows).

    NFKC + casefold: sistemas sem distinção de caixa e normalização Unicode (NFC/NFD) não separam essas grafias.
    """
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", path).casefold())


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
    # Comparação exata: int, float e Decimal se comparam sem arredondamento (float como Decimal exato, sem FloatOperation).
    auth, obs = doc["authorization"], doc.get("observed", {})
    for obs_key, limit_key in _OBSERVED_LIMITS:
        if obs_key in obs and _exact(obs[obs_key]) > _exact(auth[limit_key]):
            errors.append(_err("E_BUDGET_EXCEEDED", "/observed/" + obs_key,
                               "observado %s > autorizado %s (%s)" % (obs[obs_key], auth[limit_key], limit_key)))
    if doc["run_state"] == "COMPLETED":
        missing = [m for m in doc["metrics_planned"] if m not in doc["metrics"]["names"]]
        for name in missing:
            errors.append(_err("E_MISSING_METRIC", "/metrics/names", "métrica planejada não reportada: %s" % name))
    return errors


def _ignorable(ch):
    cp = ord(ch)
    return unicodedata.category(ch) in ("Cc", "Cf") or any(lo <= cp <= hi for lo, hi in _DEFAULT_IGNORABLE)


def _identity_key(text):
    """Forma canônica de uma identidade DECLARADA: NFKC, espaços colapsados, ignoráveis removidos, casefold.

    Igualdade da chave indica declarações equivalentes; diferença não prova pessoas ou agentes distintos.
    """
    words = ("".join(ch for ch in word if not _ignorable(ch)) for word in unicodedata.normalize("NFKC", text).split())
    return unicodedata.normalize("NFKC", " ".join(w for w in words if w).casefold())


def _semantic_review(doc):
    # Compara declarações, não autentica ninguém. NFKC unifica formas largas/compatíveis (ex.: "ＡＢ" == "AB").
    # Identidade cuja chave canônica é vazia equivale a ausente: nunca conta como distinta de outra.
    empty = [_err("E_SIZE", "/%s/identity" % role, "identidade declarada vazia após canonicalização")
             for role in ("executor", "reviewer") if not _identity_key(doc[role]["identity"])]
    if empty:
        return empty
    if _identity_key(doc["reviewer"]["identity"]) == _identity_key(doc["executor"]["identity"]):
        return [_err("E_REVIEWER_NOT_INDEPENDENT", "/reviewer/identity",
                     "identidade declarada do revisor equivale à do executor (comparação de declaração, não autenticação)")]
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

    result["errors"].extend(_value_errors(doc))
    if result["errors"]:
        return result

    violations = _schema_validate(doc, load_schema(kind), PROCEDURAL_PATTERNS)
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
    # UnicodeDecodeError e JSONDecodeError são ValueError; ArithmeticError (inclui DecimalException) é só defesa:
    # o domínio lexical de _exact_decimal já impede sinal decimal.
    except (OSError, ValueError, ArithmeticError) as exc:
        return {"kind": kind or "run_manifest", "status": STATUS_FAIL, "pending": [],
                "errors": [_err("E_INVALID_JSON", "/", str(exc))]}
    return validate_document(doc, kind)
