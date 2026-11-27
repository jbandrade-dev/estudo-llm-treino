"""Validador mínimo de JSON Schema (subconjunto), somente stdlib.

Implementa apenas as palavras-chave usadas pelos schemas de harness/schemas/.
Palavra-chave desconhecida levanta SchemaError: nunca é ignorada em silêncio.
Números podem ser int, float ou Decimal (exato); comparações entre eles não arredondam e não dependem do contexto
decimal do chamador (float vira Decimal exato antes de comparar, ver exact).
"""

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal

_NUMBER = (int, float, Decimal)
_ANNOTATIONS = {"$schema", "$id", "$comment", "$defs", "title", "description", "default", "examples"}
_KEYWORDS = {
    "$ref", "type", "enum", "const", "minLength", "maxLength", "pattern",
    "minimum", "maximum", "exclusiveMinimum", "minItems", "maxItems",
    "uniqueItems", "items", "required", "properties", "patternProperties",
    "additionalProperties", "allOf", "if", "then", "else",
}


class SchemaError(Exception):
    """O schema usa construção fora do subconjunto suportado."""


@dataclass(frozen=True)
class Violation:
    path: str  # JSON Pointer da instância
    keyword: str
    message: str
    expected: object = None  # valor da palavra-chave (ex.: o pattern) que originou a violação


def validate(instance, schema, patterns=None):
    """Retorna a lista de Violation (vazia se a instância é válida).

    O schema inteiro é inspecionado antes: palavra-chave desconhecida em qualquer
    subschema (visitado ou não pela instância) levanta SchemaError.
    patterns: mapa opcional pattern do schema -> regex Python mais estrita (regra procedural do chamador);
    a Violation continua citando o pattern do schema.
    """
    _check_keywords(schema)
    out = []
    _check(instance, schema, schema, "", out, patterns or {})
    return out


def exact(value):
    """float finito -> Decimal exato; demais valores inalterados.

    Comparar float com Decimal marca FloatOperation no contexto decimal do chamador, ou levanta exceção se esse sinal
    for trap. Decimal.from_float é conversão explícita e exata: não consulta nem altera o contexto.
    """
    return Decimal.from_float(value) if isinstance(value, float) and math.isfinite(value) else value


def _check_keywords(schema):
    if not isinstance(schema, dict):
        return
    for key, value in schema.items():
        if key in ("properties", "patternProperties", "$defs"):
            for sub in value.values():
                _check_keywords(sub)
        elif key in ("items", "additionalProperties", "if", "then", "else"):
            _check_keywords(value)
        elif key == "allOf":
            for sub in value:
                _check_keywords(sub)
        elif key not in _ANNOTATIONS and key not in _KEYWORDS and not key.startswith("x-"):
            raise SchemaError("palavra-chave não suportada: %r" % (key,))


def _ecma_pattern(pattern):
    """Traduz o '$' de fim de texto (ECMA-262, sem flag multiline) para '\\Z' do Python.

    '$' do Python também casa antes de uma quebra de linha final; no JSON Schema (ECMA-262) não.
    O pattern continua sem âncora implícita (busca, como no draft).
    """
    out, i, in_class = [], 0, False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            out.append(pattern[i:i + 2])
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "$" and not in_class:
            ch = "\\Z"
        out.append(ch)
        i += 1
    return "".join(out)


def _canon(value):
    """Forma hashável para uniqueItems: 1 e 1.0 são iguais; True e 1 são distintos."""
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, _NUMBER):  # hash/igualdade numéricos são consistentes entre int, float e Decimal
        return ("n", exact(value))
    if isinstance(value, list):
        return ("l", tuple(_canon(v) for v in value))
    if isinstance(value, dict):
        return ("d", frozenset((k, _canon(v)) for k, v in value.items()))
    return ("v", value)


def _finite(value):
    if isinstance(value, Decimal):
        return value.is_finite()
    return not isinstance(value, float) or math.isfinite(value)


def _integral(value):
    if isinstance(value, float):
        return math.isfinite(value) and value.is_integer()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return False
        _, digits, exponent = value.as_tuple()
        return exponent >= 0 or not any(digits[exponent:])  # 30.000 sim; 30.000000000000001 não
    return isinstance(value, int)


def _pointer(path, token):
    return path + "/" + str(token).replace("~", "~0").replace("/", "~1")


def _is_type(value, name):
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    # Como no draft, 3.0 é integer. NaN/Infinity não são números válidos aqui (JSON não os define).
    if name == "integer":
        return not isinstance(value, bool) and _integral(value)
    if name == "number":
        return isinstance(value, _NUMBER) and not isinstance(value, bool) and _finite(value)
    raise SchemaError("tipo desconhecido: %r" % (name,))


def _eq(a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return exact(a) == exact(b)


def _resolve(root, ref):
    if not ref.startswith("#/"):
        raise SchemaError("apenas $ref local é suportado: %r" % (ref,))
    node = root
    for token in ref[2:].split("/"):
        node = node[token.replace("~1", "/").replace("~0", "~")]
    return node


def _check(value, schema, root, path, out, patterns):
    for key in schema:
        if key in _ANNOTATIONS or key.startswith("x-"):
            continue
        if key not in _KEYWORDS:
            raise SchemaError("palavra-chave não suportada: %r" % (key,))

    if "$ref" in schema:
        _check(value, _resolve(root, schema["$ref"]), root, path, out, patterns)

    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, n) for n in names):
            out.append(Violation(path, "type", "esperado tipo %s" % "|".join(names)))
            return

    if "enum" in schema and not any(_eq(value, e) for e in schema["enum"]):
        out.append(Violation(path, "enum", "valor fora de %s" % json.dumps(schema["enum"], ensure_ascii=False)))
    if "const" in schema and not _eq(value, schema["const"]):
        out.append(Violation(path, "const", "esperado valor constante %s" % json.dumps(schema["const"])))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            out.append(Violation(path, "minLength", "texto menor que %d" % schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            out.append(Violation(path, "maxLength", "texto maior que %d" % schema["maxLength"]))
        if "pattern" in schema:
            regex = patterns.get(schema["pattern"], schema["pattern"])
            if not re.search(_ecma_pattern(regex), value):
                out.append(Violation(path, "pattern", "não casa com %s" % schema["pattern"], schema["pattern"]))

    if isinstance(value, _NUMBER) and not isinstance(value, bool) and _finite(value):
        number = exact(value)
        if "minimum" in schema and number < exact(schema["minimum"]):
            out.append(Violation(path, "minimum", "menor que %s" % schema["minimum"]))
        if "maximum" in schema and number > exact(schema["maximum"]):
            out.append(Violation(path, "maximum", "maior que %s" % schema["maximum"]))
        if "exclusiveMinimum" in schema and number <= exact(schema["exclusiveMinimum"]):
            out.append(Violation(path, "exclusiveMinimum", "não maior que %s" % schema["exclusiveMinimum"]))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            out.append(Violation(path, "minItems", "menos de %d itens" % schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            out.append(Violation(path, "maxItems", "mais de %d itens" % schema["maxItems"]))
        if schema.get("uniqueItems"):
            seen = [_canon(v) for v in value]
            if len(set(seen)) != len(seen):
                out.append(Violation(path, "uniqueItems", "itens repetidos"))
        if "items" in schema:
            for i, item in enumerate(value):
                _check(item, schema["items"], root, _pointer(path, i), out, patterns)

    if isinstance(value, dict):
        props = schema.get("properties", {})
        pattern_props = schema.get("patternProperties", {})
        for name in schema.get("required", []):
            if name not in value:
                out.append(Violation(_pointer(path, name), "required", "campo obrigatório ausente: %s" % name))
        for name, item in value.items():
            matched = False
            if name in props:
                matched = True
                _check(item, props[name], root, _pointer(path, name), out, patterns)
            for pat, sub in pattern_props.items():
                if re.search(pat, name):
                    matched = True
                    _check(item, sub, root, _pointer(path, name), out, patterns)
            if not matched and "additionalProperties" in schema:
                extra = schema["additionalProperties"]
                if extra is False:
                    out.append(Violation(_pointer(path, name), "additionalProperties", "campo não previsto: %s" % name))
                elif extra is not True:
                    _check(item, extra, root, _pointer(path, name), out, patterns)

    for sub in schema.get("allOf", []):
        _check(value, sub, root, path, out, patterns)

    if "if" in schema:
        probe = []
        _check(value, schema["if"], root, path, probe, patterns)
        branch = schema.get("then") if not probe else schema.get("else")
        if branch is not None:
            _check(value, branch, root, path, out, patterns)
