"""Validador mínimo de JSON Schema (subconjunto), somente stdlib.

Implementa apenas as palavras-chave usadas pelos schemas de harness/schemas/.
Palavra-chave desconhecida levanta SchemaError: nunca é ignorada em silêncio.
"""

import json
import re
from dataclasses import dataclass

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


def validate(instance, schema):
    """Retorna a lista de Violation (vazia se a instância é válida)."""
    out = []
    _check(instance, schema, schema, "", out)
    return out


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
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise SchemaError("tipo desconhecido: %r" % (name,))


def _eq(a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _resolve(root, ref):
    if not ref.startswith("#/"):
        raise SchemaError("apenas $ref local é suportado: %r" % (ref,))
    node = root
    for token in ref[2:].split("/"):
        node = node[token.replace("~1", "/").replace("~0", "~")]
    return node


def _check(value, schema, root, path, out):
    for key in schema:
        if key in _ANNOTATIONS or key.startswith("x-"):
            continue
        if key not in _KEYWORDS:
            raise SchemaError("palavra-chave não suportada: %r" % (key,))

    if "$ref" in schema:
        _check(value, _resolve(root, schema["$ref"]), root, path, out)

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
        # \Z evita que "$" aceite uma quebra de linha final.
        if "pattern" in schema and not re.search("(?:%s)\\Z" % schema["pattern"], value):
            out.append(Violation(path, "pattern", "não casa com %s" % schema["pattern"]))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append(Violation(path, "minimum", "menor que %s" % schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            out.append(Violation(path, "maximum", "maior que %s" % schema["maximum"]))
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            out.append(Violation(path, "exclusiveMinimum", "não maior que %s" % schema["exclusiveMinimum"]))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            out.append(Violation(path, "minItems", "menos de %d itens" % schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            out.append(Violation(path, "maxItems", "mais de %d itens" % schema["maxItems"]))
        if schema.get("uniqueItems"):
            seen = [json.dumps(v, sort_keys=True) for v in value]
            if len(set(seen)) != len(seen):
                out.append(Violation(path, "uniqueItems", "itens repetidos"))
        if "items" in schema:
            for i, item in enumerate(value):
                _check(item, schema["items"], root, _pointer(path, i), out)

    if isinstance(value, dict):
        props = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for name in schema.get("required", []):
            if name not in value:
                out.append(Violation(_pointer(path, name), "required", "campo obrigatório ausente: %s" % name))
        for name, item in value.items():
            matched = False
            if name in props:
                matched = True
                _check(item, props[name], root, _pointer(path, name), out)
            for pat, sub in patterns.items():
                if re.search(pat, name):
                    matched = True
                    _check(item, sub, root, _pointer(path, name), out)
            if not matched and "additionalProperties" in schema:
                extra = schema["additionalProperties"]
                if extra is False:
                    out.append(Violation(_pointer(path, name), "additionalProperties", "campo não previsto: %s" % name))
                elif extra is not True:
                    _check(item, extra, root, _pointer(path, name), out)

    for sub in schema.get("allOf", []):
        _check(value, sub, root, path, out)

    if "if" in schema:
        probe = []
        _check(value, schema["if"], root, path, probe)
        branch = schema.get("then") if not probe else schema.get("else")
        if branch is not None:
            _check(value, branch, root, path, out)
