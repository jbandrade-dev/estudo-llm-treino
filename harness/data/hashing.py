"""Hash dos bytes brutos (autoridade de integridade) e leitura estrita de JSONL.

O SHA-256 dos bytes brutos é a única autoridade de integridade. O hash "LF-normalizado" existe só para dizer, de
forma explícita e separada, que dois arquivos têm o mesmo conteúdo semântico apesar de CRLF/LF; nunca substitui o hash
bruto nem é aceito no lugar dele.
"""

import hashlib
import json

BOM = b"\xef\xbb\xbf"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lf_normalized_sha256(data):
    """Hash do conteúdo com CRLF trocado por LF. Informativo (equivalência semântica), nunca autoridade."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def line_endings(data):
    """Resumo dos finais de linha dos bytes brutos. kind: lf, crlf, mixed ou none (sem quebra de linha)."""
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    cr = data.count(b"\r") - crlf  # CR isolado
    if lf == 0 and cr == 0:
        kind = "crlf" if crlf else "none"
    elif crlf == 0 and cr == 0:
        kind = "lf"
    else:
        kind = "mixed"
    return {"kind": kind, "lf": lf, "crlf": crlf, "cr": cr, "final_newline": data.endswith(b"\n"), "bom": data.startswith(BOM)}


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("chave duplicada: %r" % (key,))
        out[key] = value
    return out


def _no_constant(name):
    raise ValueError("constante não permitida: %s" % name)


def has_surrogate(obj):
    """True se alguma chave ou string em obj tem surrogate isolado (ex.: '\\ud800'), que não é UTF-8 válido."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if any("\ud800" <= ch <= "\udfff" for ch in cur):
                return True
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return False


def finite_float(token):
    """parse_float estrito: número JSON que estoura o double (ex.: 1e999) é erro, nunca inf em silêncio."""
    value = float(token)
    if value in (float("inf"), float("-inf")) or value != value:
        raise ValueError("número não finito: %s" % token)
    return value


def parse_jsonl(data):
    """Lê JSONL estrito a partir dos bytes brutos. Retorna (registros, problemas).

    registros: lista de (número_da_linha, dict). problemas: lista de (código, mensagem). Linha em branco, objeto
    inválido, chave duplicada, NaN/Infinity, UTF-8 inválido e BOM são problemas, nunca ignorados em silêncio.
    """
    problems = []
    if data.startswith(BOM):
        problems.append(("E_BOM", "arquivo começa com BOM UTF-8"))
        data = data[len(BOM):]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [], problems + [("E_ENCODING", "UTF-8 inválido: %s" % exc)]
    if not text:
        return [], problems
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    records = []
    for number, line in enumerate(lines, 1):
        if line.endswith("\r"):
            line = line[:-1]
        if not line.strip():
            problems.append(("E_BLANK_LINE", "linha %d em branco" % number))
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_no_duplicates, parse_constant=_no_constant, parse_float=finite_float)
        except (ValueError, RecursionError) as exc:
            problems.append(("E_INVALID_JSON", "linha %d: %s" % (number, exc)))
            continue
        if not isinstance(obj, dict):
            problems.append(("E_INVALID_JSON", "linha %d: registro não é objeto" % number))
            continue
        if has_surrogate(obj):
            problems.append(("E_INVALID_JSON", "linha %d: surrogate Unicode isolado" % number))
            continue
        records.append((number, obj))
    return records, problems


def get_path(obj, dotted):
    """Valor em obj seguindo 'a.b.c'. Retorna (achou, valor)."""
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur
