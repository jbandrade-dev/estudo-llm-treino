"""Caminhos exclusivos (por componente, conservador com aliases Windows) e ciclos."""

import re
import unicodedata

_RESERVED = {"con", "prn", "aux", "nul", "conin$", "conout$", *("com%d" % i for i in range(1, 10)), *("lpt%d" % i for i in range(1, 10))}


class PathInvalid(ValueError):
    pass


def normalize_path(raw):
    """Tupla de componentes em minúsculas (NFKC + casefold). Qualquer alias suspeito levanta PathInvalid (fail-closed)."""
    p = unicodedata.normalize("NFKC", (raw or "")).strip().replace("\\", "/")
    if not p:
        raise PathInvalid("path vazio")
    if re.match(r"^[A-Za-z]:", p) or p.startswith("/"):
        raise PathInvalid("path absoluto ou com drive: %r" % raw)
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") or (ch.isspace() and ch != " ") for ch in p):
        raise PathInvalid("caractere de controle, invisível ou espaço incomum no path")
    if p.endswith("/"):
        p = p[:-1]
    parts = p.split("/")
    if not p or any(c == "" for c in parts):
        raise PathInvalid("segmento vazio no path: %r" % raw)
    out = []
    for comp in parts:
        if comp in (".", ".."):
            raise PathInvalid("componente '.' ou '..': %r" % raw)
        if comp.endswith(".") or comp.endswith(" ") or comp.startswith(" "):
            raise PathInvalid("componente com ponto/espaço nas bordas (alias Windows): %r" % raw)
        if re.search(r'[:*?<>|"]', comp):
            raise PathInvalid("caractere reservado no Windows (':' inclui stream alternativo): %r" % raw)
        if re.search(r"~\d", comp):
            raise PathInvalid("nome curto 8.3 suspeito: %r" % raw)
        if comp.split(".")[0].rstrip().casefold() in _RESERVED:
            raise PathInvalid("nome de dispositivo reservado: %r" % raw)
        out.append(comp.casefold())
    return tuple(out)


def overlaps(a, b):
    """Prefixo por componente: foo não colide com foobar; foo/bar colide com foo."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def normalize_all(paths):
    return [normalize_path(p) for p in paths]


def find_cycle(graph):
    """graph: {n: [deps]}. Devolve lista com um ciclo ou None. Iterativo, determinístico."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {}
    for start in sorted(graph):
        if color.get(start, WHITE) != WHITE:
            continue
        stack = [(start, iter(sorted(graph.get(start, []))))]
        color[start] = GRAY
        path = [start]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                color[node] = BLACK
                stack.pop()
                path.pop()
                continue
            c = color.get(nxt, WHITE)
            if c == GRAY:
                return path[path.index(nxt):] + [nxt]
            if c == WHITE and nxt in graph:
                color[nxt] = GRAY
                stack.append((nxt, iter(sorted(graph.get(nxt, [])))))
                path.append(nxt)
    return None
