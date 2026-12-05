"""Parsers puros. Tolerantes à leitura (duas gerações de CLAIM), estritos na escrita. Falham fechado."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional, Tuple

from . import FORMAT_VERSION
from .timeutil import TimeError, add_hours, parse_utc

VERDICTS = ("PASS", "NEEDS_CHANGES", "BLOCKED", "INVALIDATED", "INCONCLUSIVO")
SHA40 = re.compile(r"^[0-9a-f]{40}$")
CLAIM_ID = re.compile(r"^(?:[0-9a-f]{12}|legacy:\d+)$")
_KEYLINE = re.compile(r"^([a-z_]+):[ \t]*(.*)$")
_ISO = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z"
_BRANCH = re.compile(r"^issue/(\d+)-[a-z0-9][a-z0-9-]*$")


class ParseError(ValueError):
    pass


def compute_claim_id(issue, executor, base_sha, timestamp_utc):
    """sha256 UTF-8 de 'N|executor exato|sha lowercase|timestamp UTC em segundos', 12 primeiros hex."""
    payload = "%d|%s|%s|%s" % (int(issue), executor, base_sha.lower(), timestamp_utc)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _ignorable(ch):
    cp = ord(ch)
    return unicodedata.category(ch) in ("Cc", "Cf") or 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF \
        or cp in (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0)


def identity_key(text):
    """Forma canônica de identidade DECLARADA (mesma regra de harness.schemas.validate): NFKC, espaços
    colapsados, ignoráveis removidos, casefold. Chave vazia equivale a identidade ausente."""
    words = ("".join(ch for ch in w if not _ignorable(ch)) for w in unicodedata.normalize("NFKC", text or "").split())
    return unicodedata.normalize("NFKC", " ".join(w for w in words if w).casefold())


@dataclass(frozen=True)
class Claim:
    comment_id: int
    author: str
    created_at: object
    edited: bool
    generation: str  # "v1" | "legacy-keyed" | "legacy-prose"
    issue: Optional[int]
    coordinator: Optional[str]
    executor: Optional[str]
    timestamp_utc: Optional[str]
    base_sha: Optional[str]
    branch: Optional[str]
    paths: Tuple[str, ...]
    lease_until: object
    claim_id: str
    renews: Optional[str]
    expected_head_sha: Optional[str]


@dataclass(frozen=True)
class Handoff:
    comment_id: int
    author: str
    edited: bool
    issue: int
    claim_id: str
    status: str
    head_sha: str
    pr: Optional[int]
    risk: str
    follow_up: str
    evidence: str
    raw_body: str
    created_at: object = None


@dataclass(frozen=True)
class ReviewEvidence:
    comment_id: int
    author: str
    edited: bool
    issue: int
    pr: Optional[int]
    verdict: str
    head_sha: str
    reviewer: str
    created_at: object = None


def _first_line(body):
    for line in (body or "").replace("\r\n", "\n").split("\n"):
        if line.strip():
            return line.strip()
    return ""


def classify(body):
    """Retorna 'claim' | 'handoff' | 'review' | None. Só a primeira linha conta (P5)."""
    first = _first_line(body)
    if re.match(r"^CLAIM(?:$|[\s:])", first):
        return "claim"
    if first == "HANDOFF":
        return "handoff"
    if first == "REVIEW":
        return "review"
    return None


def _keyed(body):
    """Campos 'chave: valor' logo após a primeira linha, até linha em branco. Duplicidade é erro."""
    lines = body.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    i += 1
    out, started = {}, False
    for line in lines[i:]:
        if not line.strip():
            if started:
                break
            continue
        m = _KEYLINE.match(line.strip())
        if not m:
            if started:
                break
            return None
        started = True
        key, value = m.group(1), m.group(2).strip()
        if key in out:
            raise ParseError("campo duplicado: %s" % key)
        out[key] = value
    return out if started else None


def _issue_num(text, label="issue"):
    m = re.match(r"^#?(\d+)$", (text or "").strip())
    if not m:
        raise ParseError("%s inválida: %r" % (label, text))
    return int(m.group(1))


def _need(fields, names):
    missing = [n for n in names if not fields.get(n)]
    if missing:
        raise ParseError("campos ausentes: " + ", ".join(missing))


def _ts(text, label):
    try:
        return parse_utc(text)
    except TimeError as exc:
        raise ParseError("%s: %s" % (label, exc))


def _paths(text):
    items = tuple(p.strip().strip("`") for p in (text or "").split(",") if p.strip())
    if not items:
        raise ParseError("paths vazio")
    return items


def parse_claim(comment, endpoint_issue):
    """Devolve Claim ou levanta ParseError (o chamador trata como UNPARSEABLE: nunca ignora)."""
    body = comment.body.replace("\r\n", "\n")
    created = _ts(comment.created_at, "created_at")
    edited = comment.updated_at != comment.created_at
    fields = _keyed(body)
    common = dict(comment_id=comment.id, author=comment.user, created_at=created, edited=edited)
    if fields is not None and "claim_id" in fields:
        _need(fields, ("issue", "coordinator", "executor", "timestamp_utc", "base_sha", "branch", "paths",
                       "lease_until", "claim_id"))
        schema = fields.get("schema", FORMAT_VERSION)
        if schema != FORMAT_VERSION:
            raise ParseError("schema não suportado: %s" % schema)
        issue = _issue_num(fields["issue"])
        if issue != endpoint_issue:
            raise ParseError("issue do campo (%d) diverge do endpoint (%d)" % (issue, endpoint_issue))
        if not SHA40.match(fields["base_sha"]):
            raise ParseError("base_sha deve ter 40 hex minúsculos")
        ehs = fields.get("expected_head_sha")
        if ehs and not SHA40.match(ehs):
            raise ParseError("expected_head_sha inválido")
        bm = _BRANCH.match(fields["branch"])
        if not bm or int(bm.group(1)) != issue:
            raise ParseError("branch deve ser issue/%d-<slug>" % issue)
        ts = _ts(fields["timestamp_utc"], "timestamp_utc")
        if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", fields["timestamp_utc"]):
            raise ParseError("timestamp_utc deve estar em segundos, sufixo Z")
        lease = _ts(fields["lease_until"], "lease_until")
        if lease <= ts:
            raise ParseError("lease_until não é posterior a timestamp_utc")
        if not CLAIM_ID.match(fields["claim_id"]) or fields["claim_id"].startswith("legacy:"):
            raise ParseError("claim_id inválido")
        expected = compute_claim_id(issue, fields["executor"], fields["base_sha"], fields["timestamp_utc"])
        if fields["claim_id"] != expected:
            raise ParseError("claim_id não confere com o payload canônico")
        renews = fields.get("renews") or None
        if renews and not re.match(r"^(?:[0-9a-f]{12}|legacy:\d+|\d+)$", renews):
            raise ParseError("renews inválido")
        if renews and re.match(r"^\d+$", renews):
            renews = "legacy:" + renews
        return Claim(generation="v1", issue=issue, coordinator=fields["coordinator"], executor=fields["executor"],
                     timestamp_utc=fields["timestamp_utc"], base_sha=fields["base_sha"], branch=fields["branch"],
                     paths=_paths(fields["paths"]), lease_until=lease, claim_id=fields["claim_id"],
                     renews=renews, expected_head_sha=ehs, **common)
    if fields is not None and any(k in fields for k in ("schema", "renews", "expected_head_sha")):
        raise ParseError("CLAIM estruturado incompleto: claim_id ausente")
    lid = "legacy:%d" % comment.id
    if fields is not None:  # geração 1: campos nomeados sem claim_id
        issue = endpoint_issue
        if fields.get("issue"):
            issue = _issue_num(fields["issue"])
            if issue != endpoint_issue:
                raise ParseError("issue do campo (%d) diverge do endpoint (%d)" % (issue, endpoint_issue))
        _need(fields, ("lease_until",))
        lease = _ts(fields["lease_until"], "lease_until")
        return Claim(generation="legacy-keyed", issue=issue, coordinator=fields.get("coordinator"),
                     executor=fields.get("executor"), timestamp_utc=fields.get("timestamp_utc"),
                     base_sha=fields.get("base_sha"), branch=fields.get("branch"),
                     paths=tuple(p.strip() for p in fields.get("paths", "").split(",") if p.strip()),
                     lease_until=lease, claim_id=lid, renews=None, expected_head_sha=None, **common)
    # geração 2: prosa em linha única
    leases = set()
    for m in re.finditer(r"lease[_ ]until[:=]?\s*(%s)" % _ISO, body, re.I):
        leases.add(("abs", m.group(1)))
    for m in re.finditer(r"(?<![\w_])lease\s+(\d+)h\b", body, re.I):
        leases.add(("rel", m.group(1)))
    if not leases:
        raise ParseError("lease não reconhecido")
    if len(leases) > 1:
        raise ParseError("mais de um lease distinto no mesmo CLAIM")
    kind, val = next(iter(leases))
    if kind == "abs":
        lease = _ts(val, "lease")
    else:
        if len(val) > 4:
            raise ParseError("lease relativo fora de faixa")
        try:
            lease = add_hours(created, int(val))
        except OverflowError:
            raise ParseError("lease relativo fora de faixa")
    heads = set(re.findall(r"\bhead\s+([0-9a-f]{40})\b", body))
    bases = set(re.findall(r"\bbase\s+([0-9a-f]{40})\b", body, re.I))
    return Claim(generation="legacy-prose", issue=endpoint_issue, coordinator=None, executor=None,
                 timestamp_utc=None, base_sha=(next(iter(bases)).lower() if len(bases) == 1 else None),
                 branch=None, paths=(), lease_until=lease, claim_id=lid, renews=None,
                 expected_head_sha=(next(iter(heads)) if len(heads) == 1 else None), **common)


def _pr_field(text):
    t = (text or "").strip().lower()
    if t in ("null", "none", "nenhum", "-", ""):
        return None
    m = re.match(r"^#?(\d+)$", t)
    if not m:
        raise ParseError("pr inválido: %r" % text)
    return int(m.group(1))


def parse_handoff(comment, endpoint_issue):
    fields = _keyed(comment.body)
    if fields is None:
        raise ParseError("HANDOFF sem campos")
    _need(fields, ("issue", "claim_id", "status", "head_sha", "risk", "follow_up", "evidence"))
    if "pr" not in fields:
        raise ParseError("campo pr ausente (use null explícito)")
    issue = _issue_num(fields["issue"])
    if issue != endpoint_issue:
        raise ParseError("issue do HANDOFF diverge do endpoint")
    if fields["status"] not in VERDICTS:
        raise ParseError("status fora de review_verdict: %r" % fields["status"])
    if not SHA40.match(fields["head_sha"]):
        raise ParseError("head_sha inválido")
    if not CLAIM_ID.match(fields["claim_id"]):
        raise ParseError("claim_id inválido")
    return Handoff(comment_id=comment.id, author=comment.user, edited=comment.updated_at != comment.created_at,
                   issue=issue, claim_id=fields["claim_id"], status=fields["status"], head_sha=fields["head_sha"],
                   pr=_pr_field(fields["pr"]), risk=fields["risk"], follow_up=fields["follow_up"],
                   evidence=fields["evidence"], raw_body=comment.body.replace("\r\n", "\n").strip(),
                   created_at=_ts(comment.created_at, "created_at"))


def parse_review(comment, endpoint_issue):
    fields = _keyed(comment.body)
    if fields is None:
        raise ParseError("REVIEW sem campos")
    _need(fields, ("issue", "verdict", "head_sha", "reviewer"))
    issue = _issue_num(fields["issue"])
    if issue != endpoint_issue:
        raise ParseError("issue do REVIEW diverge do endpoint")
    if fields["verdict"] not in VERDICTS:
        raise ParseError("verdict inválido")
    if not SHA40.match(fields["head_sha"]):
        raise ParseError("head_sha inválido")
    return ReviewEvidence(comment_id=comment.id, author=comment.user,
                          edited=comment.updated_at != comment.created_at, issue=issue,
                          pr=_pr_field(fields.get("pr", "")), verdict=fields["verdict"],
                          head_sha=fields["head_sha"], reviewer=fields["reviewer"],
                          created_at=_ts(comment.created_at, "created_at"))


def _section(body, title_pattern):
    lines = (body or "").replace("\r\n", "\n").split("\n")
    out, inside = [], False
    for line in lines:
        if re.match(r"^##\s+", line):
            if inside:
                break
            inside = bool(re.match(r"^##\s+" + title_pattern, line, re.I))
            continue
        if inside:
            out.append(line)
    return out if inside or out else None


_PLACEHOLDERS = {"n/a", "na", "tbd", "tba", "a definir", "indefinido", "-", "?", "todo"}


def _has_fence(sec):
    return any(re.match(r"^\s*(```|~~~)", ln) for ln in sec)


def parse_dependencies(body):
    """Referências explícitas `#N`; comentário oculto, URL, referência qualificada ou bloco de código não liberam gate."""
    sec = _section(body, r"Depend")
    if sec is None:
        return [], "seção Dependências ausente"
    if _has_fence(sec):
        return [], "bloco de código na seção Dependências: declaração ambígua"
    raw = "\n".join(sec)
    if "<!--" in raw or "-->" in raw:
        return [], "comentário HTML na seção Dependências: declaração oculta/ambígua"
    text = raw
    if re.search(r"https?://github\.com/[^/\s]+/[^/\s]+/issues/\d+\b", text, re.I):
        return [], "referência por URL ambígua: usar #N"
    text = re.sub(r"https?://\S+", " ", text)
    if re.search(r"[\w.\-/]#\d+\b", text) or re.search(r"\bGH-\d+\b", text, re.I):
        return [], "referência qualificada (owner/repo#N, GH-N ou colada a texto): usar #N isolado"
    deps = sorted({int(n) for n in re.findall(r"#(\d+)\b", text)})
    none = any(re.fullmatch(r"(?:nenhuma|none)\.?", ln.strip(), re.I) for ln in text.splitlines())
    if deps and none:
        return [], "declarações de dependência contraditórias"
    if not deps and not none:
        return [], "seção Dependências sem #N e sem declaração explícita de 'Nenhuma'"
    return deps, None


def parse_paths(body):
    sec = _section(body, r"Escopo")
    if sec is None:
        return [], "seção Escopo / paths exclusivos ausente"
    if _has_fence(sec):
        return [], "bloco de código na seção de escopo: declaração ambígua"
    paths, prose = [], False
    for line in sec:
        if not line.strip():
            continue
        line = re.sub(r"^[-*]\s+", "", line.strip())
        items = [p.strip().strip(chr(96)) for p in line.split(",") if p.strip()]
        is_list = bool(items) and all(
            re.fullmatch(r"[A-Za-z0-9_./\\-]+", p) and ("/" in p or "." in p or "\\" in p)
            for p in items
        )
        if is_list and any(p.lower() in _PLACEHOLDERS for p in items):
            return [], "placeholder no escopo (N/A, TBD...): escopo não declarado"
        if is_list:
            if prose:
                return [], "paths após prosa de escopo: declaração ambígua"
            paths.extend(items)
        elif not paths or any("/" in x or "\\" in x for x in items):
            return [], "escopo contém declaração de path ambígua"
        elif len(items) == 1 and re.fullmatch(r"[A-Za-z0-9_.-]+", items[0]):
            return [], "token isolado no escopo (arquivo na raiz sem '/'?): declaração ambígua"
        else:
            prose = True
    return (paths, None) if paths else ([], "seção de escopo vazia")
