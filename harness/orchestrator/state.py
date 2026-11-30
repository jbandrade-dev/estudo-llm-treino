"""Derivação de estado (funções puras sobre dados lidos). Nenhum caminho libera execução por omissão."""

from dataclasses import dataclass, field

from . import dag, parse
from .adapter import AdapterError
from .timeutil import expired

DEFAULT_AUTHORIZED = ("jbandrade-dev",)
HISTORICAL_DONE = frozenset({2})  # H00: exceção documental já aceita (Harness Spec)


@dataclass
class Context:
    adapter: object
    now: object
    authorized: tuple = DEFAULT_AUTHORIZED
    verified_done: frozenset = frozenset()  # evidência explícita do coordenador (ecoada na saída)
    gates_verified: frozenset = frozenset()
    prs: list = field(default_factory=list)
    _cache: dict = field(default_factory=dict)

    def issue(self, n):
        """(Issue|None, erro|None). Erro de leitura nunca vira ausência silenciosa."""
        if n not in self._cache:
            try:
                self._cache[n] = (self.adapter.get_issue(n), None)
            except AdapterError as exc:
                self._cache[n] = (None, str(exc))
        return self._cache[n]


def _scan(issue, ctx):
    """Extrai claims/handoffs/reviews autorizados e problemas. Comentário de terceiro não concede nada."""
    claims, handoffs, reviews, flags, warnings = [], [], [], [], []
    for c in sorted(issue.comments, key=lambda c: (c.created_at, c.id)):
        kind = parse.classify(c.body)
        if kind is None:
            continue
        if c.user not in ctx.authorized:
            warnings.append("unauthorized_%s:%d" % (kind, c.id))
            continue
        try:
            if kind == "claim":
                claims.append(parse.parse_claim(c, issue.number))
            elif kind == "handoff":
                handoffs.append(parse.parse_handoff(c, issue.number))
            else:
                reviews.append(parse.parse_review(c, issue.number))
        except parse.ParseError as exc:
            flags.append("unparseable_%s:%d" % (kind, c.id))
            warnings.append("unparseable_%s:%d: %s" % (kind, c.id, exc))
    for item in claims + handoffs + reviews:
        if item.edited:
            flags.append("edited:%d" % item.comment_id)
    return claims, handoffs, reviews, flags, warnings


def _chain(claims, flags):
    """Cadeia de renovação. Devolve (terminais, superseded)."""
    by_id, superseded = {}, set()
    for cl in claims:
        if cl.claim_id in by_id:
            flags.append("duplicate_claim_id:%s" % cl.claim_id)
        by_id[cl.claim_id] = cl
    for cl in claims:
        if not cl.renews:
            continue
        tgt = by_id.get(cl.renews)
        ok = tgt is not None and tgt.claim_id != cl.claim_id and (tgt.created_at, tgt.comment_id) < (cl.created_at, cl.comment_id)
        if ok and tgt.executor and cl.executor and tgt.executor != cl.executor:
            flags.append("renewal_executor_change:%s" % cl.claim_id)  # troca exige transferência explícita
            ok = False
        if ok and tgt.generation == "v1" and (tgt.base_sha != cl.base_sha or tgt.branch != cl.branch):
            ok = False
        if ok and tgt.claim_id in superseded:
            ok = False  # dois renewals do mesmo claim: ramificação ambígua
        if not ok:
            flags.append("renewal_invalid:%s" % cl.claim_id)
        else:
            superseded.add(tgt.claim_id)
    legacy = sorted((c for c in claims if c.generation != "v1" and c.claim_id not in superseded),
                    key=lambda c: (c.created_at, c.comment_id))
    for old in legacy[:-1]:
        superseded.add(old.claim_id)  # entre legados, o mais recente é o vigente (assumido, avisado)
    terminals = [c for c in claims if c.claim_id not in superseded]
    return terminals, superseded, len(legacy) > 1


def closed_status(n, ctx):
    """Classifica uma dependência: ('done'|'done_unverified'|'open'|'not_planned'|'missing'|'unavailable', detalhe)."""
    issue, err = ctx.issue(n)
    if err:
        return "unavailable", err
    if issue is None:
        return "missing", ""
    if issue.state == "open":
        return "open", ""
    if issue.state_reason == "not_planned":
        return "not_planned", ""
    if issue.state != "closed" or issue.state_reason != "completed":
        return "done_unverified", "issue não encerrada como completed"
    claims, handoffs, reviews, flags, _w = _scan(issue, ctx)
    terminals, superseded, _legacy = _chain(claims, flags)
    if flags or len(terminals) > 1:
        return "done_unverified", "evidência inválida ou conflitante"
    latest = reviews[-1] if reviews else None
    if latest is not None and latest.verdict != "PASS":
        return "done_unverified", "REVIEW %s #%d" % (latest.verdict, latest.comment_id)
    if n in HISTORICAL_DONE or n in ctx.verified_done:
        return "done", "evidência explícita do coordenador/histórica"
    if not latest or len(terminals) != 1:
        return "done_unverified", "review/claim: MISSING"
    terminal = terminals[0]
    hs = [h for h in handoffs if h.claim_id == terminal.claim_id]
    if not hs or len({h.raw_body for h in hs}) != 1:
        return "done_unverified", "handoff ausente ou conflitante"
    h = hs[-1]
    order = {c.id: (c.created_at, c.id) for c in issue.comments}
    executors = {c.executor for c in claims if c.executor}
    if (h.status != "PASS" or h.pr is None or not terminal.executor
            or not latest.reviewer or latest.reviewer in executors
            or latest.pr != h.pr or latest.head_sha != h.head_sha
            or order[terminal.comment_id] >= order[h.comment_id]
            or order[h.comment_id] >= order[latest.comment_id]):
        return "done_unverified", "review não vinculada ao handoff final"
    matches = [p for p in ctx.prs if p.number == h.pr and n in p.linked_issues
               and p.state == "closed" and p.merged and p.head_sha == h.head_sha
               and p.merge_commit_sha and parse.SHA40.fullmatch(p.merge_commit_sha)]
    if len(matches) != 1:
        return "done_unverified", "merge do head revisado não comprovado"
    return "done", "REVIEW PASS #%d e PR #%d" % (latest.comment_id, h.pr)


def resolve_dependencies(n, deps, ctx):
    """Dependências transitivas (inclusive fechadas). Devolve (blocked_by[], problems[])."""
    graph, blocked, problems, seen = {n: list(deps)}, [], [], set()
    queue = list(deps)
    while queue:
        d = queue.pop(0)
        if d in seen:
            continue
        seen.add(d)
        status, detail = closed_status(d, ctx)
        if status != "done":
            blocked.append("%d:%s" % (d, status))
        issue, _ = ctx.issue(d)
        if issue is not None:
            sub, prob = parse.parse_dependencies(issue.body)
            if prob and d not in HISTORICAL_DONE:
                problems.append("deps_unclear:%d" % d)
            graph[d] = sub
            queue.extend(sub)
    cycle = dag.find_cycle(graph)
    if cycle:
        problems.append("cycle:" + "->".join(str(x) for x in cycle))
    return sorted(set(blocked)), problems


def analyze(issue, ctx):
    """Visão determinística de uma issue aberta. `ready` só é True com tudo comprovado (ver `plan.finalize`)."""
    claims, handoffs, reviews, flags, warnings = _scan(issue, ctx)
    terminals, superseded, legacy_assumed = _chain(claims, flags)
    if legacy_assumed:
        warnings.append("legacy_chain_assumed")
    paths, ppro = parse.parse_paths(issue.body)
    norm_paths = []
    try:
        norm_paths = dag.normalize_all(paths)
    except dag.PathInvalid as exc:
        flags.append("path_invalid")
        warnings.append("path_invalid: %s" % exc)
    if ppro:
        flags.append("paths_unknown")
        warnings.append(ppro)
    view = {
        "number": issue.number, "title": issue.title, "raw_state": "open",
        "state": "BACKLOG", "ready": False, "structural_candidate": False,
        "gates": "VERIFIED_BY_COORDINATOR" if issue.number in ctx.gates_verified else "UNVERIFIED",
        "review": "MISSING", "flags": [], "warnings": warnings, "blocked_by": [], "path_conflict": [],
        "claim": None, "lease_until": None, "lease_expired": False, "handoff": None,
        "paths": paths, "_norm_paths": norm_paths, "_claim_paths": [],
    }
    blocking = [f for f in flags if f.split(":")[0] in (
        "unparseable_claim", "unparseable_handoff", "unparseable_review", "edited", "renewal_invalid",
        "renewal_executor_change", "duplicate_claim_id")]
    if len(terminals) > 1:
        blocking.append("claim_conflict:" + ",".join(c.claim_id for c in terminals))
    # handoffs: só vale se autorizado, ligado a claim terminal; repetição byte-equivalente é idempotente
    live_handoffs = {}
    for h in handoffs:
        cl = next((c for c in claims if c.claim_id == h.claim_id), None)
        if cl is None:
            warnings.append("handoff_unknown_claim:%d" % h.comment_id)
        elif cl.claim_id in superseded:
            warnings.append("stale_handoff:%d" % h.comment_id)
        else:
            live_handoffs.setdefault(h.claim_id, []).append(h)
    for cid, hs in live_handoffs.items():
        if len({h.raw_body for h in hs}) > 1:
            blocking.append("handoff_conflict:%s" % cid)
    if len(terminals) == 1:
        t = terminals[0]
        view["claim"] = t.claim_id
        view["lease_until"] = t.lease_until.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        view["_claim_paths"] = []
        try:
            view["_claim_paths"] = dag.normalize_all(t.paths)
        except dag.PathInvalid:
            blocking.append("path_invalid")
        view["_terminal"] = t
        hs = live_handoffs.get(t.claim_id)
        if hs and "handoff_conflict:%s" % t.claim_id not in blocking:
            h = hs[0]
            view["handoff"] = {"status": h.status, "head_sha": h.head_sha, "pr": h.pr,
                               "executor_delivery": h.status, "independent_review": "MISSING"}
            view["state"] = "BLOCKED" if h.status == "BLOCKED" else "REVIEW"
        else:
            exp = expired(ctx.now, t.lease_until)
            view["lease_expired"] = exp
            if exp:
                view["state"] = "CLAIMED"
                blocking.append("lease_expired")
            else:
                linked = [p for p in ctx.prs if issue.number in p.linked_issues and p.state == "open"]
                view["state"] = "RUNNING" if linked else "CLAIMED"
    view["flags"] = sorted(set(blocking) | {f for f in flags if f in ("path_invalid", "paths_unknown")})
    view["_has_claim"] = bool(claims) or any(f.startswith("unparseable_claim") for f in flags)
    if [b for b in blocking if b != "lease_expired"]:
        view["state"] = "BLOCKED"
    if view["state"] == "BACKLOG" and not terminals and not blocking:
        deps, dprob = parse.parse_dependencies(issue.body)
        view["dependencies"] = deps
        if dprob:
            view["flags"] = sorted(set(view["flags"] + ["deps_unclear"]))
            view["warnings"].append(dprob)
        else:
            blocked, problems = resolve_dependencies(issue.number, deps, ctx)
            view["blocked_by"] = blocked
            view["flags"] = sorted(set(view["flags"] + problems))
            if not blocked and not problems and "paths_unknown" not in view["flags"] and "path_invalid" not in view["flags"]:
                view["state"] = "READY"
                view["structural_candidate"] = True
    return view
