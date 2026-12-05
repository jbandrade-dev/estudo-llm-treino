"""Planos (list-ready, status, claim, resume, handoff). Só leitura: textos de comentário são gerados, nunca postados."""

import json
import re
from datetime import timedelta

from . import FORMAT_VERSION, dag, parse
from .adapter import AdapterError
from .model import Comment
from .safety import UnsafeText, check_public_text, scrub
from .state import analyze, closed_status
from .timeutil import TimeError, fmt_seconds, parse_utc

EXIT_OK, EXIT_USAGE, EXIT_BLOCKED, EXIT_CONFLICT, EXIT_UNPARSEABLE, EXIT_ADAPTER = 0, 2, 3, 4, 5, 7


class Refused(Exception):
    def __init__(self, code, reasons):
        super().__init__("; ".join(reasons))
        self.code, self.reasons = code, reasons


def _public(view):
    return {k: v for k, v in view.items() if not k.startswith("_")}


def build_views(ctx):
    """Devolve (views por número, problemas de leitura, completo). Listagem incompleta nunca libera nada."""
    lst = ctx.adapter.list_open_issues()
    prs = ctx.adapter.list_prs()
    ctx.prs = list(prs.issues)
    ctx.listing = (lst, prs)
    problems = list(lst.problems) + list(prs.problems)
    complete = lst.complete and prs.complete
    views = {i.number: analyze(i, ctx) for i in sorted(lst.issues, key=lambda i: i.number)}
    # escopo ocupado por claims: união dos paths do corpo e de todos os claims (nunca `or`)
    active, unknown = {}, []
    for n, v in views.items():
        if v["_has_claim"]:
            active[n] = list(v["_claim_paths_all"]) + list(v["_norm_paths"])
            if v["_scope_unknown"]:
                unknown.append(n)
    for n, v in views.items():
        for u in unknown:
            if u != n:
                v["flags"] = sorted(set(v["flags"] + ["active_claim_scope_unknown:#%d" % u]))
    for n, v in views.items():
        if not (v["structural_candidate"] or n in active):
            continue
        mine = active.get(n) if n in active else v["_norm_paths"]
        for a, apaths in sorted(active.items()):
            if a != n and any(dag.overlaps(x, y) for x in mine for y in apaths):
                v["path_conflict"].append(a)
                if n in active:
                    views[a]["path_conflict"].append(n)
    cands = [n for n, v in sorted(views.items()) if v["structural_candidate"]]
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if any(dag.overlaps(x, y) for x in views[a]["_norm_paths"] for y in views[b]["_norm_paths"]):
                views[a]["path_conflict"].append(b)
                views[b]["path_conflict"].append(a)
    for n, v in views.items():
        v["path_conflict"] = sorted(set(v["path_conflict"]))
        if v["path_conflict"]:
            v["flags"] = sorted(set(v["flags"] + ["path_conflict"]))
        if not complete:
            v["flags"] = sorted(set(v["flags"] + ["listing_incomplete"]))
        v["ready"] = bool(v["structural_candidate"] and not v["path_conflict"] and complete
                          and v["gates"] == "VERIFIED_BY_COORDINATOR"
                          and not any(f.startswith("active_claim_scope_unknown") for f in v["flags"]))
    return views, problems, complete


def list_ready(ctx):
    views, problems, complete = build_views(ctx)
    rows = [_public(v) for _, v in sorted(views.items())]
    return {"now": fmt_seconds(ctx.now), "complete": complete, "problems": problems,
            "verified_done_by_coordinator": sorted(ctx.verified_done), "issues": rows,
            "ready": [r["number"] for r in rows if r["ready"]]}


def status(ctx, n):
    views, problems, complete = build_views(ctx)
    if n in views:
        return {"complete": complete, "problems": problems, "issue": _public(views[n])}
    st, detail = closed_status(n, ctx)
    return {"complete": complete, "problems": problems,
            "issue": {"number": n, "dependency_status": st, "detail": detail}}


def _snapshot_t1(ctx):
    """Instantâneo do que a decisão leu: issues abertas, PRs e dependências consultadas."""
    lst, prs = ctx.listing
    return (lst.complete, tuple(lst.issues), prs.complete, tuple(prs.issues),
            tuple((n, ctx._cache[n]) for n in sorted(ctx._cache)))


def _snapshot_t2(ctx):
    """Releitura independente (T2) do mesmo conjunto; erro de leitura vira recusa, nunca igualdade."""
    lst = ctx.adapter.list_open_issues()
    prs = ctx.adapter.list_prs()
    deps = []
    for n in sorted(ctx._cache):
        try:
            deps.append((n, (ctx.adapter.get_issue(n), None)))
        except AdapterError as exc:
            deps.append((n, (None, str(exc))))
    return (lst.complete, tuple(lst.issues), prs.complete, tuple(prs.issues), tuple(deps))


def _verify_unchanged(ctx, snap1):
    if _snapshot_t2(ctx) != snap1:
        raise Refused(EXIT_CONFLICT, ["estado do GitHub mudou entre a leitura e a verificação (T1/T2); nada gerado"])


def _render(first, fields, footer):
    for k, v in fields:
        check_public_text(k, str(v))
    check_public_text("rodapé", footer)
    return first + "\n" + "\n".join("%s: %s" % (k, v) for k, v in fields) + "\n\n" + footer + "\n"


def _claim_text(issue, coordinator, executor, ts, base_sha, branch, paths, lease_until, renews, expected_head):
    cid = parse.compute_claim_id(issue, executor, base_sha, ts)
    fields = [("schema", FORMAT_VERSION), ("issue", "#%d" % issue), ("coordinator", coordinator),
              ("executor", executor), ("timestamp_utc", ts), ("base_sha", base_sha), ("branch", branch),
              ("paths", ", ".join(paths)), ("lease_until", lease_until), ("claim_id", cid)]
    if renews:
        fields.append(("renews", renews))
    if expected_head:
        fields.append(("expected_head_sha", expected_head))
    footer = "Texto gerado em dry-run; a postagem é do coordenador autorizado. CPU only, sem dispatch."
    return cid, _render("CLAIM", fields, footer)


def _sha(value, label):
    if not isinstance(value, str) or not parse.SHA40.match(value):
        raise Refused(EXIT_USAGE, ["%s deve ter 40 hex minúsculos" % label])


_TS_CANON = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _line(value, label, limit=300):
    """Campo de linha única: sem quebra, sem controle, sem espaço nas bordas, não vazio."""
    if (not isinstance(value, str) or not value or value != value.strip() or len(value) > limit
            or any(ord(ch) < 32 or ord(ch) == 127 or ch in "\u2028\u2029\x85" for ch in value)):
        raise Refused(EXIT_USAGE, ["%s deve ser texto de linha única, não vazio, sem espaços nas bordas "
                                   "nem caracteres de controle" % label])
    return value


def _int_arg(value, label, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (maximum and value > maximum):
        raise Refused(EXIT_USAGE, ["%s inválido (inteiro >= %d)" % (label, minimum)])
    return value


def _timestamp(ts, ctx):
    if ts is None:
        return fmt_seconds(ctx.now)
    if not isinstance(ts, str) or not _TS_CANON.match(ts):
        raise Refused(EXIT_USAGE, ["timestamp deve ser UTC em segundos, formato YYYY-MM-DDTHH:MM:SSZ"])
    try:
        when = parse_utc(ts)
    except TimeError as exc:
        raise Refused(EXIT_USAGE, [scrub(exc)])
    if when > ctx.now:
        raise Refused(EXIT_USAGE, ["timestamp da intenção está no futuro em relação a --now"])
    return ts


def _lease(ts, hours, now):
    _int_arg(hours, "lease_hours", 1, 168)
    try:
        lease = parse_utc(ts) + timedelta(hours=hours)
    except TimeError as exc:
        raise Refused(EXIT_USAGE, [scrub(exc)])
    if lease <= now:
        raise Refused(EXIT_USAGE, ["lease_until (%s) não é posterior a --now: lease já nasceria vencido" % fmt_seconds(lease)])
    return fmt_seconds(lease)


def _load(ctx, n):
    views, problems, complete = build_views(ctx)
    if not complete:
        raise Refused(EXIT_ADAPTER, ["leitura incompleta: " + "; ".join(problems)])
    return views.get(n)


def _roundtrip_claim(text, n, ts):
    try:
        parse.parse_claim(Comment(0, "roundtrip", ts, ts, text), n)
    except parse.ParseError as exc:
        raise Refused(EXIT_USAGE, ["texto gerado não passaria no parser de CLAIM: %s" % scrub(exc)])


def _conflicting(flags):
    return any(f.startswith(("claim_conflict", "path_conflict", "active_claim_scope_unknown", "handoff_conflict",
                             "renewal", "duplicate", "edited")) for f in flags)


def plan_claim(ctx, n, executor, coordinator, base_sha, branch, timestamp=None, lease_hours=3):
    _sha(base_sha, "base_sha")
    _line(executor, "executor")
    _line(coordinator, "coordinator")
    _line(branch, "branch")
    bm = parse._BRANCH.match(branch)
    if not bm or int(bm.group(1)) != n:
        raise Refused(EXIT_USAGE, ["branch deve ser issue/%d-<slug> (minúsculas, dígitos e hífens)" % n])
    ts = _timestamp(timestamp, ctx)
    v = _load(ctx, n)
    snap1 = _snapshot_t1(ctx)
    if v is None:
        raise Refused(EXIT_BLOCKED, ["issue #%d não está aberta" % n])
    cid = parse.compute_claim_id(n, executor, base_sha, ts)
    t = v.get("_terminal")
    if t is not None and t.claim_id == cid:
        if (t.executor, t.base_sha, t.timestamp_utc, t.branch) != (executor, base_sha, ts, branch):
            raise Refused(EXIT_CONFLICT, ["colisão de claim_id com payload diferente"])
        if v["state"] in ("CLAIMED", "RUNNING") and not v["flags"]:
            _verify_unchanged(ctx, snap1)
            return {"status": "already_claimed", "claim_id": cid, "text": None}
        raise Refused(EXIT_CONFLICT if _conflicting(v["flags"]) else EXIT_BLOCKED,
                      ["claim já existe mas não está ativo: state=%s flags=%s (lease vencido, editado ou bloqueado)"
                       % (v["state"], v["flags"])])
    if not v["ready"]:
        raise Refused(EXIT_CONFLICT if _conflicting(v["flags"]) else EXIT_BLOCKED,
                      ["issue não está ready: state=%s flags=%s blocked_by=%s gates=%s" % (
                          v["state"], v["flags"], v["blocked_by"], v["gates"])])
    lease = _lease(ts, lease_hours, ctx.now)
    try:
        _cid, text = _claim_text(n, coordinator, executor, ts, base_sha, branch, v["paths"], lease, None, None)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [scrub(exc)])
    _roundtrip_claim(text, n, ts)
    _verify_unchanged(ctx, snap1)
    return {"status": "dry_run", "claim_id": cid, "text": text}


def plan_resume(ctx, n, expected_head, executor=None, coordinator="coordenador", timestamp=None, lease_hours=3,
                base_sha=None, branch=None):
    _sha(expected_head, "expected_head_sha")
    _line(coordinator, "coordinator")
    if executor is not None:
        _line(executor, "executor")
    ts = _timestamp(timestamp, ctx)
    v = _load(ctx, n)
    snap1 = _snapshot_t1(ctx)
    t = v.get("_terminal") if v else None
    if v is not None and any(f.startswith("claim_conflict") for f in v["flags"]):
        raise Refused(EXIT_CONFLICT, ["claims conflitantes: nenhuma retomada automática"])
    if v is None or t is None:
        raise Refused(EXIT_BLOCKED, ["issue sem claim terminal inequívoco para retomar"])
    hard = [f for f in v["flags"] if f != "lease_expired"]
    if hard:
        raise Refused(EXIT_CONFLICT, ["pendências bloqueiam a retomada: %s" % hard])
    ok_state = v["state"] in ("CLAIMED", "RUNNING") or (
        v["state"] == "REVIEW" and "NEEDS_CHANGES" in ((v["handoff"] or {}).get("status"), v["review"]))
    if not ok_state:
        raise Refused(EXIT_BLOCKED, ["estado %s não admite retomada" % v["state"]])
    exe = executor or t.executor
    if not exe:
        raise Refused(EXIT_USAGE, ["claim legado sem executor: informe o executor"])
    if t.executor and exe != t.executor:
        raise Refused(EXIT_BLOCKED, ["troca de executor exige transferência explícita pelo coordenador "
                                     "e verificação de parada"])
    if t.generation == "v1" and ((base_sha and base_sha != t.base_sha) or (branch and branch != t.branch)):
        raise Refused(EXIT_BLOCKED, ["renewal não pode alterar base ou branch do CLAIM v1"])
    base = base_sha or t.base_sha
    if not base:
        raise Refused(EXIT_USAGE, ["claim legado sem base_sha: informe a base original"])
    _sha(base, "base_sha")
    br = branch or t.branch
    if not br:
        raise Refused(EXIT_USAGE, ["claim legado sem branch: informe o branch"])
    _line(br, "branch")
    bm = parse._BRANCH.match(br)
    if not bm or int(bm.group(1)) != n:
        raise Refused(EXIT_USAGE, ["branch deve ser issue/%d-<slug>" % n])
    cid = parse.compute_claim_id(n, exe, base, ts)
    if t.claim_id == cid:
        # só é idempotente se o claim vigente JÁ é esta renovação, ativa e sem pendências
        same = (t.renews is not None and t.expected_head_sha == expected_head
                and v["state"] in ("CLAIMED", "RUNNING") and not v["flags"] and (t.executor, t.base_sha) == (exe, base))
        if not same:
            raise Refused(EXIT_BLOCKED, ["claim_id coincide com o claim vigente, que não é uma renovação ativa "
                                         "com este expected_head: use --timestamp novo e posterior"])
        _verify_unchanged(ctx, snap1)
        return {"status": "already_claimed", "claim_id": cid, "text": None}
    if parse_utc(ts) <= t.created_at:
        raise Refused(EXIT_USAGE, ["timestamp da renovação deve ser posterior ao claim vigente"])
    lease = _lease(ts, lease_hours, ctx.now)
    try:
        _cid, text = _claim_text(n, coordinator, exe, ts, base, br, t.paths or v["paths"], lease, t.claim_id,
                                 expected_head)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [scrub(exc)])
    _roundtrip_claim(text, n, ts)
    _verify_unchanged(ctx, snap1)
    return {"status": "dry_run", "claim_id": cid, "renews": t.claim_id, "text": text,
            "warnings": [] if t.executor else ["executor_nao_verificavel_em_claim_legado"]}


def plan_handoff(ctx, n, claim_id, status_value, head_sha, pr, risk, follow_up, evidence):
    _sha(head_sha, "head_sha")
    if status_value not in parse.VERDICTS:
        raise Refused(EXIT_USAGE, ["status deve ser um de %s" % (parse.VERDICTS,)])
    if not isinstance(claim_id, str) or not parse.CLAIM_ID.match(claim_id):
        raise Refused(EXIT_USAGE, ["claim_id inválido"])
    if pr is not None:
        _int_arg(pr, "pr", 1)
    for label, value in (("risk", risk), ("follow_up", follow_up), ("evidence", evidence)):
        _line(value, label, 1000)
    v = _load(ctx, n)
    snap1 = _snapshot_t1(ctx)
    t = v.get("_terminal") if v else None
    if t is None or t.claim_id != claim_id:
        raise Refused(EXIT_BLOCKED, ["claim_id não é o claim terminal desta issue (stale ou desconhecido)"])
    hard = [f for f in v["flags"] if f != "lease_expired" and not f.startswith(("path_conflict",
                                                                               "active_claim_scope_unknown"))]
    if hard:
        raise Refused(EXIT_CONFLICT, ["pendências bloqueiam o handoff: %s" % hard])
    fields = [("issue", "#%d" % n), ("claim_id", claim_id), ("status", status_value), ("head_sha", head_sha),
              ("pr", "#%d" % pr if pr is not None else "null"), ("risk", risk), ("follow_up", follow_up),
              ("evidence", evidence)]
    footer = ("Entrega do executor; não é veredito de revisão independente e não encerra a issue. "
              "Texto gerado em dry-run.")
    try:
        text = _render("HANDOFF", fields, footer)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [scrub(exc)])
    ts = fmt_seconds(ctx.now)
    try:
        new = parse.parse_handoff(Comment(0, "roundtrip", ts, ts, text), n)
    except parse.ParseError as exc:
        raise Refused(EXIT_USAGE, ["texto gerado não passaria no parser de HANDOFF: %s" % scrub(exc)])
    old = v.get("_handoff")
    if old is not None:
        same = (old.status, old.head_sha, old.pr, old.risk, old.follow_up, old.evidence) == (
            new.status, new.head_sha, new.pr, new.risk, new.follow_up, new.evidence)
        if not same:
            raise Refused(EXIT_CONFLICT, ["já existe HANDOFF diferente para este claim; alteração exige evento explícito"])
        _verify_unchanged(ctx, snap1)
        return {"status": "already_handed_off", "text": None}
    _verify_unchanged(ctx, snap1)
    return {"status": "dry_run", "text": text}


def render_table(result):
    lines = ["issue  state    ready  gates       flags / blocked_by"]
    for r in result["issues"]:
        extra = ",".join(r["flags"] + ["blocked:" + b for b in r["blocked_by"]]
                         + ["conflict:#%d" % c for c in r["path_conflict"]])
        lines.append("#%-5d %-8s %-6s %-11s %s" % (r["number"], r["state"], "yes" if r["ready"] else "no",
                                                   "ok" if r["gates"].startswith("VERIF") else "UNVERIFIED", extra))
    lines.append("ready: " + (", ".join("#%d" % n for n in result["ready"]) or "(nenhuma)"))
    if not result["complete"]:
        lines.append("LEITURA INCOMPLETA: " + "; ".join(result["problems"]))
    return "\n".join(lines) + "\n"


def to_json(obj):
    return json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
