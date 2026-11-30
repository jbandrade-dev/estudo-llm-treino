"""Planos (list-ready, status, claim, resume, handoff). Só leitura: textos de comentário são gerados, nunca postados."""

import json
from datetime import timedelta

from . import FORMAT_VERSION, dag, parse
from .safety import UnsafeText, check_public_text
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
    problems = list(lst.problems) + list(prs.problems)
    complete = lst.complete and prs.complete
    views = {i.number: analyze(i, ctx) for i in sorted(lst.issues, key=lambda i: i.number)}
    active = {}
    for n, v in views.items():
        if v["_has_claim"]:
            active[n] = v["_claim_paths"] or v["_norm_paths"]
    for n, v in views.items():
        if not v["structural_candidate"]:
            continue
        for a, apaths in sorted(active.items()):
            if a != n and any(dag.overlaps(x, y) for x in v["_norm_paths"] for y in apaths):
                v["path_conflict"].append(a)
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
                          and v["gates"] == "VERIFIED_BY_COORDINATOR")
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


def _fingerprint(adapter):
    lst = adapter.list_open_issues()
    return (lst.complete, tuple((i.number, tuple((c.id, c.updated_at) for c in i.comments)) for i in lst.issues))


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
    if not parse.SHA40.match(value or ""):
        raise Refused(EXIT_USAGE, ["%s deve ter 40 hex minúsculos" % label])


def _lease(ts, hours):
    try:
        return fmt_seconds(parse_utc(ts) + timedelta(hours=hours))
    except TimeError as exc:
        raise Refused(EXIT_USAGE, [str(exc)])


def _load(ctx, n):
    views, problems, complete = build_views(ctx)
    if not complete:
        raise Refused(EXIT_ADAPTER, ["leitura incompleta: " + "; ".join(problems)])
    return views.get(n)


def plan_claim(ctx, n, executor, coordinator, base_sha, branch, timestamp=None, lease_hours=3):
    _sha(base_sha, "base_sha")
    fp1 = _fingerprint(ctx.adapter)
    v = _load(ctx, n)
    if v is None:
        raise Refused(EXIT_BLOCKED, ["issue #%d não está aberta" % n])
    ts = timestamp or fmt_seconds(ctx.now)
    cid = parse.compute_claim_id(n, executor, base_sha, ts)
    t = v.get("_terminal")
    if t is not None and t.claim_id == cid:
        if (t.executor, t.base_sha, t.timestamp_utc) != (executor, base_sha, ts):
            raise Refused(EXIT_CONFLICT, ["colisão de claim_id com payload diferente"])
        return {"status": "already_claimed", "claim_id": cid, "text": None}
    if not v["ready"]:
        conflict = any(f.startswith(("claim_conflict", "path_conflict")) for f in v["flags"])
        raise Refused(EXIT_CONFLICT if conflict else EXIT_BLOCKED,
                      ["issue não está ready: state=%s flags=%s blocked_by=%s gates=%s" % (
                          v["state"], v["flags"], v["blocked_by"], v["gates"])])
    lease = _lease(ts, lease_hours)
    try:
        _cid, text = _claim_text(n, coordinator, executor, ts, base_sha, branch, v["paths"], lease, None, None)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [str(exc)])
    if _fingerprint(ctx.adapter) != fp1:
        raise Refused(EXIT_CONFLICT, ["estado do GitHub mudou entre a leitura e a verificação (T1/T2); nada gerado"])
    return {"status": "dry_run", "claim_id": cid, "text": text}


def plan_resume(ctx, n, expected_head, executor=None, coordinator="coordenador", timestamp=None, lease_hours=3,
                base_sha=None, branch=None):
    _sha(expected_head, "expected_head_sha")
    fp1 = _fingerprint(ctx.adapter)
    v = _load(ctx, n)
    t = v.get("_terminal") if v else None
    if v is not None and any(f.startswith("claim_conflict") for f in v["flags"]):
        raise Refused(EXIT_CONFLICT, ["claims conflitantes: nenhuma retomada automática"])
    if v is None or t is None:
        raise Refused(EXIT_BLOCKED, ["issue sem claim terminal inequívoco para retomar"])
    hard = [f for f in v["flags"] if f != "lease_expired"]
    if hard:
        raise Refused(EXIT_CONFLICT, ["pendências bloqueiam a retomada: %s" % hard])
    ok_state = v["state"] in ("CLAIMED", "RUNNING") or (
        v["state"] == "REVIEW" and (v["handoff"] or {}).get("status") == "NEEDS_CHANGES")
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
    ts = timestamp or fmt_seconds(ctx.now)
    cid = parse.compute_claim_id(n, exe, base, ts)
    if t.claim_id == cid:
        return {"status": "already_claimed", "claim_id": cid, "text": None}
    lease = _lease(ts, lease_hours)
    try:
        _cid, text = _claim_text(n, coordinator, exe, ts, base, br, t.paths or v["paths"], lease, t.claim_id,
                                 expected_head)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [str(exc)])
    if _fingerprint(ctx.adapter) != fp1:
        raise Refused(EXIT_CONFLICT, ["estado do GitHub mudou entre a leitura e a verificação (T1/T2); nada gerado"])
    return {"status": "dry_run", "claim_id": cid, "renews": t.claim_id, "text": text,
            "warnings": [] if t.executor else ["executor_nao_verificavel_em_claim_legado"]}


def plan_handoff(ctx, n, claim_id, status_value, head_sha, pr, risk, follow_up, evidence):
    _sha(head_sha, "head_sha")
    if status_value not in parse.VERDICTS:
        raise Refused(EXIT_USAGE, ["status deve ser um de %s" % (parse.VERDICTS,)])
    v = _load(ctx, n)
    t = v.get("_terminal") if v else None
    if t is None or t.claim_id != claim_id:
        raise Refused(EXIT_BLOCKED, ["claim_id não é o claim terminal desta issue (stale ou desconhecido)"])
    hard = [f for f in v["flags"] if f != "lease_expired"]
    if hard:
        raise Refused(EXIT_CONFLICT, ["pendências bloqueiam o handoff: %s" % hard])
    fields = [("issue", "#%d" % n), ("claim_id", claim_id), ("status", status_value), ("head_sha", head_sha),
              ("pr", "#%d" % pr if pr else "null"), ("risk", risk), ("follow_up", follow_up), ("evidence", evidence)]
    footer = ("Entrega do executor; não é veredito de revisão independente e não encerra a issue. "
              "Texto gerado em dry-run.")
    try:
        text = _render("HANDOFF", fields, footer)
    except UnsafeText as exc:
        raise Refused(EXIT_USAGE, [str(exc)])
    h = v["handoff"]
    if h:
        if (h["status"], h["head_sha"], h["pr"]) != (status_value, head_sha, pr):
            raise Refused(EXIT_CONFLICT, ["já existe HANDOFF diferente para este claim; alteração exige evento explícito"])
        return {"status": "already_handed_off", "text": None}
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
