"""Construtores de cenário para os testes do orquestrador. Sem rede, sem credenciais."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.orchestrator import parse  # noqa: E402
from harness.orchestrator.adapter import FakeAdapter  # noqa: E402
from harness.orchestrator.state import Context  # noqa: E402
from harness.orchestrator.timeutil import parse_utc  # noqa: E402

COORD = "jbandrade-dev"
BASE = "1eff35ec49ab1fa6b93c030c939269662e90a79f"
HEAD = "a" * 40
HEAD2 = "b" * 40
NOW = "2026-11-28T16:00:00Z"
EXEC = "Claude Code / frente H03 (desenho)"


def comment(cid, body, user=COORD, created="2026-11-28T15:37:59Z", updated=None):
    return {"id": cid, "user": user, "created_at": created, "updated_at": updated or created, "body": body}


def issue_body(deps="#3 (H01)", paths="harness/orchestrator/, harness/tests/orchestrator/"):
    dep_text = deps if deps is not None else None
    parts = ["## Objetivo\nx\n"]
    if dep_text is not None:
        parts.append("## Dependências\n%s\nNão iniciar antes de H00 e das dependências estarem encerradas.\n" % dep_text)
    parts.append("## Executor recomendado\nx\n")
    if paths is not None:
        parts.append("## Escopo / paths exclusivos\n%s\nImplementar x.\n" % paths)
    parts.append("## ADRs e documentação\n[REDD](https://example.invalid/issues/9)\n")
    return "\n".join(parts)


def issue(n, state="open", reason=None, deps="#3 (H01)", paths="harness/orchestrator/, harness/tests/orchestrator/",
          comments=(), title=None):
    return {"number": n, "title": title or "[H%02d] issue %d" % (n, n), "body": issue_body(deps, paths),
            "state": state, "state_reason": reason, "comments": list(comments)}


def review_body(n, verdict="PASS", head=HEAD, reviewer="Revisor Independente"):
    return "REVIEW\nissue: #%d\nverdict: %s\nhead_sha: %s\nreviewer: %s\n" % (n, verdict, head, reviewer)


def claim_body(n, executor=EXEC, ts="2026-11-28T15:37:59Z", lease="2026-11-28T18:37:59Z", base=BASE,
               renews=None, branch=None, paths="harness/orchestrator/, harness/tests/orchestrator/", extra=""):
    cid = parse.compute_claim_id(n, executor, base, ts)
    lines = ["CLAIM", "issue: #%d" % n, "coordinator: GPT-6.2 (delegacao humana)", "executor: %s" % executor,
             "timestamp_utc: %s" % ts, "base_sha: %s" % base, "branch: %s" % (branch or "issue/%d-orquestrador" % n),
             "paths: %s" % paths, "lease_until: %s" % lease, "claim_id: %s" % cid]
    if renews:
        lines.append("renews: %s" % renews)
    return "\n".join(lines) + "\n" + extra + "\nEscopo livre depois da linha em branco.", cid


def handoff_body(n, claim_id, status="PASS", head=HEAD, pr="null", risk="baixo", follow_up="nenhum", evidence="PR rascunho"):
    return ("HANDOFF\nissue: #%d\nclaim_id: %s\nstatus: %s\nhead_sha: %s\npr: %s\nrisk: %s\nfollow_up: %s\n"
            "evidence: %s\n" % (n, claim_id, status, head, pr, risk, follow_up, evidence))


def done_issue(n, reviewed=True, reason="completed", deps="Nenhuma"):
    claim, cid = claim_body(n, paths="x/%d/" % n)
    cs = [
        comment(700 + n, claim, created="2026-11-28T15:37:59Z"),
        comment(800 + n, handoff_body(n, cid, pr="#%d" % (1000+n)), created="2026-11-28T15:38:00Z"),
        comment(900 + n, review_body(n) + "pr: #%d\n" % (1000+n), created="2026-11-28T15:39:00Z"),
    ] if reviewed else []
    return issue(n, state="closed", reason=reason, deps=deps, comments=cs, paths="x/%d/" % n)


def done_pr(n):
    return {"number": 1000+n, "state": "closed", "draft": False, "merged": True,
            "linked_issues": [n], "head_sha": HEAD, "merge_commit_sha": "c"*40}


def base_scenario(*extra, dep_reviewed=True):
    return {"issues": [done_issue(2, reviewed=False), done_issue(3, reviewed=dep_reviewed, deps="#2 (H00)")] + list(extra),
            "prs": [done_pr(3)] if dep_reviewed else []}


def ctx_for(scenario, now=NOW, gates=(), verified=(), on_read=None, authorized=(COORD,)):
    adapter = FakeAdapter(scenario, on_read=on_read)
    return Context(adapter=adapter, now=parse_utc(now), authorized=tuple(authorized),
                   verified_done=frozenset(verified), gates_verified=frozenset(gates)), adapter
