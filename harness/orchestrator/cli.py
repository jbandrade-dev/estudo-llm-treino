"""CLI: python -m harness.orchestrator {list-ready,status,claim,resume,handoff}. Somente leitura / dry-run."""

import argparse
import json
import sys

from . import plan
from .adapter import AdapterError, FakeAdapter, GhRestAdapter
from .safety import scrub
from .state import DEFAULT_AUTHORIZED, Context
from .timeutil import TimeError, parse_utc

EXIT_OK, EXIT_USAGE, EXIT_BLOCKED, EXIT_CONFLICT, EXIT_UNPARSEABLE, EXIT_ADAPTER = 0, 2, 3, 4, 5, 7


def _ints(text):
    try:
        return frozenset(int(x) for x in text.replace("#", "").split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("lista de números inválida: %r" % text)


def _parser():
    p = argparse.ArgumentParser(prog="python -m harness.orchestrator", description=__doc__)
    src = argparse.ArgumentParser(add_help=False)
    g = src.add_mutually_exclusive_group(required=True)
    g.add_argument("--repo", help="owner/nome; leitura via gh api REST (somente GET)")
    g.add_argument("--fixture", help="cenário JSON offline (FakeAdapter)")
    src.add_argument("--now", required=True, help="instante UTC injetado (ex.: 2026-11-28T16:00:00Z)")
    src.add_argument("--coordinator-login", action="append", default=None,
                     help="login(s) GitHub autorizado(s) a postar CLAIM/HANDOFF/REVIEW (padrão: jbandrade-dev)")
    src.add_argument("--gates-verified", type=_ints, default=frozenset(), help="issues cujo gate o coordenador verificou")
    src.add_argument("--verified-done", type=_ints, default=frozenset(),
                     help="dependências fechadas com evidência de revisão fornecida pelo coordenador")
    src.add_argument("--format", choices=("table", "json"), default="table")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list-ready", parents=[src])
    st = sub.add_parser("status", parents=[src])
    st.add_argument("issue", type=int)
    cl = sub.add_parser("claim", parents=[src], help="gera texto de CLAIM (dry-run; nunca posta)")
    cl.add_argument("issue", type=int)
    cl.add_argument("--executor", required=True)
    cl.add_argument("--coordinator", required=True)
    cl.add_argument("--base-sha", required=True)
    cl.add_argument("--branch", required=True)
    cl.add_argument("--timestamp", help="fixa o timestamp da intenção original (retries idempotentes)")
    cl.add_argument("--lease-hours", type=int, default=3)
    rs = sub.add_parser("resume", parents=[src], help="gera CLAIM de renovação (dry-run)")
    rs.add_argument("issue", type=int)
    rs.add_argument("--expected-head", required=True)
    rs.add_argument("--executor")
    rs.add_argument("--coordinator", default="coordenador")
    rs.add_argument("--base-sha")
    rs.add_argument("--branch")
    rs.add_argument("--timestamp")
    rs.add_argument("--lease-hours", type=int, default=3)
    ho = sub.add_parser("handoff", parents=[src], help="gera HANDOFF (dry-run)")
    ho.add_argument("issue", type=int)
    ho.add_argument("--claim-id", required=True)
    ho.add_argument("--status", required=True)
    ho.add_argument("--head-sha", required=True)
    ho.add_argument("--pr", type=int, default=None, help="omitir = sem PR (null explícito)")
    ho.add_argument("--risk", required=True)
    ho.add_argument("--follow-up", required=True)
    ho.add_argument("--evidence", required=True)
    return p


def _adapter(args):
    """Constrói o adapter. Fixture ilegível/malformada = falha de leitura (7); repo inválido = uso (2)."""
    if args.fixture:
        try:
            with open(args.fixture, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            raise AdapterError("fixture ilegível (%s)" % type(exc).__name__)
        return FakeAdapter(data)
    return GhRestAdapter(args.repo)


def main(argv=None, out=None, adapter=None):
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    try:
        now = parse_utc(args.now)
    except TimeError as exc:
        out.write("erro: %s\n" % scrub(exc))
        return EXIT_USAGE
    try:
        built = adapter or _adapter(args)
    except ValueError as exc:  # GhRestAdapter: repo inválido
        out.write("erro: %s\n" % scrub(exc))
        return EXIT_USAGE
    except AdapterError as exc:
        out.write("FALHA DE LEITURA: %s\n" % scrub(exc, 400))
        return EXIT_ADAPTER
    try:
        ctx = Context(adapter=built, now=now,
                      authorized=tuple(args.coordinator_login or DEFAULT_AUTHORIZED),
                      verified_done=args.verified_done, gates_verified=args.gates_verified)
        if args.command == "list-ready":
            result = plan.list_ready(ctx)
            out.write(plan.to_json(result) if args.format == "json" else plan.render_table(result))
            return EXIT_ADAPTER if not result["complete"] else EXIT_OK
        if args.command == "status":
            result = plan.status(ctx, args.issue)
            out.write(plan.to_json(result))
            return EXIT_ADAPTER if not result["complete"] else EXIT_OK
        if args.command == "claim":
            result = plan.plan_claim(ctx, args.issue, args.executor, args.coordinator, args.base_sha, args.branch,
                                     args.timestamp, args.lease_hours)
        elif args.command == "resume":
            result = plan.plan_resume(ctx, args.issue, args.expected_head, args.executor, args.coordinator,
                                      args.timestamp, args.lease_hours, args.base_sha, args.branch)
        else:
            result = plan.plan_handoff(ctx, args.issue, args.claim_id, args.status, args.head_sha, args.pr,
                                       args.risk, args.follow_up, args.evidence)
    except plan.Refused as exc:
        out.write("RECUSADO: %s\n" % "; ".join(scrub(r, 600) for r in exc.reasons))
        return exc.code
    except AdapterError as exc:
        out.write("FALHA DE LEITURA: %s\n" % scrub(exc, 400))
        return EXIT_ADAPTER
    if args.format == "json":
        out.write(plan.to_json(result))
    else:
        out.write("%s%s\n" % (result["status"], " claim_id=%s" % result["claim_id"] if "claim_id" in result else ""))
        if result.get("text"):
            out.write("--- texto (NÃO postado; postagem é do coordenador) ---\n" + result["text"])
    return EXIT_OK
