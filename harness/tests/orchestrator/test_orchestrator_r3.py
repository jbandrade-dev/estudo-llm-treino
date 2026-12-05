"""Regressão das contraprovas da revisão independente R3 (PR #40)."""


import io
import json
import unittest
import unittest.mock  # noqa: F401

import contextlib
import types

from orch_helpers import HEAD as _H  # noqa: F401  (garante sys.path)

from harness.orchestrator import cli, parse, plan, state, timeutil
from harness.orchestrator.adapter import FakeAdapter, GhRestAdapter


@contextlib.contextmanager
def raises(exc):
    """Substituto mínimo de pytest.raises (o CI roda só com a biblioteca padrão)."""
    holder = types.SimpleNamespace(value=None)
    try:
        yield holder
    except exc as caught:
        holder.value = caught
    else:
        raise AssertionError("%s não foi levantada" % exc.__name__)


NOW = "2026-11-28T16:00:00Z"
BASE, HEAD = "a" * 40, "b" * 40
TOKEN = "ghp_" + "A" * 30  # sintético


def cm(i, body, at="2026-11-28T15:00:00Z"):
    return dict(id=i, user="jbandrade-dev",
                created_at=at, updated_at=at, body=body)


def claim(n=7, paths="a/", ts="2026-11-28T15:00:00Z",
          renews=None):
    cid = parse.compute_claim_id(n, "executor", BASE, ts)
    body = (
        f"CLAIM\nissue: #{n}\ncoordinator: humano\nexecutor: executor\n"
        f"timestamp_utc: {ts}\nbase_sha: {BASE}\nbranch: issue/{n}-x\n"
        f"paths: {paths}\nlease_until: 2026-11-28T18:00:00Z\n"
        f"claim_id: {cid}\n"
    )
    if renews:
        body += f"renews: {renews}\n"
    return body, cid


def handoff(cid, status="PASS"):
    return (
        f"HANDOFF\nissue: #7\nclaim_id: {cid}\nstatus: {status}\n"
        f"head_sha: {HEAD}\npr: null\nrisk: baixo\n"
        "follow_up: nenhum\nevidence: ok\n"
    )


def issue(n, paths="a/", comments=(), deps="Nenhuma"):
    return dict(
        number=n, title="x", state="open",
        body=f"## Dependências\n{deps}\n## Escopo\n{paths}\n",
        comments=list(comments),
    )


def ctx(*issues):
    return state.Context(
        FakeAdapter(dict(issues=list(issues))),
        timeutil.parse_utc(NOW),
        gates_verified=frozenset(i["number"] for i in issues),
    )


def case_html_dependency_split_cannot_release_claim():
    deps, problem = parse.parse_dependencies(
        "## Dependências\n#<!-- x -->3\nNenhuma\n"
    )
    assert problem is not None or 3 in deps


def case_unparseable_claim_keeps_other_scope_unknown():
    body, _ = claim()
    views = plan.build_views(ctx(
        issue(7, comments=[
            cm(1, body), cm(2, "CLAIM\npaths: b/\n")
        ]),
        issue(8, paths="b/"),
    ))[0]
    assert not views[8]["ready"]


def case_superseded_claim_paths_stay_reserved():
    old, cid = claim(paths="b/")
    new, _ = claim(
        paths="a/", ts="2026-11-28T15:30:00Z", renews=cid
    )
    views = plan.build_views(ctx(
        issue(7, comments=[
            cm(1, old), cm(2, new, "2026-11-28T15:30:00Z")
        ]),
        issue(8, paths="b/"),
    ))[0]
    assert not views[8]["ready"]


def case_renewal_cannot_erase_blocking_review():
    body, cid = claim()
    new, _ = claim(ts="2026-11-28T15:30:00Z", renews=cid)
    review = (
        f"REVIEW\nissue: #7\nverdict: BLOCKED\n"
        f"head_sha: {HEAD}\nreviewer: independente\n"
    )
    context = ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review, "2026-11-28T15:20:00Z"),
        cm(4, new, "2026-11-28T15:30:00Z"),
    ]))
    with raises(plan.Refused):
        plan.plan_resume(
            context, 7, HEAD, timestamp="2026-11-28T16:00:00Z"
        )


def case_future_intent_does_not_extend_lease():
    with raises(plan.Refused):
        plan.plan_claim(
            ctx(issue(7)), 7, "executor", "humano",
            BASE, "issue/7-x", timestamp="2099-01-01T00:00:00Z",
        )


def case_missing_comment_body_is_incomplete():
    comment = cm(1, "CLAIM")
    del comment["body"]
    comment["user"] = {"login": comment["user"]}

    def runner(argv, timeout):
        data = (
            [comment] if "repos/o/r/issues/7/comments" in argv
            else [issue(7)]
        )
        return 0, json.dumps(data), ""

    listing = GhRestAdapter("o/r", runner=runner).list_open_issues()
    assert not listing.complete


def case_missing_updated_at_is_incomplete():
    body, _ = claim()
    comment = cm(1, body)
    del comment["updated_at"]
    comment["user"] = {"login": comment["user"]}

    def runner(argv, timeout):
        data = (
            [comment] if "repos/o/r/issues/7/comments" in argv
            else [issue(7)]
        )
        return 0, json.dumps(data), ""

    assert not GhRestAdapter(
        "o/r", runner=runner
    ).list_open_issues().complete


def case_duplicate_issue_across_pages_is_incomplete():
    def runner(argv, timeout):
        if "repos/o/r/issues" in argv:
            data = [] if "page=3" in argv else [issue(7)]
        else:
            data = []
        return 0, json.dumps(data), ""

    assert not GhRestAdapter(
        "o/r", runner=runner, per_page=1
    ).list_open_issues().complete


def case_path_warning_does_not_echo_token():
    view = plan.build_views(
        ctx(issue(7, paths="//" + TOKEN + "/"))
    )[0][7]
    assert TOKEN not in "\n".join(view["warnings"])


def case_invalid_now_does_not_echo_token():
    out = io.StringIO()
    cli.main(
        ["status", "7", "--fixture", "unused", "--now", TOKEN],
        out=out, adapter=FakeAdapter({"issues": []}),
    )
    assert TOKEN not in out.getvalue()


def case_handoff_before_claim_cannot_close_lease():
    body, cid = claim(ts="2026-11-28T15:30:00Z")
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(2, body, "2026-11-28T15:30:00Z"),
    ])))[0][7]
    assert view["handoff"] is None or view["state"] == "BLOCKED"


def case_extreme_legacy_lease_is_structured_refusal():
    out = io.StringIO()
    code = cli.main(
        ["status", "7", "--fixture", "unused", "--now", NOW],
        out=out,
        adapter=FakeAdapter({"issues": [
            issue(7, comments=[
                cm(1, "CLAIM lease 999999999999999999999999h")
            ])
        ]}),
    )
    assert code in (
        cli.EXIT_OK, cli.EXIT_BLOCKED, cli.EXIT_UNPARSEABLE
    )
    assert "unparseable_claim" in out.getvalue()


def case_probe05_keeps_dependency():
    deps, problem = parse.parse_dependencies(
        "## Dependências\nissue<!-- x -->#3\nNenh<!-- x -->uma\n"
    )
    assert problem is not None or 3 in deps


def case_probe08_fails_closed():
    def runner(argv, timeout):
        return 0, json.dumps([dict(
            number=40, state="open", draft=False,
            merged_at=None, body="- Closes #3, #7\n",
        )]), ""

    listing = GhRestAdapter("o/r", runner=runner).list_prs()
    assert not listing.complete


def case_unknown_legacy_claim_cannot_bridge_incompatible_executors():
    def legacy(executor=None):
        return (
            "CLAIM\n"
            + (f"executor: {executor}\n" if executor else "")
            + "lease_until: 2026-11-28T18:00:00Z\n"
        )

    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, legacy("A")),
        cm(2, legacy(), "2026-11-28T15:10:00Z"),
        cm(3, legacy("B"), "2026-11-28T15:20:00Z"),
    ])))[0][7]
    assert view["state"] == "BLOCKED"


def case_malformed_fixture_collection_is_adapter_error():
    from unittest.mock import patch

    out = io.StringIO()
    with patch(
        "builtins.open",
        return_value=io.StringIO('{"issues": null}'),
    ):
        code = cli.main(
            ["status", "7", "--fixture", "unused", "--now", NOW],
            out=out,
        )
    assert code == cli.EXIT_ADAPTER

def case_history_blocking_review_also_blocks_status():
    body, cid = claim()
    new, _ = claim(ts="2026-11-28T15:30:00Z", renews=cid)
    review = (f"REVIEW\nissue: #7\nverdict: INVALIDATED\nhead_sha: {HEAD}\nreviewer: independente\n")
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, body), cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review, "2026-11-28T15:20:00Z"), cm(4, new, "2026-11-28T15:30:00Z"),
    ])))[0][7]
    assert view["state"] == "BLOCKED"


def case_consistent_legacy_chain_still_resolves():
    def legacy(ex):
        return f"CLAIM\nexecutor: {ex}\nlease_until: 2026-11-28T18:00:00Z\n"
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, legacy("A")), cm(2, legacy("A"), "2026-11-28T15:10:00Z")])))[0][7]
    assert view["state"] == "CLAIMED"


def case_invalid_now_message_has_no_value():
    with raises(timeutil.TimeError) as e:
        timeutil.parse_utc(TOKEN)
    assert TOKEN not in str(e.value)


class R3Regression(unittest.TestCase):
    """Executa cada caso como teste unittest (o runner do CI só coleta unittest)."""


for _name, _fn in list(globals().items()):
    if _name.startswith("case_") and callable(_fn):
        setattr(R3Regression, "test_" + _name[5:], staticmethod(_fn))


if __name__ == "__main__":
    unittest.main()
