"""Regressão do achado da revisão independente R4 (PR #40): F04 com `pr` divergente.

HANDOFF entregue com `pr: null` e REVIEW negativo citando o número do PR, no mesmo
`head_sha`, deve bloquear, com ou sem renovação do claim. PASS continua exigindo
vínculo estrito por `pr`.
"""

import unittest

from test_orchestrator_r3 import HEAD, claim, cm, ctx, handoff, issue, raises

from harness.orchestrator import plan


def review(verdict="BLOCKED", pr="40", head=HEAD):
    return (f"REVIEW\nissue: #7\nverdict: {verdict}\nhead_sha: {head}\n"
            f"pr: {pr}\nreviewer: independente\n")


def case_blocking_review_with_pr_survives_renewal():
    body, cid = claim()
    new, _ = claim(ts="2026-11-28T15:30:00Z", renews=cid)
    context = ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),  # HANDOFF com pr: null
        cm(3, review(), "2026-11-28T15:20:00Z"),
        cm(4, new, "2026-11-28T15:30:00Z"),
    ]))
    with raises(plan.Refused):
        plan.plan_resume(context, 7, HEAD, timestamp="2026-11-28T16:00:00Z")
    assert plan.build_views(context)[0][7]["state"] == "BLOCKED"


def case_blocking_review_with_pr_blocks_live_handoff():
    body, cid = claim()
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review(), "2026-11-28T15:20:00Z"),
    ])))[0][7]
    assert view["state"] == "BLOCKED"
    assert view["review"] == "BLOCKED"
    assert "review_pr_mismatch:3" in view["warnings"]


def case_invalidated_review_with_pr_blocks_live_handoff():
    body, cid = claim()
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review("INVALIDATED"), "2026-11-28T15:20:00Z"),
    ])))[0][7]
    assert view["state"] == "BLOCKED"


def case_pass_review_with_divergent_pr_stays_unbound():
    body, cid = claim()
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review("PASS"), "2026-11-28T15:20:00Z"),
    ])))[0][7]
    assert view["review"] == "MISSING"
    assert "review_other_head:3" in view["warnings"]


def case_blocking_review_other_head_still_ignored():
    body, cid = claim()
    view = plan.build_views(ctx(issue(7, comments=[
        cm(1, body),
        cm(2, handoff(cid), "2026-11-28T15:10:00Z"),
        cm(3, review(head="c" * 40), "2026-11-28T15:20:00Z"),
    ])))[0][7]
    assert view["state"] == "REVIEW"
    assert "review_other_head:3" in view["warnings"]


class R4Regression(unittest.TestCase):
    """Executa cada caso como teste unittest (o runner do CI só coleta unittest)."""


for _name, _fn in list(globals().items()):
    if _name.startswith("case_") and callable(_fn):
        setattr(R4Regression, "test_" + _name[5:], staticmethod(_fn))
del _name, _fn


if __name__ == "__main__":
    unittest.main()
