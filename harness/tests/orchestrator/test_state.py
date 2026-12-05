"""Estado derivado, dependências, lease, conflito, autoria, paths e listagem incompleta."""

import unittest

from orch_helpers import (BASE, COORD, EXEC, HEAD, HEAD2, NOW, base_scenario, claim_body, comment, ctx_for,
                          done_issue, done_pr, handoff_body, issue, review_body)

from harness.orchestrator import plan


def row(scn, n, **kw):
    ctx, _ = ctx_for(scn, **kw)
    res = plan.list_ready(ctx)
    return next(r for r in res["issues"] if r["number"] == n), res


class Dependencies(unittest.TestCase):
    def test_d1_ready_requires_verified_dependencies_and_gates(self):
        scn = base_scenario(issue(7))
        r, res = row(scn, 7)
        self.assertEqual((r["state"], r["structural_candidate"], r["ready"], r["gates"]),
                         ("READY", True, False, "UNVERIFIED"))  # gate desconhecido => ready:false
        r, res = row(scn, 7, gates={7})
        self.assertTrue(r["ready"])
        self.assertEqual(res["ready"], [7])

    def test_d1b_open_dependency_blocks(self):
        scn = base_scenario(issue(4, deps="Nenhuma", paths="a/4/"), issue(7, deps="#4"))
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["state"], r["ready"], r["blocked_by"]), ("BACKLOG", False, ["4:open"]))

    def test_d2_not_planned_never_counts(self):
        scn = {"issues": [done_issue(3, reason="not_planned"), issue(7)]}
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], r["blocked_by"]), (False, ["3:not_planned"]))

    def test_d3_closed_completed_without_review_is_not_done(self):
        scn = base_scenario(issue(7), dep_reviewed=False)
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], r["blocked_by"]), (False, ["3:done_unverified"]))
        r, res = row(scn, 7, gates={7}, verified={3})  # evidência explícita do coordenador
        self.assertTrue(r["ready"])
        self.assertEqual(res["verified_done_by_coordinator"], [3])

    def test_d3b_review_by_the_executor_does_not_count(self):
        scn = base_scenario(issue(7))
        scn["issues"][1]["comments"] = [
            comment(1, claim_body(3, executor="Revisor Independente")[0], created="2026-11-25T00:00:00Z"),
            comment(2, "REVIEW\nissue: #3\nverdict: PASS\nhead_sha: %s\nreviewer: Revisor Independente\n" % HEAD)]
        r, _ = row(scn, 7, gates={7})
        self.assertEqual(r["blocked_by"], ["3:done_unverified"])

    def test_d3c_review_needs_pass_and_authorized_author(self):
        scn = base_scenario(issue(7))
        scn["issues"][1]["comments"] = [comment(2, "REVIEW\nissue: #3\nverdict: NEEDS_CHANGES\nhead_sha: %s\nreviewer: R\n" % HEAD)]
        self.assertEqual(row(scn, 7, gates={7})[0]["blocked_by"], ["3:done_unverified"])
        scn["issues"][1]["comments"] = [comment(2, "REVIEW\nissue: #3\nverdict: PASS\nhead_sha: %s\nreviewer: R\n" % HEAD,
                                                user="intruso")]
        self.assertEqual(row(scn, 7, gates={7})[0]["blocked_by"], ["3:done_unverified"])

    def test_stale_review_and_unbound_merge_are_rejected(self):
        scn = base_scenario(issue(7))
        scn["issues"][1]["comments"].append(
            comment(999, review_body(3, verdict="NEEDS_CHANGES", head=HEAD2),
                    created="2026-11-28T15:40:00Z"))
        self.assertEqual(row(scn, 7, gates={7})[0]["blocked_by"], ["3:done_unverified"])
        scn = base_scenario(issue(7))
        scn["prs"][0]["head_sha"] = HEAD2
        self.assertFalse(row(scn, 7, gates={7})[0]["ready"])
        scn = base_scenario(issue(7))
        scn["issues"][1]["comments"] = [comment(900, review_body(3))]
        self.assertFalse(row(scn, 7, gates={7})[0]["ready"])

    def test_d4_cycle_blocks_both(self):
        scn = base_scenario(issue(8, deps="#9", paths="a/8/"), issue(9, deps="#8", paths="a/9/"))
        for n in (8, 9):
            r, _ = row(scn, n, gates={n})
            self.assertFalse(r["ready"])
            self.assertTrue(any(f.startswith("cycle:") for f in r["flags"]), r["flags"])

    def test_d5_missing_and_unavailable_dependency(self):
        scn = base_scenario(issue(7, deps="#99"))
        self.assertEqual(row(scn, 7, gates={7})[0]["blocked_by"], ["99:missing"])
        scn = base_scenario(issue(7))
        scn["fail_issue"] = [3]
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], r["blocked_by"]), (False, ["3:unavailable"]))

    def test_d5b_transitive_dependency_closed_but_unverified(self):
        scn = {"issues": [done_issue(2, reviewed=False), done_issue(3, deps="#5", reviewed=True),
                          done_issue(5, deps="Nenhuma", reviewed=False), issue(7)], "prs": [done_pr(3)]}
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], r["blocked_by"]), (False, ["5:done_unverified"]))

    def test_d6_unclear_dependency_section_is_never_ready(self):
        for deps in (None, "ver roadmap"):
            scn = base_scenario(issue(7, deps=deps))
            r, _ = row(scn, 7, gates={7})
            self.assertFalse(r["ready"])
            self.assertIn("deps_unclear", r["flags"])


class ClaimsAndLeases(unittest.TestCase):
    def scn(self, *comments, **kw):
        return base_scenario(issue(7, comments=list(comments), **kw))

    def test_unauthorized_claim_grants_nothing_and_is_reported(self):
        body, _ = claim_body(7)
        r, _ = row(self.scn(comment(1, body, user="intruso")), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("READY", True))
        self.assertIn("unauthorized_claim:1", r["warnings"])
        self.assertIsNone(r["claim"])

    def test_active_claim_is_claimed_and_not_ready(self):
        body, cid = claim_body(7)
        r, _ = row(self.scn(comment(1, body)), 7, gates={7})
        self.assertEqual((r["state"], r["claim"], r["ready"], r["lease_expired"]), ("CLAIMED", cid, False, False))

    def test_running_needs_explicit_open_pr_link(self):
        body, _ = claim_body(7)
        scn = self.scn(comment(1, body))
        scn["prs"] = [{"number": 40, "state": "open", "draft": True, "linked_issues": [7]}]
        self.assertEqual(row(scn, 7)[0]["state"], "RUNNING")
        scn["prs"] = [{"number": 40, "state": "open", "draft": True, "linked_issues": [8]}]
        self.assertEqual(row(scn, 7)[0]["state"], "CLAIMED")

    def test_e1_expired_lease_never_returns_to_ready(self):
        body, _ = claim_body(7, lease="2026-11-28T15:50:00Z")
        r, _ = row(self.scn(comment(1, body)), 7, gates={7})
        self.assertEqual((r["state"], r["ready"], r["lease_expired"]), ("CLAIMED", False, True))
        self.assertIn("lease_expired", r["flags"])

    def test_e2_lease_boundary_is_exclusive(self):
        body, _ = claim_body(7, lease="2026-11-28T16:00:00Z")
        self.assertTrue(row(self.scn(comment(1, body)), 7, now="2026-11-28T16:00:00Z")[0]["lease_expired"])
        self.assertFalse(row(self.scn(comment(1, body)), 7, now="2026-11-28T15:59:59Z")[0]["lease_expired"])
        # lease com 7 casas decimais: 15:59:59.9999999 ainda não expirou às 15:59:59.999999 (truncado)
        legacy = comment(1, "CLAIM R3: lease until 2026-11-28T16:00:00.9999999Z")
        self.assertFalse(row(self.scn(legacy), 7, now="2026-11-28T16:00:00Z")[0]["lease_expired"])
        self.assertTrue(row(self.scn(legacy), 7, now="2026-11-28T16:00:01Z")[0]["lease_expired"])

    def test_c1_two_active_claims_conflict_even_same_executor(self):
        a, _ = claim_body(7, ts="2026-11-28T15:00:00Z")
        b, _ = claim_body(7, ts="2026-11-28T15:30:00Z", lease="2026-11-28T18:30:00Z")
        r, _ = row(self.scn(comment(1, a, created="2026-11-28T15:00:00Z"), comment(2, b)), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("BLOCKED", False))
        self.assertTrue(any(f.startswith("claim_conflict") for f in r["flags"]))

    def test_c2_valid_renewal_is_not_conflict(self):
        a, cida = claim_body(7, ts="2026-11-28T14:00:00Z", lease="2026-11-28T15:00:00Z")
        b, cidb = claim_body(7, ts="2026-11-28T15:30:00Z", lease="2026-11-28T18:30:00Z", renews=cida)
        r, _ = row(self.scn(comment(1, a, created="2026-11-28T14:00:00Z"), comment(2, b)), 7)
        self.assertEqual((r["state"], r["claim"], r["flags"]), ("CLAIMED", cidb, []))

    def test_c2b_renewal_by_other_executor_needs_explicit_transfer(self):
        a, cida = claim_body(7, ts="2026-11-28T14:00:00Z")
        b, _ = claim_body(7, executor="Outro Executor", ts="2026-11-28T15:30:00Z", renews=cida)
        r, _ = row(self.scn(comment(1, a, created="2026-11-28T14:00:00Z"), comment(2, b)), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("BLOCKED", False))
        self.assertTrue(any(f.startswith("renewal_executor_change") for f in r["flags"]))

    def test_c2c_renewal_pointing_nowhere_or_branching_is_blocked(self):
        a, cida = claim_body(7, ts="2026-11-28T14:00:00Z", lease="2026-11-28T15:00:00Z")
        ghost, _ = claim_body(7, ts="2026-11-28T15:30:00Z", renews="f" * 12)
        r, _ = row(self.scn(comment(1, a, created="2026-11-28T14:00:00Z"), comment(2, ghost)), 7)
        self.assertTrue(any(f.startswith("renewal_invalid") for f in r["flags"]))
        b1, _ = claim_body(7, ts="2026-11-28T15:30:00Z", lease="2026-11-28T18:30:00Z", renews=cida)
        b2, _ = claim_body(7, ts="2026-11-28T15:31:00Z", lease="2026-11-28T18:31:00Z", renews=cida)
        r, _ = row(self.scn(comment(1, a, created="2026-11-28T14:00:00Z"), comment(2, b1),
                            comment(3, b2, created="2026-11-28T15:31:00Z")), 7)
        self.assertEqual(r["state"], "BLOCKED")

    def test_renewal_may_reference_legacy_comment_id(self):
        legacy = comment(555, "CLAIM R2: native Opus, lease until 2026-11-28T15:00:00Z", created="2026-11-28T12:00:00Z")
        new, cid = claim_body(7, ts="2026-11-28T15:30:00Z", lease="2026-11-28T18:30:00Z", renews="555")
        r, _ = row(self.scn(legacy, comment(2, new)), 7)
        self.assertEqual((r["state"], r["claim"], r["flags"]), ("CLAIMED", cid, []))

    def test_new_v1_claim_over_legacy_without_renews_conflicts(self):
        legacy = comment(555, "CLAIM R2: native Opus, lease until 2026-11-28T15:00:00Z", created="2026-11-28T12:00:00Z")
        new, _ = claim_body(7)
        r, _ = row(self.scn(legacy, comment(2, new)), 7)
        self.assertEqual(r["state"], "BLOCKED")

    def test_legacy_chain_assumed_with_warning(self):
        a = comment(10, "CLAIM R1: lease until 2026-11-28T10:00:00Z", created="2026-11-28T09:00:00Z")
        b = comment(11, "CLAIM R2: lease until 2026-11-28T18:00:00Z", created="2026-11-28T15:00:00Z")
        r, _ = row(self.scn(a, b), 7)
        self.assertEqual(r["claim"], "legacy:11")
        self.assertIn("legacy_chain_assumed", r["warnings"])

    def test_edited_claim_blocks(self):
        body, _ = claim_body(7)
        r, _ = row(self.scn(comment(1, body, updated="2026-11-28T15:59:00Z")), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("BLOCKED", False))
        self.assertIn("edited:1", r["flags"])

    def test_unparseable_authorized_claim_never_yields_ready(self):
        for bad in ("CLAIM R9: sem lease", "CLAIM\nissue: #7\nissue: #7\nlease_until: 2026-11-28T18:00:00Z"):
            r, _ = row(self.scn(comment(1, bad)), 7, gates={7})
            self.assertEqual((r["state"], r["ready"]), ("BLOCKED", False), bad)

    def test_explicit_issue_field_diverging_from_endpoint_blocks(self):
        body, _ = claim_body(8, branch="issue/8-x")
        r, _ = row(self.scn(comment(1, body)), 7, gates={7})
        self.assertFalse(r["ready"])
        self.assertEqual(r["state"], "BLOCKED")


class Handoffs(unittest.TestCase):
    def scn(self, *comments):
        return base_scenario(issue(7, comments=list(comments)))

    def setUp(self):
        self.claim, self.cid = claim_body(7)

    def test_handoff_moves_to_review_and_is_not_independent_review(self):
        h = handoff_body(7, self.cid)
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h, created="2026-11-28T15:50:00Z")), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("REVIEW", False))
        self.assertEqual((r["handoff"]["executor_delivery"], r["handoff"]["independent_review"]), ("PASS", "MISSING"))

    def test_blocked_handoff_state(self):
        h = handoff_body(7, self.cid, status="BLOCKED")
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h)), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("BLOCKED", False))

    def test_unauthorized_handoff_does_not_end_lease(self):
        h = handoff_body(7, self.cid)
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h, user="intruso")), 7)
        self.assertEqual(r["state"], "CLAIMED")
        self.assertIn("unauthorized_handoff:2", r["warnings"])

    def test_stale_handoff_after_renewal_is_ignored(self):
        h = handoff_body(7, self.cid, status="NEEDS_CHANGES")
        renew, newid = claim_body(7, ts="2026-11-28T15:45:00Z", lease="2026-11-28T18:45:00Z", renews=self.cid)
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h, created="2026-11-28T15:40:00Z"),
                            comment(3, renew, created="2026-11-28T15:45:00Z")), 7)
        self.assertEqual((r["state"], r["claim"]), ("CLAIMED", newid))
        self.assertIn("stale_handoff:2", r["warnings"])

    def test_handoff_for_unknown_claim_is_ignored(self):
        r, _ = row(self.scn(comment(1, self.claim), comment(2, handoff_body(7, "f" * 12))), 7)
        self.assertEqual(r["state"], "CLAIMED")
        self.assertIn("handoff_unknown_claim:2", r["warnings"])

    def test_identical_handoff_repeat_is_idempotent_but_changed_one_conflicts(self):
        h = handoff_body(7, self.cid)
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h), comment(3, h, created="2026-11-28T15:55:00Z")), 7)
        self.assertEqual(r["state"], "REVIEW")
        h2 = handoff_body(7, self.cid, head=HEAD2)
        r, _ = row(self.scn(comment(1, self.claim), comment(2, h), comment(3, h2, created="2026-11-28T15:55:00Z")), 7)
        self.assertTrue(any(f.startswith("handoff_conflict") for f in r["flags"]))
        self.assertNotEqual(r["state"], "READY")

    def test_review_state_with_stale_lease_never_returns_to_ready(self):
        old, cid = claim_body(7, ts="2026-11-28T12:00:00Z", lease="2026-11-28T15:00:00Z")
        r, _ = row(self.scn(comment(1, old, created="2026-11-28T12:00:00Z"), comment(2, handoff_body(7, cid))), 7, gates={7})
        self.assertEqual((r["state"], r["ready"]), ("REVIEW", False))


class PathsAndListing(unittest.TestCase):
    def test_c6_candidate_conflicts_with_active_claim_including_expired_lease(self):
        body, _ = claim_body(8, paths="harness/tests/orchestrator/", branch="issue/8-x", lease="2026-11-28T15:00:00Z")
        scn = base_scenario(issue(7), issue(8, paths="harness/tests/orchestrator/", comments=[comment(1, body)]))
        r, _ = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], r["path_conflict"]), (False, [8]))

    def test_candidates_with_overlapping_paths_block_each_other(self):
        scn = base_scenario(issue(7, paths="harness/orchestrator/"), issue(8, paths="harness/orchestrator/core/"))
        for n in (7, 8):
            r, _ = row(scn, n, gates={7, 8})
            self.assertFalse(r["ready"])
            self.assertIn("path_conflict", r["flags"])

    def test_string_prefix_is_not_a_conflict(self):
        scn = base_scenario(issue(7, paths="harness/orch/"), issue(8, paths="harness/orchestrator/"))
        res = row(scn, 7, gates={7, 8})[1]
        self.assertEqual(res["ready"], [7, 8])

    def test_windows_alias_path_blocks_readiness(self):
        for p in ("harness/orch~1/", "C:/x/", "harness/orch./"):
            r, _ = row(base_scenario(issue(7, paths=p)), 7, gates={7})
            self.assertFalse(r["ready"], p)

    def test_incomplete_listing_never_releases(self):
        scn = base_scenario(issue(7))
        scn["incomplete"] = True
        r, res = row(scn, 7, gates={7})
        self.assertEqual((r["ready"], res["complete"], res["ready"]), (False, False, []))
        self.assertIn("listing_incomplete", r["flags"])

    def test_output_is_deterministic_and_independent_of_clock_when_nothing_expires(self):
        scn = base_scenario(issue(7), issue(8, paths="a/8/"))
        a = plan.to_json({k: v for k, v in plan.list_ready(ctx_for(scn, now="2026-11-28T16:00:00Z", gates={7})[0]).items() if k != "now"})
        b = plan.to_json({k: v for k, v in plan.list_ready(ctx_for(scn, now="2026-11-28T17:30:00Z", gates={7})[0]).items() if k != "now"})
        self.assertEqual(a, b)
        self.assertEqual(a, plan.to_json({k: v for k, v in plan.list_ready(ctx_for(scn, now="2026-11-28T16:00:00Z", gates={7})[0]).items() if k != "now"}))

    def test_status_of_closed_dependency(self):
        ctx, _ = ctx_for(base_scenario(issue(7)))
        self.assertEqual(plan.status(ctx, 3)["issue"]["dependency_status"], "done")


if __name__ == "__main__":
    unittest.main()
