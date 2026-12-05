"""Regressão das contraprovas da revisão independente R2 (PR #40). Cada teste fixa um achado."""

import io
import json
import unittest
from unittest import mock

from orch_helpers import BASE, COORD, HEAD  # noqa: F401  (garante sys.path)

from harness.orchestrator import cli, dag, parse, plan, safety, state, timeutil
from harness.orchestrator.adapter import AdapterError, FakeAdapter, GhRestAdapter, default_runner
from harness.orchestrator.model import Comment

TS = "2026-11-28T15:37:59Z"


def cm(cid, body, created=TS, user=COORD):
    return {"id": cid, "user": user, "created_at": created, "updated_at": created, "body": body}


def claim(n, executor="Exec-A", ts=TS, lease="2026-11-28T18:37:59Z", paths="harness/orchestrator/", branch=None):
    cid = parse.compute_claim_id(n, executor, BASE, ts)
    return (f"CLAIM\nissue: #{n}\ncoordinator: {COORD}\nexecutor: {executor}\ntimestamp_utc: {ts}\n"
            f"base_sha: {BASE}\nbranch: {branch or 'issue/%d-slug' % n}\npaths: {paths}\nlease_until: {lease}\n"
            f"claim_id: {cid}\n"), cid


def handoff(n, cid, status="PASS", pr="#40", head=HEAD, risk="baixo", follow="nenhum", ev="testes"):
    return (f"HANDOFF\nissue: #{n}\nclaim_id: {cid}\nstatus: {status}\nhead_sha: {head}\npr: {pr}\n"
            f"risk: {risk}\nfollow_up: {follow}\nevidence: {ev}\n")


def review(n, verdict, reviewer="Revisor-Independente", head=HEAD, pr="#40"):
    return f"REVIEW\nissue: #{n}\npr: {pr}\nverdict: {verdict}\nhead_sha: {head}\nreviewer: {reviewer}\n"


H00 = {"number": 2, "title": "H00", "body": "", "state": "closed", "state_reason": "completed", "comments": []}


def issue(n, comments=(), paths="harness/orchestrator/", deps="#2", state_="open", reason=None):
    return {"number": n, "title": "I%d" % n, "body": f"## Dependências\n{deps}\n## Escopo / paths exclusivos\n{paths}\n",
            "state": state_, "state_reason": reason, "comments": list(comments)}


def ctx_of(scn, now="2026-11-28T16:00:00Z", gates=(), **kw):
    adp = FakeAdapter(scn, **kw)
    return state.Context(adapter=adp, now=timeutil.parse_utc(now), gates_verified=frozenset(gates))


class B01Review(unittest.TestCase):
    def scn(self, verdict, reviewer="Revisor-Independente", extra=()):
        ctext, cid = claim(7, lease="2026-11-28T18:37:59Z")
        cs = [cm(1, ctext), cm(2, handoff(7, cid), "2026-11-28T16:00:00Z"),
              cm(3, review(7, verdict, reviewer), "2026-11-28T16:10:00Z"), *extra]
        return {"issues": [H00, issue(7, cs)],
                "prs": [{"number": 40, "state": "open", "linked_issues": [7], "head_sha": HEAD,
                         "fork": False}]}

    def test_review_needs_changes_is_reflected_and_allows_resume(self):
        ctx = ctx_of(self.scn("NEEDS_CHANGES"), now="2026-11-28T16:20:00Z")
        st = plan.status(ctx, 7)["issue"]
        self.assertEqual(st["review"], "NEEDS_CHANGES")
        self.assertEqual(st["handoff"]["independent_review"], "NEEDS_CHANGES")
        res = plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:20:00Z")
        self.assertEqual(res["status"], "dry_run")

    def test_review_blocked_or_invalidated_blocks_the_issue(self):
        for verdict in ("BLOCKED", "INVALIDATED"):
            ctx = ctx_of(self.scn(verdict), now="2026-11-28T16:20:00Z")
            st = plan.status(ctx, 7)["issue"]
            self.assertEqual((st["state"], st["review"]), ("BLOCKED", verdict))
            with self.assertRaises(plan.Refused):
                plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:20:00Z")

    def test_self_review_is_ignored_with_warning(self):
        ctx = ctx_of(self.scn("PASS", reviewer="exec-a"), now="2026-11-28T16:20:00Z")
        st = plan.status(ctx, 7)["issue"]
        self.assertEqual(st["review"], "MISSING")
        self.assertTrue(any(w.startswith("review_not_independent") for w in st["warnings"]))

    def test_renewal_does_not_erase_blocked_handoff(self):
        c1, cid1 = claim(7)
        c2, cid2 = claim(7, ts="2026-11-28T17:00:00Z", lease="2026-11-28T20:00:00Z")
        c2 += f"renews: {cid1}\n"
        cs = [cm(1, c1), cm(2, handoff(7, cid1, status="BLOCKED"), "2026-11-28T16:00:00Z"),
              cm(3, c2, "2026-11-28T17:00:00Z")]
        ctx = ctx_of({"issues": [H00, issue(7, cs)], "prs": []}, now="2026-11-28T17:10:00Z")
        st = plan.status(ctx, 7)["issue"]
        self.assertEqual(st["state"], "BLOCKED")
        self.assertTrue(any(f.startswith("stale_blocking_handoff") for f in st["flags"]))


class B02Paths(unittest.TestCase):
    def test_resume_refused_when_other_active_claim_overlaps(self):
        c7, _ = claim(7, "Exec-7", "2026-11-28T12:00:00Z", "2026-11-28T15:00:00Z")
        c8, _ = claim(8, "Exec-8", "2026-11-28T15:30:00Z", "2026-11-28T18:30:00Z", paths="harness/orchestrator/sub/")
        scn = {"issues": [H00, issue(7, [cm(1, c7, "2026-11-28T12:00:00Z")]),
                          issue(8, [cm(2, c8, "2026-11-28T15:30:00Z")], paths="harness/orchestrator/sub/")], "prs": []}
        ctx = ctx_of(scn)
        with self.assertRaises(plan.Refused) as e:
            plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z")
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)
        self.assertIn("path_conflict", plan.status(ctx_of(scn), 7)["issue"]["flags"])

    def test_active_legacy_claim_with_unknown_scope_blocks_candidates(self):
        scn = {"issues": [H00,
                          issue(8, [cm(10, "CLAIM R1: native Opus, lease 3h", "2026-11-28T15:00:00Z")],
                                paths="Definir escopo durante execucao"),
                          issue(7)], "prs": []}
        out = plan.list_ready(ctx_of(scn, gates=[7]))
        self.assertEqual(out["ready"], [])
        row = [r for r in out["issues"] if r["number"] == 7][0]
        self.assertTrue(any(f.startswith("active_claim_scope_unknown") for f in row["flags"]))

    def test_body_paths_are_united_with_claim_paths(self):
        c8, _ = claim(8, paths="docs/x/")
        scn = {"issues": [H00, issue(8, [cm(2, c8)], paths="harness/orchestrator/"), issue(7)], "prs": []}
        out = plan.list_ready(ctx_of(scn, gates=[7]))
        self.assertEqual(out["ready"], [])  # corpo de #8 ocupa harness/orchestrator/ mesmo com claim em docs/x/


class B03Idempotency(unittest.TestCase):
    def scn(self):
        c, _ = claim(7, "Exec-A", "2026-11-28T12:00:00Z", "2026-11-28T15:00:00Z")
        return {"issues": [H00, issue(7, [cm(1, c, "2026-11-28T12:00:00Z")])], "prs": []}

    def test_expired_claim_is_not_already_claimed(self):
        ctx = ctx_of(self.scn(), now="2026-11-28T20:00:00Z", gates=[7])
        with self.assertRaises(plan.Refused):
            plan.plan_claim(ctx, 7, "Exec-A", COORD, BASE, "issue/7-slug", timestamp="2026-11-28T12:00:00Z")
        with self.assertRaises(plan.Refused):
            plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T12:00:00Z")

    def test_active_claim_replay_is_already_claimed(self):
        ctx = ctx_of(self.scn(), now="2026-11-28T13:00:00Z", gates=[7])
        out = plan.plan_claim(ctx, 7, "Exec-A", COORD, BASE, "issue/7-slug", timestamp="2026-11-28T12:00:00Z")
        self.assertEqual(out["status"], "already_claimed")

    def test_resume_replay_after_renewal_posted_is_idempotent(self):
        c1, cid1 = claim(7, ts="2026-11-28T12:00:00Z", lease="2026-11-28T15:00:00Z")
        c2, cid2 = claim(7, ts="2026-11-28T16:00:00Z", lease="2026-11-28T19:00:00Z")
        c2 += f"renews: {cid1}\nexpected_head_sha: {HEAD}\n"
        scn = {"issues": [H00, issue(7, [cm(1, c1, "2026-11-28T12:00:00Z"), cm(2, c2, "2026-11-28T16:00:00Z")])],
               "prs": []}
        ctx = ctx_of(scn, now="2026-11-28T16:30:00Z")
        out = plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z")
        self.assertEqual((out["status"], out["claim_id"]), ("already_claimed", cid2))

    def test_lease_born_expired_is_refused(self):
        scn = {"issues": [H00, issue(7)], "prs": []}
        with self.assertRaises(plan.Refused) as e:
            plan.plan_claim(ctx_of(scn, gates=[7]), 7, "Exec", COORD, BASE, "issue/7-ok",
                            timestamp="2026-11-28T10:00:00Z", lease_hours=1)
        self.assertEqual(e.exception.code, plan.EXIT_USAGE)


class A01InputValidation(unittest.TestCase):
    def ctx(self):
        return ctx_of({"issues": [H00, issue(7)], "prs": []}, gates=[7])

    def test_claim_rejects_inputs_that_would_produce_unparseable_claims(self):
        base = dict(executor="Exec", coordinator=COORD, base_sha=BASE, branch="issue/7-ok",
                    timestamp="2026-11-28T15:37:59Z", lease_hours=3)
        for bad in ({"branch": "feat/invalida"}, {"branch": "issue/8-outra"}, {"branch": "issue/7-Maiuscula"},
                    {"lease_hours": 0}, {"lease_hours": -2}, {"lease_hours": True},
                    {"timestamp": "2026-11-28T15:37:59+00:00"}, {"timestamp": "2026-11-28T15:37:59.500Z"},
                    {"executor": " ExecComEspaco "}, {"executor": "Exec\nbranch: issue/7-injetada"},
                    {"executor": ""}, {"coordinator": "a\rb"}, {"base_sha": "A" * 40}):
            params = dict(base, **bad)
            with self.assertRaises(plan.Refused, msg=repr(bad)):
                plan.plan_claim(self.ctx(), 7, **params)

    def test_generated_claim_roundtrips_through_parser(self):
        out = plan.plan_claim(self.ctx(), 7, "Exec", COORD, BASE, "issue/7-ok", timestamp="2026-11-28T15:37:59Z")
        parsed = parse.parse_claim(Comment(1, COORD, TS, TS, out["text"]), 7)
        self.assertEqual(parsed.claim_id, out["claim_id"])

    def test_handoff_rejects_bad_pr_and_multiline_fields(self):
        c, cid = claim(7)
        ctx = ctx_of({"issues": [H00, issue(7, [cm(1, c)])], "prs": []})
        ok = dict(claim_id=cid, status_value="PASS", head_sha=HEAD, pr=None, risk="baixo", follow_up="nenhum",
                  evidence="ok")
        for bad in ({"pr": -5}, {"pr": 0}, {"pr": True}, {"risk": "a\nstatus: PASS"}, {"evidence": ""},
                    {"follow_up": " x"}, {"claim_id": "xyz"}):
            with self.assertRaises(plan.Refused, msg=repr(bad)):
                plan.plan_handoff(ctx, 7, **dict(ok, **bad))
        self.assertEqual(plan.plan_handoff(ctx, 7, **ok)["status"], "dry_run")


class A02Parse(unittest.TestCase):
    def test_dependencies_fail_closed(self):
        deps, prob = parse.parse_dependencies("## Dependências\n#2\njbandrade-dev/estudo-llm-treino#5\n")
        self.assertIsNotNone(prob)
        deps, prob = parse.parse_dependencies("## Dependências\nissue<!-- x -->#3\n")
        self.assertTrue(prob is not None or 3 in deps)
        deps, prob = parse.parse_dependencies("## Dependências\nNenh<!-- x -->uma\n")
        self.assertIsNotNone(prob)
        self.assertIsNotNone(parse.parse_dependencies("## Dependências\nissue<!-- x -->#3\nNenh<!-- x -->uma\n")[1])
        self.assertIsNotNone(parse.parse_dependencies("## Dependências\n#2\n<!-- #9 -->\n")[1])
        self.assertIsNotNone(parse.parse_dependencies("## Dependências\nGH-5\n")[1])
        self.assertIsNotNone(parse.parse_dependencies("## Dependências\n```\n#5\n```\n#2\n")[1])
        self.assertEqual(parse.parse_dependencies("## Dependências\n#2 (H00), #3\n"), ([2, 3], None))

    def test_paths_fail_closed(self):
        self.assertIsNotNone(parse.parse_paths("## Escopo / paths exclusivos\nN/A\n")[1])
        self.assertIsNotNone(parse.parse_paths("## Escopo / paths exclusivos\nTBD\n")[1])
        self.assertIsNotNone(parse.parse_paths("## Escopo / paths exclusivos\nharness/orchestrator/\nMakefile\n")[1])
        self.assertEqual(parse.parse_paths("## Escopo / paths exclusivos\nharness/orchestrator/\nImplementar x.\n"),
                         (["harness/orchestrator/"], None))


class A03Ordering(unittest.TestCase):
    def scn(self, second_created):
        c, cid = claim(3, "Exec-3", paths="harness/schemas/", branch="issue/3-schemas")
        rev_pass = review(3, "PASS", "Rev-1", pr="#30")
        rev_fail = review(3, "NEEDS_CHANGES", "Rev-2", pr="#30")
        cs = [cm(1, c), cm(2, handoff(3, cid, pr="#30"), "2026-11-28T15:38:00Z"),
              cm(3, rev_pass, "2026-11-28T15:39:00Z"), cm(4, rev_fail, second_created)]
        return {"issues": [H00, issue(3, cs, paths="harness/schemas/", state_="closed", reason="completed")],
                "prs": [{"number": 30, "state": "closed", "merged": True, "linked_issues": [3], "head_sha": HEAD,
                         "merge_commit_sha": "c" * 40}]}

    def test_fractional_second_orders_chronologically(self):
        ctx = ctx_of(self.scn("2026-11-28T15:39:00.500Z"))
        ctx.prs = ctx.adapter.list_prs().issues
        self.assertEqual(state.closed_status(3, ctx)[0], "done_unverified")

    def test_baseline_without_later_review_is_done(self):
        ctx = ctx_of(self.scn("2026-11-28T15:39:00.500Z"))
        scn = self.scn("2026-11-28T15:39:00.500Z")
        scn["issues"][1]["comments"].pop()
        ctx = ctx_of(scn)
        ctx.prs = ctx.adapter.list_prs().issues
        self.assertEqual(state.closed_status(3, ctx)[0], "done")


class A04Adapter(unittest.TestCase):
    def test_default_runner_decodes_utf8(self):
        with mock.patch("subprocess.run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="", stderr="")
            default_runner(["gh"], 5)
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertNotIn("text", run.call_args.kwargs)

    def test_undecodable_output_is_adapter_error(self):
        def runner(argv, timeout):
            raise UnicodeDecodeError("utf-8", b"\x8d", 0, 1, "bad")
        with self.assertRaises(AdapterError):
            GhRestAdapter("o/r", runner=runner).get_issue(1)

    def test_cli_bad_repo_and_bad_fixture(self):
        import os
        import tempfile
        out = io.StringIO()
        self.assertEqual(cli.main(["list-ready", "--repo", "invalido", "--now", "2026-11-28T16:00:00Z"], out=out),
                         cli.EXIT_USAGE)
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write('{"issues": [{"number": 7}]}')
            self.assertEqual(cli.main(["list-ready", "--fixture", bad, "--now", "2026-11-28T16:00:00Z"], out=out),
                             cli.EXIT_ADAPTER)
            self.assertEqual(cli.main(["list-ready", "--fixture", os.path.join(d, "nao-existe.json"),
                                       "--now", "2026-11-28T16:00:00Z"], out=out), cli.EXIT_ADAPTER)
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write("{json quebrado")
            self.assertEqual(cli.main(["list-ready", "--fixture", bad, "--now", "2026-11-28T16:00:00Z"], out=out),
                             cli.EXIT_ADAPTER)

    def test_null_and_bool_comment_fields_make_listing_incomplete(self):
        pages = {("repos/o/r/issues", 1): [{"number": 7, "title": "t", "body": "", "state": "open"}],
                 ("repos/o/r/issues/7/comments", 1): [{"id": True, "created_at": None, "user": {"login": None},
                                                       "body": "oi"}]}

        def runner(argv, timeout):
            page = int(next(a.split("=")[1] for a in argv if a.startswith("page=")))
            return 0, json.dumps(pages.get((argv[4], page), [])), ""
        self.assertFalse(GhRestAdapter("o/r", runner=runner).list_open_issues().complete)


class A05Identity(unittest.TestCase):
    def test_self_review_variants_are_rejected(self):
        for reviewer in ("claude code", "Claude  Code", "ＣＬＡＵＤＥ Ｃｏｄｅ", "Claude​ Code"):
            c, cid = claim(3, "Claude Code", paths="harness/schemas/", branch="issue/3-schemas")
            cs = [cm(1, c), cm(2, handoff(3, cid, pr="#30"), "2026-11-28T15:38:00Z"),
                  cm(3, review(3, "PASS", reviewer, pr="#30"), "2026-11-28T15:39:00Z")]
            scn = {"issues": [H00, issue(3, cs, paths="harness/schemas/", state_="closed", reason="completed")],
                   "prs": [{"number": 30, "state": "closed", "merged": True, "linked_issues": [3],
                            "head_sha": HEAD, "merge_commit_sha": "c" * 40}]}
            ctx = ctx_of(scn)
            ctx.prs = ctx.adapter.list_prs().issues
            self.assertEqual(state.closed_status(3, ctx)[0], "done_unverified", reviewer)

    def test_review_without_pr_binds_by_head_sha(self):
        c, cid = claim(3, "Exec-3", paths="harness/schemas/", branch="issue/3-schemas")
        cs = [cm(1, c), cm(2, handoff(3, cid, pr="#30"), "2026-11-28T15:38:00Z"),
              cm(3, "REVIEW\nissue: #3\nverdict: PASS\nhead_sha: %s\nreviewer: Rev-1\n" % HEAD, "2026-11-28T15:39:00Z")]
        scn = {"issues": [H00, issue(3, cs, paths="harness/schemas/", state_="closed", reason="completed")],
               "prs": [{"number": 30, "state": "closed", "merged": True, "linked_issues": [3],
                        "head_sha": HEAD, "merge_commit_sha": "c" * 40}]}
        ctx = ctx_of(scn)
        ctx.prs = ctx.adapter.list_prs().issues
        self.assertEqual(state.closed_status(3, ctx)[0], "done")

    def test_pr_link_forms(self):
        prs = [{"number": 40, "state": "open", "draft": False, "merged_at": None, "body": "- Closes #3, #7\n* Fixes #9\n",
                "head": {"sha": HEAD, "repo": {"full_name": "o/r"}}}]
        got = GhRestAdapter("o/r", runner=lambda argv, t: (0, json.dumps(prs), "")).list_prs().issues[0]
        self.assertEqual(got.linked_issues, (3, 7, 9))
        self.assertFalse(got.fork)

    def test_pr_without_head_is_incomplete_read_not_silent_drop(self):
        prs = [{"number": 40, "state": "open", "draft": False, "merged_at": None, "body": "- Closes #3, #7\n"}]
        lst = GhRestAdapter("o/r", runner=lambda argv, t: (0, json.dumps(prs), "")).list_prs()
        self.assertFalse(lst.complete)
        self.assertTrue(lst.problems)

    def test_fork_pr_does_not_make_issue_running(self):
        c, _ = claim(7)
        scn = {"issues": [H00, issue(7, [cm(1, c)])],
               "prs": [{"number": 41, "state": "open", "linked_issues": [7], "fork": True}]}
        self.assertEqual(plan.status(ctx_of(scn), 7)["issue"]["state"], "CLAIMED")
        scn["prs"][0]["fork"] = False
        self.assertEqual(plan.status(ctx_of(scn), 7)["issue"]["state"], "RUNNING")
        prs = [{"number": 41, "state": "open", "body": "Refs #7", "head": {"sha": HEAD, "repo": {"full_name": "x/r"}}}]
        got = GhRestAdapter("o/r", runner=lambda argv, t: (0, json.dumps(prs), "")).list_prs().issues[0]
        self.assertTrue(got.fork)


class M01Snapshot(unittest.TestCase):
    """Mutação injetada na SEGUNDA leitura do tipo indicado (a releitura T2) deve abortar sem texto."""

    @staticmethod
    def on(call, mutate):
        done = []

        def hook(adp, _n):
            if adp.calls.get(call) == 2 and not done:
                done.append(1)
                mutate(adp)
        return hook

    def scn(self):
        return {"issues": [H00, issue(9, paths="a/9/", deps="Nenhuma"), issue(7)], "prs": []}

    def claim(self, hook):
        ctx = ctx_of(self.scn(), gates=[7], on_read=hook)
        return plan.plan_claim(ctx, 7, "Exec", COORD, BASE, "issue/7-h03", timestamp="2026-11-28T15:37:59Z")

    def test_unmutated_baseline_is_dry_run(self):
        self.assertEqual(self.claim(None)["status"], "dry_run")

    def test_body_mutation_between_reads_is_detected(self):
        def mutate(adp):
            adp._issues[7]["body"] = "## Dependências\n#2 #9\n## Escopo / paths exclusivos\nharness/orchestrator/\n"
        with self.assertRaises(plan.Refused) as e:
            self.claim(self.on("list_open_issues", mutate))
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_pr_change_between_reads_is_detected(self):
        with self.assertRaises(plan.Refused) as e:
            self.claim(self.on("list_prs", lambda adp: adp._prs.append(parse_pr())))
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_closed_dependency_change_between_reads_is_detected(self):
        def mutate(adp):
            adp.add_comment(2, cm(77, review(2, "NEEDS_CHANGES"), "2026-11-28T15:50:00Z"))
        with self.assertRaises(plan.Refused) as e:
            self.claim(self.on("get_issue", mutate))
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_handoff_also_checks_t1_t2(self):
        c, cid = claim(7)
        scn = {"issues": [H00, issue(7, [cm(1, c)])], "prs": []}

        def mutate(adp):
            adp.add_comment(7, cm(5, "comentario qualquer", "2026-11-28T16:01:00Z"))
        ctx = ctx_of(scn, on_read=self.on("list_open_issues", mutate))
        with self.assertRaises(plan.Refused) as e:
            plan.plan_handoff(ctx, 7, cid, "PASS", HEAD, None, "baixo", "nenhum", "ok")
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)


def parse_pr():
    from harness.orchestrator.adapter import pr_from_dict
    return pr_from_dict({"number": 99, "state": "open", "linked_issues": [7]})


class M02LegacyChain(unittest.TestCase):
    def test_two_legacy_keyed_claims_from_different_executors_conflict(self):
        c1 = "CLAIM\nissue: #7\nexecutor: Agente-A\nbranch: issue/7-a\npaths: harness/orchestrator/\nlease_until: 2026-11-28T18:00:00Z\n"
        c2 = "CLAIM\nissue: #7\nexecutor: Agente-B\nbranch: issue/7-b\npaths: harness/orchestrator/\nlease_until: 2026-11-28T18:30:00Z\n"
        scn = {"issues": [H00, issue(7, [cm(10, c1, "2026-11-28T15:00:00Z"), cm(11, c2, "2026-11-28T15:05:00Z")])],
               "prs": []}
        self.assertEqual(plan.status(ctx_of(scn), 7)["issue"]["state"], "BLOCKED")

    def test_compatible_legacy_claims_still_chain(self):
        c1 = "CLAIM\nissue: #7\nexecutor: Agente-A\nbranch: issue/7-a\npaths: harness/orchestrator/\nlease_until: 2026-11-28T18:00:00Z\n"
        c2 = c1.replace("18:00:00Z", "18:30:00Z")
        scn = {"issues": [H00, issue(7, [cm(10, c1, "2026-11-28T15:00:00Z"), cm(11, c2, "2026-11-28T15:05:00Z")])],
               "prs": []}
        self.assertEqual(plan.status(ctx_of(scn), 7)["issue"]["state"], "CLAIMED")


class M03Safety(unittest.TestCase):
    def test_safety_paths_and_repo_validation(self):
        for text in ("log em `/home/jota/secret/run.log`", 'ver "/Users/x/y"', "hf_" + "a" * 30, "sk-" + "b" * 24,
                     "AKIA" + "A" * 16, "Bearer abcd+efgh/ijkl=mnop1234", "-----BEGIN " + "RSA PRIVATE KEY" + "-----"):
            with self.assertRaises(safety.UnsafeText, msg=text):
                safety.check_public_text("evidence", text)
        for bad in ("harness/nul .txt", "harness/CONIN$", "harness/LPT¹", "a//b", "harness/​orch/"):
            with self.assertRaises(dag.PathInvalid, msg=repr(bad)):
                dag.normalize_path(bad)
        for bad in ("../user", "./x", "o/..", "-o/r", ".."):
            with self.assertRaises(ValueError, msg=bad):
                GhRestAdapter(bad)

    def test_warnings_never_echo_secret_values(self):
        secret = "ghp_" + "x" * 30
        body = "CLAIM\nissue: #7\nexecutor: E\nclaim_id: %s\nschema: nope\n" % secret
        scn = {"issues": [H00, issue(7, [cm(1, body)])], "prs": []}
        dump = json.dumps(plan.status(ctx_of(scn), 7))
        self.assertNotIn(secret, dump)


class L01(unittest.TestCase):
    def test_handoff_idempotency_checks_all_fields(self):
        c, cid = claim(7)
        cs = [cm(1, c), cm(2, handoff(7, cid, risk="ALTO - perda de dados", follow="#99", ev="log1"),
                          "2026-11-28T16:00:00Z")]
        ctx = ctx_of({"issues": [H00, issue(7, cs)], "prs": []}, now="2026-11-28T16:05:00Z")
        with self.assertRaises(plan.Refused) as e:
            plan.plan_handoff(ctx, 7, cid, "PASS", HEAD, 40, "nenhum", "nenhum", "outro")
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)
        same = plan.plan_handoff(ctx_of({"issues": [H00, issue(7, cs)], "prs": []}, now="2026-11-28T16:05:00Z"),
                                 7, cid, "PASS", HEAD, 40, "ALTO - perda de dados", "#99", "log1")
        self.assertEqual(same["status"], "already_handed_off")

    def test_claim_id_collision_hits_conflict_branch(self):
        c, cid = claim(7, "Exec-A")
        scn = {"issues": [H00, issue(7, [cm(1, c)])], "prs": []}
        with mock.patch.object(parse, "compute_claim_id", return_value=cid):
            with self.assertRaises(plan.Refused) as e:
                plan.plan_claim(ctx_of(scn, now="2026-11-28T16:00:00Z", gates=[7]), 7, "Outro", COORD, BASE,
                                "issue/7-slug", timestamp=TS)
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_lease_until_keeps_full_precision(self):
        c = ("CLAIM\nissue: #7\nexecutor: E\nbranch: issue/7-a\npaths: harness/orchestrator/\n"
             "lease_until: 2026-11-28T16:00:00.999999Z\n")
        scn = {"issues": [H00, issue(7, [cm(1, c, "2026-11-28T15:00:00Z")])], "prs": []}
        v = plan.status(ctx_of(scn, now="2026-11-28T16:00:00.999500Z"), 7)["issue"]
        self.assertEqual(v["lease_until"], "2026-11-28T16:00:00.999999Z")
        self.assertFalse(v["lease_expired"])

    def test_canonical_payload_removed(self):
        self.assertFalse(hasattr(parse, "canonical_payload"))


if __name__ == "__main__":
    unittest.main()
