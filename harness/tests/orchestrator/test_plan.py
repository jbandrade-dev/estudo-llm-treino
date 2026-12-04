"""claim / resume / handoff em dry-run: idempotência, corrida T1/T2, retomada, segurança."""

import unittest

from orch_helpers import (BASE, COORD, EXEC, HEAD, HEAD2, NOW, base_scenario, claim_body, comment, ctx_for,
                          handoff_body, issue)

from harness.orchestrator import parse, plan
from harness.orchestrator.adapter import FakeAdapter, GhRestAdapter

TS = "2026-11-28T15:37:59Z"


def claim(ctx, n=7, **kw):
    args = dict(executor=EXEC, coordinator="GPT-6.2 (delegacao humana)", base_sha=BASE, branch="issue/7-orquestrador",
                timestamp=TS)
    args.update(kw)
    return plan.plan_claim(ctx, n, **args)


class Claim(unittest.TestCase):
    def test_claim_text_is_valid_v1_and_matches_real_claim_id(self):
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7})
        res = claim(ctx)
        self.assertEqual((res["status"], res["claim_id"]), ("dry_run", "de29e29a0399"))
        from harness.orchestrator.model import Comment
        parsed = parse.parse_claim(Comment(1, COORD, TS, TS, res["text"]), 7)
        self.assertEqual((parsed.generation, parsed.claim_id, parsed.paths),
                         ("v1", "de29e29a0399", ("harness/orchestrator/", "harness/tests/orchestrator/")))
        self.assertEqual(parsed.lease_until.hour, 18)

    def test_claim_refused_without_verified_gate_or_deps(self):
        ctx, _ = ctx_for(base_scenario(issue(7)))
        with self.assertRaises(plan.Refused) as e:
            claim(ctx)
        self.assertEqual(e.exception.code, plan.EXIT_BLOCKED)
        ctx, _ = ctx_for(base_scenario(issue(7), dep_reviewed=False), gates={7})
        with self.assertRaises(plan.Refused):
            claim(ctx)

    def test_i1_idempotent_with_advancing_clock(self):
        texts = []
        for now in ("2026-11-28T15:40:00Z", "2026-11-28T17:00:00Z"):
            ctx, _ = ctx_for(base_scenario(issue(7)), now=now, gates={7})
            texts.append(claim(ctx))
        self.assertEqual(texts[0], texts[1])  # timestamp fixado na intenção original, não recalculado

    def test_i1b_second_run_after_posting_reports_already_claimed(self):
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7})
        text = claim(ctx)["text"]
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, text)])), now="2026-11-28T16:00:00Z", gates={7})
        res = claim(ctx)
        self.assertEqual((res["status"], res["text"]), ("already_claimed", None))

    def test_claim_id_collision_with_different_payload_is_detected(self):
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7})
        text = claim(ctx)["text"]
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, text)])), gates={7})
        tampered = type(ctx.adapter)  # garante que usamos a mesma classe
        self.assertIs(tampered, FakeAdapter)
        # mesmo id exigiria mesmo payload; payload diferente gera id diferente => conflito de claim ativo
        with self.assertRaises(plan.Refused):
            claim(ctx, executor="Outro Executor")

    def test_c3_comment_injected_between_reads_aborts(self):
        injected = []

        def hook(adapter, n):
            if n == 5 and not injected:  # entre a leitura T1 e a verificação T2
                injected.append(1)
                adapter.add_comment(7, comment(77, "CLAIM R9: native Opus, lease 3h"))
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7}, on_read=hook)
        with self.assertRaises(plan.Refused) as e:
            claim(ctx)
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)
        self.assertTrue(injected)

    def test_c4_two_claims_simultaneous_block_without_picking_a_winner(self):
        a, _ = claim_body(7, executor="A", ts="2026-11-28T15:00:00Z")
        b, _ = claim_body(7, executor="B", ts="2026-11-28T15:00:00Z")
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, a), comment(2, b)])), gates={7})
        with self.assertRaises(plan.Refused) as e:
            claim(ctx, executor="C")
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_incomplete_read_refuses(self):
        scn = base_scenario(issue(7))
        scn["incomplete"] = True
        ctx, _ = ctx_for(scn, gates={7})
        with self.assertRaises(plan.Refused) as e:
            claim(ctx)
        self.assertEqual(e.exception.code, plan.EXIT_ADAPTER)

    def test_secrets_and_private_paths_never_reach_comment_text(self):
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7})
        for kw in ({"executor": "Claude token=abc123"}, {"branch": "issue/7-D:\\jotabdev"},
                   {"coordinator": "dono@example.invalid"}):
            with self.assertRaises(plan.Refused) as e:
                claim(ctx, **kw)
            self.assertEqual(e.exception.code, plan.EXIT_USAGE)
            self.assertNotIn("abc123", str(e.exception))

    def test_bad_sha_and_clock(self):
        ctx, _ = ctx_for(base_scenario(issue(7)), gates={7})
        with self.assertRaises(plan.Refused):
            claim(ctx, base_sha="abc")
        with self.assertRaises(plan.Refused):
            claim(ctx, timestamp="ontem")


class Resume(unittest.TestCase):
    def expired_scenario(self, **kw):
        old, cid = claim_body(7, ts="2026-11-28T12:00:00Z", lease="2026-11-28T15:00:00Z", **kw)
        return base_scenario(issue(7, comments=[comment(1, old, created="2026-11-28T12:00:00Z")])), cid

    def test_r1_resume_after_expiry_builds_renewal_preserving_base(self):
        scn, cid = self.expired_scenario()
        ctx, _ = ctx_for(scn)
        res = plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z")
        self.assertEqual(res["renews"], cid)
        from harness.orchestrator.model import Comment
        p = parse.parse_claim(Comment(9, COORD, "2026-11-28T16:00:00Z", "2026-11-28T16:00:00Z", res["text"]), 7)
        self.assertEqual((p.base_sha, p.expected_head_sha, p.renews), (BASE, HEAD, cid))
        self.assertNotEqual(p.claim_id, cid)

    def test_r2_expected_head_is_mandatory_and_validated(self):
        scn, _ = self.expired_scenario()
        ctx, _ = ctx_for(scn)
        for bad in ("", "abc", None):
            with self.assertRaises(plan.Refused):
                plan.plan_resume(ctx, 7, bad)

    def test_r3_cannot_change_executor(self):
        scn, _ = self.expired_scenario()
        ctx, _ = ctx_for(scn)
        with self.assertRaises(plan.Refused) as e:
            plan.plan_resume(ctx, 7, HEAD, executor="Outro")
        self.assertEqual(e.exception.code, plan.EXIT_BLOCKED)

    def test_r4_resume_is_pure_text_no_execution_and_no_post(self):
        for attr in ("post_comment", "create_comment", "dispatch"):
            self.assertFalse(hasattr(FakeAdapter, attr))
            self.assertFalse(hasattr(GhRestAdapter, attr))
        import harness.orchestrator.plan as p
        self.assertFalse(hasattr(p, "subprocess"))

    def test_r5_legacy_chain_requires_explicit_executor_base_and_branch(self):
        legacy = comment(555, "CLAIM R4: native Opus 5.5, head %s; lease until 2026-11-28T15:00:00Z" % HEAD,
                         created="2026-11-28T12:00:00Z")
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[legacy])))
        with self.assertRaises(plan.Refused) as e:
            plan.plan_resume(ctx, 7, HEAD2, timestamp="2026-11-28T16:00:00Z")
        self.assertEqual(e.exception.code, plan.EXIT_USAGE)
        res = plan.plan_resume(ctx, 7, HEAD2, executor="Opus 5.5", base_sha=BASE, branch="issue/7-orquestrador",
                               timestamp="2026-11-28T16:00:00Z")
        self.assertEqual(res["renews"], "legacy:555")
        self.assertIn("executor_nao_verificavel_em_claim_legado", res["warnings"])
        self.assertIn("renews: legacy:555", res["text"])

    def test_resume_refused_while_conflicted_or_in_review(self):
        a, _ = claim_body(7, executor="A", ts="2026-11-28T15:00:00Z")
        b, _ = claim_body(7, executor="B", ts="2026-11-28T15:00:00Z")
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, a), comment(2, b)])))
        with self.assertRaises(plan.Refused) as e:
            plan.plan_resume(ctx, 7, HEAD)
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)
        body, cid = claim_body(7)
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, body), comment(2, handoff_body(7, cid))])))
        with self.assertRaises(plan.Refused):
            plan.plan_resume(ctx, 7, HEAD)  # PASS do executor aguarda revisão independente
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, body), comment(2, handoff_body(7, cid, status="NEEDS_CHANGES"))])))
        self.assertEqual(plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z")["status"], "dry_run")

    def test_resume_idempotent_for_fixed_timestamp(self):
        scn, _ = self.expired_scenario()
        out = []
        for now in ("2026-11-28T16:00:00Z", "2026-11-28T18:00:00Z"):
            ctx, _ = ctx_for(scn, now=now)
            out.append(plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z"))
        self.assertEqual(out[0], out[1])
        # replay depois que o lease gerado já venceu: recusado (nunca emite texto de lease vencido)
        ctx, _ = ctx_for(scn, now="2026-11-28T19:00:00Z")
        with self.assertRaises(plan.Refused) as e:
            plan.plan_resume(ctx, 7, HEAD, timestamp="2026-11-28T16:00:00Z")
        self.assertEqual(e.exception.code, plan.EXIT_USAGE)


class Handoff(unittest.TestCase):
    def setUp(self):
        self.body, self.cid = claim_body(7)

    def call(self, ctx, **kw):
        args = dict(claim_id=self.cid, status_value="PASS", head_sha=HEAD, pr=None, risk="baixo", follow_up="nenhum",
                    evidence="PR rascunho")
        args.update(kw)
        return plan.plan_handoff(ctx, 7, **args)

    def test_handoff_text_roundtrips_and_states_it_is_not_independent_review(self):
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, self.body)])))
        res = self.call(ctx)
        from harness.orchestrator.model import Comment
        h = parse.parse_handoff(Comment(2, COORD, NOW, NOW, res["text"]), 7)
        self.assertEqual((h.status, h.pr, h.claim_id), ("PASS", None, self.cid))
        self.assertIn("não é veredito de revisão independente", res["text"])

    def test_stale_or_unknown_claim_refused(self):
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, self.body)])))
        with self.assertRaises(plan.Refused):
            self.call(ctx, claim_id="f" * 12)

    def test_i3_repeat_idempotent_and_changed_handoff_refused(self):
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, self.body)])))
        text = self.call(ctx)["text"]
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, self.body), comment(2, text)])))
        self.assertEqual(self.call(ctx)["status"], "already_handed_off")
        with self.assertRaises(plan.Refused) as e:
            self.call(ctx, head_sha=HEAD2)
        self.assertEqual(e.exception.code, plan.EXIT_CONFLICT)

    def test_status_must_be_review_verdict_and_text_is_scrubbed(self):
        ctx, _ = ctx_for(base_scenario(issue(7, comments=[comment(1, self.body)])))
        with self.assertRaises(plan.Refused):
            self.call(ctx, status_value="DONE")
        with self.assertRaises(plan.Refused) as e:
            self.call(ctx, evidence="logs em D:\\jotabdev\\x")
        self.assertEqual(e.exception.code, plan.EXIT_USAGE)


if __name__ == "__main__":
    unittest.main()
