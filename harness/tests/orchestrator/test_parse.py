"""Parsers: duas gerações de CLAIM, HANDOFF, REVIEW, dependências e paths. Textos reais de #3 e #27."""

import unittest

from orch_helpers import BASE, HEAD, claim_body, comment, handoff_body, issue_body, review_body

from harness.orchestrator import parse
from harness.orchestrator.dag import PathInvalid, find_cycle, normalize_path, overlaps
from harness.orchestrator.safety import UnsafeText, check_public_text
from harness.orchestrator.timeutil import parse_utc

GEN1 = """CLAIM
issue: #3
coordinator: GPT-6.2 (delegacao humana)
executor: Claude Code / claude-sonnet-5-5
timestamp_utc: 2026-11-25T04:54:21Z
base_sha: ca6c960a3c8469acec80e4b5c95056f99aaa5041
branch: issue/3-schemas
paths: harness/schemas/, harness/tests/
lease_until: 2026-11-25T07:54:21Z
CPU only. Sem push/merge pelo executor."""
PROSE_ABS = ("CLAIM R3: native Opus 5.5, head e897cbc3b7a443c025b7332b0852725a23ebbb25; isolated CPU only; "
             "lease until 2026-11-26T19:35:16.8534636Z")
PROSE_REL = ("CLAIM R4 — native Claude Opus 5.5, high effort, coordinator-controlled worktree, "
             "base a123c30d6b5234858007f2e23f7578597f30ba1d, lease 3h. Scope R27-R3-01 only.")
RENEWAL = ("CLAIM renewal by coordinator: previous lease expired, no competing claim observed. "
           "Lease until 2026-11-26T00:40:30.6721013Z. CPU only.")


def c(cid, body, created="2026-11-26T16:35:18Z", updated=None):
    from orch_helpers import comment as mk
    from harness.orchestrator.model import Comment
    d = mk(cid, body, created=created, updated=updated)
    return Comment(d["id"], d["user"], d["created_at"], d["updated_at"], d["body"])


class ClaimParsing(unittest.TestCase):
    def test_p1_generation1_keyed(self):
        cl = parse.parse_claim(c(1, GEN1, "2026-11-25T04:54:25Z"), 3)
        self.assertEqual((cl.generation, cl.claim_id, cl.issue), ("legacy-keyed", "legacy:1", 3))
        self.assertEqual(cl.lease_until, parse_utc("2026-11-25T07:54:21Z"))
        self.assertEqual(cl.paths, ("harness/schemas/", "harness/tests/"))

    def test_p2_prose_absolute_lease_and_seven_digit_fraction(self):
        cl = parse.parse_claim(c(2, PROSE_ABS), 3)
        self.assertEqual(cl.generation, "legacy-prose")
        self.assertEqual(cl.lease_until.microsecond, 853463)  # truncado, nunca arredondado para cima
        self.assertEqual(cl.expected_head_sha, "e897cbc3b7a443c025b7332b0852725a23ebbb25")

    def test_p3_relative_lease_from_comment_time(self):
        cl = parse.parse_claim(c(3, PROSE_REL, "2026-11-27T16:50:40Z"), 27)
        self.assertEqual(cl.lease_until, parse_utc("2026-11-27T19:50:40Z"))

    def test_p3b_capitalized_renewal(self):
        cl = parse.parse_claim(c(4, RENEWAL), 3)
        self.assertEqual(cl.lease_until.second, 30)
        self.assertEqual(cl.lease_until.microsecond, 672101)

    def test_p4_v1_roundtrip_and_claim_id_formula(self):
        body, cid = claim_body(7)
        self.assertEqual(cid, "de29e29a0399")  # claim real da #7 (coordenador)
        cl = parse.parse_claim(c(5, body), 7)
        self.assertEqual((cl.generation, cl.claim_id, cl.executor), ("v1", cid, "Claude Code / frente H03 (desenho)"))

    def test_p5_claim_word_outside_first_line_is_not_a_claim(self):
        self.assertIsNone(parse.classify("Segue o CLAIM de ontem, lease 3h"))
        self.assertIsNone(parse.classify("claim: x"))
        self.assertEqual(parse.classify("CLAIM R2: x"), "claim")
        self.assertEqual(parse.classify("\n\nCLAIM\nissue: #1"), "claim")

    def test_p6_malformed_claims_raise(self):
        bad = {
            "sem lease": "CLAIM R9: native Opus, sem lease nenhum",
            "dois leases": "CLAIM: lease 3h e depois lease until 2026-11-26T19:35:16Z",
            "campo duplicado": GEN1 + "\n",
        }
        for label, body in bad.items():
            if label == "campo duplicado":
                body = GEN1.replace("branch: issue/3-schemas", "branch: issue/3-schemas\nbranch: issue/3-outro")
            with self.assertRaises(parse.ParseError, msg=label):
                parse.parse_claim(c(6, body), 3)

    def test_p6b_v1_strictness(self):
        body, cid = claim_body(7)
        cases = {
            "issue diverge do endpoint": (body.replace("issue: #7", "issue: #8"), 7),
            "claim_id adulterado": (body.replace(cid, "0" * 12), 7),
            "sha curto": (body.replace(BASE, BASE[:20]), 7),
            "branch de outra issue": (body.replace("issue/7-orq", "issue/9-orq"), 7),
            "schema desconhecido": (body.replace("CLAIM\n", "CLAIM\nschema: claim/v9\n"), 7),
            "lease anterior ao timestamp": (body.replace("2026-11-28T18:37:59Z", "2026-11-28T15:00:00Z"), 7),
            "timestamp com fração": (body.replace("timestamp_utc: 2026-11-28T15:37:59Z",
                                                  "timestamp_utc: 2026-11-28T15:37:59.5Z"), 7),
        }
        for label, (b, n) in cases.items():
            with self.assertRaises(parse.ParseError, msg=label):
                parse.parse_claim(c(7, b), n)

    def test_legacy_explicit_issue_must_match_endpoint(self):
        with self.assertRaises(parse.ParseError):
            parse.parse_claim(c(8, GEN1), 4)

    def test_invalid_timestamps_rejected(self):
        for ts in ("2026-13-01T00:00:00Z", "2026-11-28 16:00:00", "2026-11-28T16:00:00+03:00", ""):
            with self.assertRaises(Exception):
                parse_utc(ts)


class OtherParsing(unittest.TestCase):
    def test_handoff_roundtrip_and_validation(self):
        body = handoff_body(7, "de29e29a0399", status="INCONCLUSIVO")
        h = parse.parse_handoff(c(9, body), 7)
        self.assertEqual((h.status, h.pr, h.head_sha), ("INCONCLUSIVO", None, HEAD))
        for broken in (body.replace("status: INCONCLUSIVO", "status: OK"), body.replace("pr: null\n", ""),
                       body.replace(HEAD, "xyz"), body.replace("issue: #7", "issue: #8")):
            with self.assertRaises(parse.ParseError):
                parse.parse_handoff(c(9, broken), 7)

    def test_review_parse(self):
        r = parse.parse_review(c(10, review_body(7)), 7)
        self.assertEqual(r.verdict, "PASS")

    def test_p7_dependencies_ignore_h_codes_and_links(self):
        self.assertEqual(parse.parse_dependencies(issue_body("#2 (H00)\n#3 (H01) https://x.invalid/issues/99")),
                         ([2, 3], None))
        self.assertEqual(parse.parse_dependencies(issue_body("Nenerhuma"))[0], [])
        self.assertIsNotNone(parse.parse_dependencies(issue_body("ver o roadmap"))[1])
        self.assertEqual(parse.parse_dependencies(issue_body("Nenhuma")), ([], None))
        self.assertIsNotNone(parse.parse_dependencies(issue_body(None))[1])

    def test_hidden_none_and_url_dependency_not_ready(self):
        deps, problem = parse.parse_dependencies(
            "## Dependencias\n<!-- Nenhuma -->\nhttps://github.com/jbandrade-dev/estudo-llm-treino/issues/3\n")
        self.assertIsNotNone(problem)

    def test_multiline_paths_not_truncated(self):
        self.assertEqual(parse.parse_paths("## Escopo\nharness/a/\nharness/b/\n## ADRs\n"),
                         (["harness/a/", "harness/b/"], None))

    def test_p8_paths(self):
        self.assertEqual(parse.parse_paths(issue_body())[0], ["harness/orchestrator/", "harness/tests/orchestrator/"])
        self.assertIsNotNone(parse.parse_paths(issue_body(paths=None))[1])
        self.assertIsNotNone(parse.parse_paths(issue_body(paths="texto livre sem path"))[1])


class PathsAndSafety(unittest.TestCase):
    def test_component_prefix_not_string_prefix(self):
        self.assertFalse(overlaps(normalize_path("foo"), normalize_path("foobar")))
        self.assertTrue(overlaps(normalize_path("foo"), normalize_path("foo/bar")))
        self.assertTrue(overlaps(normalize_path("Foo/"), normalize_path("foo\\bar")))  # casefold e barra Windows

    def test_windows_aliases_rejected(self):
        for p in ("C:/x", "/abs", "a/../b", "a/b./c", "a/b /c", "a/file.txt:stream", "PROGRA~1/x", "a/nul.txt",
                  "a/COM1", "", "a/./b"):
            with self.assertRaises(PathInvalid, msg=p):
                normalize_path(p)

    def test_cycle_detection(self):
        self.assertEqual(find_cycle({1: [2], 2: [3], 3: []}), None)
        self.assertIn(1, find_cycle({1: [2], 2: [1]}))

    def test_public_text_refused(self):
        for bad in ("ghp_" + "a" * 30, "token=abc123", "D:\\jotabdev\\x", "/home/user/x", "a@b.com",
                    "Bearer " + "x" * 20):
            with self.assertRaises(UnsafeText, msg=bad):
                check_public_text("f", bad)
        check_public_text("f", "texto normal com harness/orchestrator/")


if __name__ == "__main__":
    unittest.main()
