"""GhRestAdapter com runner falso: paginação, falha fechada, filtro de PR, sem rede e sem escrita."""

import json
import subprocess
import unittest

from orch_helpers import HEAD  # noqa: F401  (garante sys.path)

from harness.orchestrator.adapter import AdapterError, GhRestAdapter


class Runner:
    def __init__(self, pages, fail_at=None, raw=None):
        self.pages, self.calls, self.fail_at, self.raw = pages, [], fail_at, raw

    def __call__(self, argv, timeout):
        self.calls.append((argv, timeout))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            return 1, "", "boom"
        if self.raw is not None:
            return 0, self.raw, ""
        path = argv[4]
        page = int(next(a.split("=")[1] for a in argv if a.startswith("page=")))
        return 0, json.dumps(self.pages.get((path, page), [])), ""


def gh_issue(n, **kw):
    d = {"number": n, "title": "t", "body": "", "state": "open", "state_reason": None}
    d.update(kw)
    return d


class Adapter(unittest.TestCase):
    def test_arguments_are_fixed_get_only_no_shell_with_timeout(self):
        r = Runner({("repos/o/r/issues", 1): [gh_issue(1)]})
        GhRestAdapter("o/r", runner=r, timeout=7).list_open_issues()
        argv, timeout = r.calls[0]
        self.assertEqual(argv[:4], ["gh", "api", "-X", "GET"])
        self.assertEqual(timeout, 7)
        self.assertNotIn("POST", argv)
        self.assertNotIn("PATCH", argv)

    def test_manual_pagination_and_pr_filter(self):
        page1 = [gh_issue(i) for i in range(1, 4)]
        page1[1]["pull_request"] = {"url": "x"}
        r = Runner({("repos/o/r/issues", 1): page1, ("repos/o/r/issues", 2): [gh_issue(9)]})
        a = GhRestAdapter("o/r", runner=r, per_page=3)
        lst = a.list_open_issues()
        self.assertTrue(lst.complete)
        self.assertEqual([i.number for i in lst.issues], [1, 3, 9])

    def test_error_midway_is_incomplete_not_partial(self):
        r = Runner({("repos/o/r/issues", 1): [gh_issue(1), gh_issue(2)]}, fail_at=2)
        lst = GhRestAdapter("o/r", runner=r, per_page=2).list_open_issues()
        self.assertFalse(lst.complete)
        self.assertEqual(lst.issues, [])

    def test_page_cap_is_incomplete(self):
        full = {("repos/o/r/issues", p): [gh_issue(p)] for p in range(1, 10)}
        lst = GhRestAdapter("o/r", runner=Runner(full), per_page=1, max_pages=3).list_open_issues()
        self.assertFalse(lst.complete)

    def test_invalid_json_and_timeout_fail_closed(self):
        with self.assertRaises(AdapterError):
            GhRestAdapter("o/r", runner=Runner({}, raw="<html>")).get_issue(1)

        def boom(argv, timeout):
            raise subprocess.TimeoutExpired(argv, timeout)
        with self.assertRaises(AdapterError):
            GhRestAdapter("o/r", runner=boom).get_issue(1)

    def test_get_issue_rejects_pull_request_as_dependency(self):
        r = Runner({}, raw=json.dumps(gh_issue(5, pull_request={"url": "x"})))
        self.assertIsNone(GhRestAdapter("o/r", runner=r).get_issue(5))

    def test_explicit_pr_links_only(self):
        pr = {"number": 40, "state": "open", "draft": True, "merged_at": None,
              "body": "Closes #7\nrefs: #3\nFalamos da #8 no meio do texto", "title": "H03 #9",
              "head": {"sha": HEAD, "repo": {"full_name": "o/r"}}}
        r = Runner({("repos/o/r/pulls", 1): [pr]})
        got = GhRestAdapter("o/r", runner=r).list_prs().issues[0]
        self.assertEqual(got.linked_issues, (3, 7))
        self.assertTrue(got.draft)

    def test_per_page_above_api_cap_is_rejected(self):
        # per_page=101 faria o GitHub devolver 100 itens/página e a paginação pararia cedo (complete=True falso)
        for bad in (101, 0, -1, True, "100", 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                GhRestAdapter("o/r", per_page=bad)
        with self.assertRaises(ValueError):
            GhRestAdapter("o/r", max_pages=0)

    def test_page_longer_than_per_page_is_incomplete(self):
        r = Runner({("repos/o/r/issues", 1): [gh_issue(i) for i in range(1, 5)]})
        lst = GhRestAdapter("o/r", runner=r, per_page=3).list_open_issues()
        self.assertFalse(lst.complete)
        self.assertEqual(lst.issues, [])

    def test_malformed_payloads_never_raise_and_never_complete(self):
        bad_issues = [{"number": 1}, {"number": "x", "state": "open"}, {"number": 1, "state": "weird"},
                      {"state": "open"}, [], "texto"]
        for bad in bad_issues:
            lst = GhRestAdapter("o/r", runner=Runner({("repos/o/r/issues", 1): [bad]})).list_open_issues()
            self.assertFalse(lst.complete, repr(bad))
            self.assertEqual(lst.issues, [])
        bad_comments = [{"id": 1}, {"created_at": "2026-11-28T10:00:00Z"}, {"id": "x", "created_at": "t"}, "texto"]
        for bad in bad_comments:
            r = Runner({("repos/o/r/issues", 1): [gh_issue(7)], ("repos/o/r/issues/7/comments", 1): [bad]})
            lst = GhRestAdapter("o/r", runner=r).list_open_issues()
            self.assertFalse(lst.complete, repr(bad))
        bad_prs = [{"number": 1}, {"number": 1, "state": "open", "head": "texto-nao-dict"}, {"state": "open"}, 5]
        for bad in bad_prs:
            lst = GhRestAdapter("o/r", runner=Runner({("repos/o/r/pulls", 1): [bad]})).list_prs()
            self.assertFalse(lst.complete, repr(bad))
            self.assertEqual(lst.issues, [])

    def test_get_issue_with_malformed_payload_raises_adapter_error_only(self):
        for raw in ({"number": 1}, {"number": 1, "state": "weird"}, {"number": "x", "state": "open"}):
            with self.assertRaises(AdapterError):
                GhRestAdapter("o/r", runner=Runner({}, raw=json.dumps(raw))).get_issue(1)

    def test_malformed_pr_payload_blocks_readiness_end_to_end(self):
        from harness.orchestrator import plan
        from orch_helpers import base_scenario, issue as mk_issue
        from harness.orchestrator.adapter import FakeAdapter
        from harness.orchestrator.state import Context
        from harness.orchestrator.timeutil import parse_utc

        class Broken(FakeAdapter):
            def list_prs(self):
                return GhRestAdapter("o/r", runner=Runner({("repos/o/r/pulls", 1): [{"number": 1}]})).list_prs()
        ctx = Context(adapter=Broken(base_scenario(mk_issue(7))), now=parse_utc("2026-11-28T16:00:00Z"),
                      gates_verified=frozenset({7}))
        res = plan.list_ready(ctx)
        self.assertFalse(res["complete"])
        self.assertEqual(res["ready"], [])

    def test_repo_name_validated(self):
        for bad in ("", "a", "a/b/c", "a/b; rm -rf", "a/ b"):
            with self.assertRaises(ValueError):
                GhRestAdapter(bad)

    def test_module_has_no_write_surface(self):
        import harness.orchestrator.adapter as m
        with open(m.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("shell=True", src)
        self.assertNotIn("-X\", \"POST", src)
        self.assertFalse(hasattr(GhRestAdapter, "post_comment"))


if __name__ == "__main__":
    unittest.main()
