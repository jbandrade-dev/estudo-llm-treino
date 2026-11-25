"""Unit tests for offline Markdown local link integrity auditor."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_links import audit_markdown_links

REPO_ROOT = _CI_DIR.parents[1]


class TestCIAuditLinks(unittest.TestCase):
    def test_real_repo_markdown_links_pass(self) -> None:
        result = audit_markdown_links(REPO_ROOT)
        self.assertTrue(
            result["ok"], f"Broken links detected in repo docs: {result['errors']}"
        )
        self.assertGreaterEqual(result["markdown_files_scanned"], 1)

    def test_valid_relative_and_external_links_and_ignored_code_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "target.md").write_text("# Target\n", encoding="utf-8")
            (root / "docs" / "index.md").write_text(
                "\n".join(
                    [
                        "# Index",
                        "- [Valid](target.md#section-1)",
                        "- [External](https://example.com/path_(parens))",
                        "- [Anchor](#index)",
                        "- Inline code `[not a link](missing_inline.md)`",
                        "```markdown",
                        "[not a link in fence](missing_fenced.md)",
                        "```",
                        "<!-- [not a link in comment](missing_comment.md) -->",
                        "",
                        "[ref-ok]: target.md",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res = audit_markdown_links(root)
            self.assertTrue(res["ok"], f"Unexpected errors: {res['errors']}")
            self.assertEqual(res["local_links_checked"], 2)
            self.assertEqual(res["external_links_skipped"], 1)
            self.assertEqual(res["anchor_links_skipped"], 1)

    def test_injected_broken_local_link_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "broken.md").write_text(
                "# Broken\nSee [Missing Spec](DOES_NOT_EXIST.md).\n",
                encoding="utf-8",
            )
            res = audit_markdown_links(root)
            self.assertFalse(res["ok"])
            self.assertTrue(
                any("DOES_NOT_EXIST.md" in err for err in res["errors"]),
                f"Expected missing file error, got: {res['errors']}",
            )

    def test_rejects_empty_link_and_repo_root_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text(
                "[Empty]()\n[Escape](../../../../etc/passwd)\n",
                encoding="utf-8",
            )
            res = audit_markdown_links(root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("empty Markdown link" in e for e in res["errors"]))
            self.assertTrue(any("escapes repository root" in e for e in res["errors"]))


if __name__ == "__main__":
    unittest.main()
