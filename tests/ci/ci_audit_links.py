"""Offline Markdown local link integrity auditor (stdlib-only, CPU-only).

Checks relative Markdown links across repository documentation without
performing network requests.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".tox",
        "dist",
        "build",
        ".eggs",
    }
)

EXTERNAL_SCHEMES = (
    "http://",
    "https://",
    "mailto:",
    "tel:",
    "ftp://",
    "data:",
    "javascript:",
)

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")
REF_DEF_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+)")


def _strip_fenced_blocks(text: str) -> str:
    """Replace lines inside fenced code blocks with blanks, preserving line numbers."""
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append("")
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
                out_lines.append("")
                continue
        out_lines.append("" if in_fence else line)
    return "\n".join(out_lines)


def _strip_html_comments(text: str) -> str:
    """Replace HTML comments with equivalent newlines so line numbers are preserved."""

    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return HTML_COMMENT_RE.sub(_repl, text)


def _extract_inline_targets(line: str) -> list[str]:
    """Extract inline Markdown link/image targets using balanced parenthesis scanning."""
    targets: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        idx = line.find("](", i)
        if idx == -1:
            break
        # Require a matching '[' earlier on the same line.
        open_bracket = line.rfind("[", 0, idx)
        if open_bracket == -1:
            i = idx + 2
            continue
        j = idx + 2
        depth = 1
        while j < n and depth > 0:
            ch = line[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if depth == 0:
            targets.append(line[idx + 2 : j - 1])
            i = j
        else:
            i = idx + 2
    return targets


def _normalize_target(raw_target: str) -> str:
    target = raw_target.strip()
    if not target:
        return ""
    if target.startswith("<"):
        end = target.find(">")
        if end != -1:
            return target[1:end].strip()
    # Strip optional title: path "title" or path 'title'
    m_title = re.match(r"""^(\S+)\s+(?:"[^"]*"|'[^']*'|\([^)]*\))\s*$""", target)
    if m_title:
        target = m_title.group(1)
    return target.strip()


def audit_markdown_file(md_path: Path, repo_root: Path) -> dict[str, Any]:
    """Audit all local relative links in a single Markdown file."""
    root = repo_root.resolve()
    rel_file = md_path.resolve().relative_to(root).as_posix()
    errors: list[str] = []
    local_checked = 0
    external_skipped = 0
    anchors_skipped = 0

    try:
        text = md_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "errors": [f"{rel_file}: unable to read Markdown file as UTF-8: {exc}"],
            "local_links_checked": 0,
            "external_links_skipped": 0,
            "anchor_links_skipped": 0,
        }

    cleaned = _strip_html_comments(_strip_fenced_blocks(text))

    for lineno, raw_line in enumerate(cleaned.splitlines(), start=1):
        line = INLINE_CODE_RE.sub("", raw_line)
        targets = _extract_inline_targets(line)

        m_ref = REF_DEF_RE.match(line)
        if m_ref:
            targets.append(m_ref.group(2))

        for raw_target in targets:
            target = _normalize_target(raw_target)
            if not target:
                errors.append(f"{rel_file}:{lineno}: empty Markdown link target")
                continue

            lower = target.lower()
            if lower.startswith(EXTERNAL_SCHEMES):
                external_skipped += 1
                continue

            if target.startswith("#"):
                anchors_skipped += 1
                continue

            path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part:
                anchors_skipped += 1
                continue

            decoded = unquote(path_part)
            local_checked += 1

            if decoded.startswith("/"):
                candidate = (root / decoded.lstrip("/")).resolve()
            else:
                candidate = (md_path.parent / decoded).resolve()

            try:
                candidate.relative_to(root)
            except ValueError:
                errors.append(
                    f"{rel_file}:{lineno}: local link escapes repository root: '{target}'"
                )
                continue

            if not candidate.exists():
                rel_candidate = candidate.relative_to(root).as_posix()
                errors.append(
                    f"{rel_file}:{lineno}: broken local link '{target}' (missing '{rel_candidate}')"
                )

    return {
        "errors": errors,
        "local_links_checked": local_checked,
        "external_links_skipped": external_skipped,
        "anchor_links_skipped": anchors_skipped,
    }


def _iter_markdown_files(repo_root: Path) -> list[Path]:
    root = repo_root.resolve()
    fixtures_dir = (root / "tests" / "ci" / "fixtures").resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")
        )
        current = Path(dirpath).resolve()
        if current == fixtures_dir or fixtures_dir in current.parents:
            continue
        for fname in sorted(filenames):
            if fname.lower().endswith(".md"):
                files.append(current / fname)
    return files


def audit_markdown_links(repo_root: Path) -> dict[str, Any]:
    """Audit all Markdown files in the repository for broken local links."""
    root = repo_root.resolve()
    md_files = _iter_markdown_files(root)
    all_errors: list[str] = []
    local_checked = 0
    external_skipped = 0
    anchors_skipped = 0

    for md_path in md_files:
        res = audit_markdown_file(md_path, root)
        all_errors.extend(res["errors"])
        local_checked += res["local_links_checked"]
        external_skipped += res["external_links_skipped"]
        anchors_skipped += res["anchor_links_skipped"]

    return {
        "ok": len(all_errors) == 0,
        "markdown_files_scanned": len(md_files),
        "local_links_checked": local_checked,
        "external_links_skipped": external_skipped,
        "anchor_links_skipped": anchors_skipped,
        "errors": all_errors,
    }
