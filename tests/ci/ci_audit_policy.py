"""CI workflow policy and secret hygiene audits (Python + PyYAML, CPU-only).

Enforces Issue #4 and docs/COMPUTE_BUDGET.md / AGENTS.md guardrails:
- No secrets referenced in CPU CI workflows.
- No Kaggle job execution or Kaggle credentials on push/pull_request.
- CPU-only runners (no GPU or self-hosted GPU runners).
- Bounded timeout-minutes and least-privilege permissions.
- No automated package/model publishing commands in CI.
- High-precision repository scan for accidentally committed credentials,
  covering versioned files under otherwise excluded directories, CI fixtures
  (explicit per-token allowlist only), files larger than 2 MB and Kaggle hex
  keys in context. Findings never include the matched credential.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:
    _pyyaml = None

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

VCS_DIRS = frozenset({".git", ".hg", ".svn"})
# Fallback walk prunes only VCS metadata and derived bytecode (CPython folds
# constant string expressions, so test-assembled synthetic tokens appear in .pyc).
FALLBACK_PRUNED_DIRS = VCS_DIRS | {"__pycache__"}

# Files above MAX_SECRET_SCAN_BYTES are still scanned (and counted as large);
# files above the hard limit fail the audit instead of being silently skipped.
MAX_SECRET_SCAN_BYTES = 2 * 1024 * 1024
MAX_SECRET_SCAN_HARD_LIMIT_BYTES = 32 * 1024 * 1024
MAX_CI_TIMEOUT_MINUTES = 60
MAX_CPU_SMOKE_TIMEOUT_MINUTES = 15

FORBIDDEN_FILENAMES = frozenset({"kaggle.json"})

HIGH_CONFIDENCE_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("github_classic_pat", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    ("github_oauth_token", re.compile(r"\bgho_[A-Za-z0-9]{36}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("openai_style_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
)

# Kaggle legacy API keys are 32 hex chars; only flagged in assignment context
# (KAGGLE_KEY=...) or as kaggle.json-style "key" in a file with Kaggle context.
KAGGLE_KEY_ASSIGNMENT_RE = re.compile(
    r"(?i)\bKAGGLE_(?:API_)?(?:KEY|TOKEN)\b[\"'\]]*\s*[:=]\s*[\"']?"
    r"(?P<secret>[0-9a-f]{32})(?![0-9a-z])"
)
KAGGLE_JSON_KEY_RE = re.compile(r"\"key\"\s*:\s*\"(?P<secret>[0-9a-fA-F]{32})\"")
KAGGLE_CONTEXT_RE = re.compile(r"(?i)kaggle|\"username\"\s*:")

KNOWN_EXAMPLE_TOKENS = frozenset({"AKIAIOSFODNN7EXAMPLE"})

FIXTURES_PREFIX = "tests/ci/fixtures/"

# Explicit allowlist of synthetic secret-like samples in CI fixtures:
# fixture path -> SHA-256 digests of the exact synthetic tokens (never the
# tokens themselves). Any other token, path, or private key block is reported.
SYNTHETIC_SECRET_FIXTURE_ALLOWLIST: dict[str, frozenset[str]] = {}

FORBIDDEN_RUNNER_RE = re.compile(
    r"\b(?:self-hosted|gpu|cuda|nvidia|tpu|a100|h100|v100|l4|t4)\b",
    re.IGNORECASE,
)

FORBIDDEN_KAGGLE_RE = re.compile(
    r"(?:"
    r"\bkaggle\s+(?:kernels|datasets|competitions|models|config|files)\b"
    r"|\bpython(?:3)?\s+-m\s+kaggle\b"
    r"|\bkagglehub\b"
    r"|\bKAGGLE_(?:KEY|USERNAME|API_TOKEN)\b"
    r")",
    re.IGNORECASE,
)

FORBIDDEN_PUBLISH_RE = re.compile(
    r"(?:"
    r"\btwine\s+upload\b"
    r"|\bhuggingface-cli\s+upload\b"
    r"|\bgh\s+release\s+create\b"
    r"|\bdocker\s+push\b"
    r"|\bnpm\s+publish\b"
    r")",
    re.IGNORECASE,
)

SECRET_REF_RE = re.compile(r"\bsecrets\s*\.")

FORBIDDEN_WRITE_PERMISSION_SCOPES = frozenset(
    {
        "contents",
        "packages",
        "deployments",
        "id-token",
        "actions",
        "security-events",
        "pages",
        "issues",
        "pull-requests",
    }
)


def _looks_like_placeholder(token: str) -> bool:
    if token in KNOWN_EXAMPLE_TOKENS:
        return True
    lower = token.lower()
    for marker in ("example", "placeholder", "your_", "dummy", "fake", "sample", "xxxx"):
        if marker in lower:
            return True
    payload = token.split("_", 1)[-1] if "_" in token else token.split("-", 1)[-1]
    if len(payload) >= 12 and len(set(payload.lower())) <= 3:
        return True
    return False


def token_sha256(token: str) -> str:
    """Digest used to allowlist a synthetic token without storing it."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def scan_text_for_secrets(
    text: str,
    rel_path: str,
    *,
    allowed_token_digests: frozenset[str] = frozenset(),
) -> list[str]:
    """Return high-confidence secret findings for text content.

    Findings carry only path, line and pattern label, never the token.
    """
    patterns = list(HIGH_CONFIDENCE_SECRET_PATTERNS)
    patterns.append(("kaggle_api_key_assignment", KAGGLE_KEY_ASSIGNMENT_RE))
    if KAGGLE_CONTEXT_RE.search(text):
        patterns.append(("kaggle_json_key", KAGGLE_JSON_KEY_RE))

    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in patterns:
            for match in pattern.finditer(line):
                token = match.groupdict().get("secret") or match.group(0)
                if label != "private_key_block":
                    if _looks_like_placeholder(token):
                        continue
                    if allowed_token_digests and token_sha256(token) in allowed_token_digests:
                        continue
                findings.append(
                    f"{rel_path}:{lineno}: potential hardcoded secret ({label})"
                )
    return findings


def _walk_files(root: Path, prune: frozenset[str]) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in prune and not (prune is EXCLUDED_DIRS and d.endswith(".egg-info"))
        )
        current = Path(dirpath)
        files.extend(
            current / fname for fname in sorted(filenames) if (current / fname).is_file()
        )
    return files


def _has_excluded_part(rel_posix: str) -> bool:
    return any(
        part in EXCLUDED_DIRS or part.endswith(".egg-info")
        for part in rel_posix.split("/")[:-1]
    )


def _git_ls_files(root: Path, args: list[str]) -> list[str] | None:
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(root), capture_output=True, timeout=60, check=False,
        )
        if top.returncode != 0:
            return None
        toplevel = Path(top.stdout.decode("utf-8", errors="replace").strip())
        if toplevel.resolve() != root.resolve():
            return None
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=off", "ls-files", "-z", *args],
            cwd=str(root), capture_output=True, timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p]


def _run_git(root: Path, args: list[str]) -> bytes | None:
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.quotepath=off", *args],
            cwd=str(root), capture_output=True, timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


REGULAR_BLOB_MODES = frozenset({"100644", "100755"})
GITLINK_MODE = "160000"
SYMLINK_MODE = "120000"


def read_git_snapshot_state(repo_root: Path) -> dict[str, Any] | None:
    """HEAD and index inventory of the git work tree rooted at repo_root.

    Returns None without a usable git work tree. ``head`` is None on an
    unborn branch. ``head_tree`` (``git ls-tree -r HEAD``) and
    ``index_entries`` (stage-0 ``git ls-files --stage``) map every path to
    ``(mode, oid)`` whether or not it exists on disk; ``index`` keeps the
    stage-0 non-gitlink entries as path -> blob id. ``hidden`` maps index
    paths marked assume-unchanged/skip-worktree, whose work tree changes git
    itself ignores. No ``git diff`` is used (R27-R2-02): callers compare raw
    work tree bytes with the blobs.
    """
    root = repo_root.resolve()
    staged = _git_ls_files(root, ["--cached", "--stage"])
    tags = _git_ls_files(root, ["--cached", "-v"])
    if staged is None or tags is None:
        return None
    index_entries: dict[str, tuple[str, str]] = {}
    conflicted: set[str] = set()
    for line in staged:
        meta, _, path = line.partition("\t")
        fields = meta.split()
        if len(fields) != 3 or not path:
            continue
        mode, oid, stage = fields
        if stage != "0":
            conflicted.add(path)
        else:
            index_entries[path] = (mode, oid)
    # `ls-files -v`: lowercase tag = assume-unchanged, S/s = skip-worktree.
    hidden: dict[str, str] = {}
    for line in tags:
        tag, _, path = line.partition(" ")
        if len(tag) != 1 or not path:
            continue
        flags = [
            name for name, marked in (
                ("assume-unchanged", tag.islower()), ("skip-worktree", tag in "Ss")
            ) if marked
        ]
        if flags:
            hidden[path] = "+".join(flags)
    head_raw = _run_git(root, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    head = head_raw.decode("ascii", errors="replace").strip() if head_raw else ""
    head_tree: dict[str, tuple[str, str]] = {}
    if head:
        listing = _run_git(root, ["ls-tree", "-r", "-z", "--full-tree", head])
        if listing is None:
            return None
        for entry in listing.decode("utf-8", errors="replace").split("\0"):
            meta, _, path = entry.partition("\t")
            fields = meta.split()
            if len(fields) == 3 and path:
                head_tree[path] = (fields[0], fields[2])
    return {
        "head": head or None,
        "head_tree": head_tree,
        "index_entries": index_entries,
        "index": {p: oid for p, (mode, oid) in index_entries.items() if mode != GITLINK_MODE},
        "conflicted": conflicted,
        "hidden": hidden,
    }


def read_git_blob(repo_root: Path, oid: str) -> bytes | None:
    """Raw bytes of a blob in the object database (no filters applied)."""
    return _run_git(repo_root.resolve(), ["cat-file", "blob", oid])


def worktree_matches_git_mode(path: Path, mode: str | None) -> bool:
    """Whether the work tree entry has the type of its git entry.

    Regular-file modes (and simulated tracked lists, ``mode=None``) need a
    regular file, so a tracked file replaced by a directory does not match
    (R27-R2-01). Gitlinks need a directory; symlink entries any link or file
    (checkouts without symlink support write a plain file).
    """
    if mode == GITLINK_MODE:
        return path.is_dir()
    if mode == SYMLINK_MODE:
        return path.is_symlink() or path.exists()
    return path.is_file() and not path.is_symlink()


def list_tracked_missing(
    repo_root: Path, *, tracked_files: Iterable[str] | None = None
) -> list[str] | None:
    """Tracked paths (git index or simulated list) absent from the work tree
    or not of their tracked type (see worktree_matches_git_mode).

    None when no tracked list is available (filesystem-walk-all inventory).
    """
    root = repo_root.resolve()
    entries: dict[str, str | None]
    if tracked_files is not None:
        entries = {r.replace("\\", "/"): None for r in tracked_files}
    else:
        staged = _git_ls_files(root, ["--cached", "--stage"])
        if staged is None:
            return None
        entries = {}
        for line in staged:
            meta, _, path = line.partition("\t")
            fields = meta.split()
            if fields and path:
                entries[path] = fields[0]
    return sorted(
        rel for rel, mode in entries.items()
        if not set(rel.split("/")) & VCS_DIRS and not worktree_matches_git_mode(root / rel, mode)
    )


def list_repo_files(
    repo_root: Path, *, tracked_files: Iterable[str] | None = None
) -> tuple[list[Path], str]:
    """Inventory files subject to audit.

    Git mode: every tracked file (including under env/build/dist/venv and
    fixtures) plus untracked, non-ignored files outside EXCLUDED_DIRS.
    `tracked_files` simulates git mode for tests. Without a usable git work
    tree, fail closed and walk everything except VCS metadata. Tracked paths
    absent from disk or not regular files are not returned; see
    list_tracked_missing().
    """
    root = repo_root.resolve()
    if tracked_files is not None:
        tracked: list[str] | None = list(tracked_files)
        others: list[str] | None = [
            p.relative_to(root).as_posix() for p in _walk_files(root, EXCLUDED_DIRS)
        ]
        mode = "explicit-tracked-list"
    else:
        tracked = _git_ls_files(root, ["--cached"])
        others = _git_ls_files(root, ["--others", "--exclude-standard"]) if tracked is not None else None
        mode = "git-ls-files"
    if tracked is None or others is None:
        return _walk_files(root, FALLBACK_PRUNED_DIRS), "filesystem-walk-all"

    rels = {r.replace("\\", "/") for r in tracked}
    rels.update(r for r in others if not _has_excluded_part(r))
    files = [
        root / rel for rel in sorted(rels)
        if not set(rel.split("/")) & VCS_DIRS and (root / rel).is_file()
    ]
    return files, mode


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _extract_triggers(code_lines: list[tuple[int, str]]) -> set[str]:
    triggers: set[str] = set()
    in_on = False
    trigger_indent: int | None = None
    known = {
        "push",
        "pull_request",
        "pull_request_target",
        "workflow_dispatch",
        "schedule",
        "release",
        "workflow_call",
    }

    for _, raw in code_lines:
        if not raw.strip():
            continue
        indent = _indent_of(raw)
        stripped = raw.strip()

        if indent == 0:
            if in_on:
                break
            m = re.match(r"""^(?:"on"|'on'|on)\s*:\s*(.*)$""", stripped)
            if m:
                in_on = True
                rest = m.group(1).strip()
                if rest:
                    for word in re.findall(r"[A-Za-z_]+", rest):
                        if word in known:
                            triggers.add(word)
                    break
            continue

        if in_on:
            if trigger_indent is None:
                trigger_indent = indent
            if indent == trigger_indent:
                m_key = re.match(r"^([A-Za-z0-9_-]+)\s*:", stripped)
                m_item = re.match(r"^-\s*([A-Za-z0-9_-]+)\b", stripped)
                if m_key:
                    triggers.add(m_key.group(1))
                elif m_item:
                    triggers.add(m_item.group(1))
    return triggers


def _extract_jobs(code_lines: list[tuple[int, str]]) -> dict[str, dict[str, str]]:
    jobs: dict[str, dict[str, str]] = {}
    in_jobs = False
    job_indent: int | None = None
    prop_indent: int | None = None
    current_job: str | None = None
    collecting_prop: str | None = None

    for _, raw in code_lines:
        if not raw.strip():
            continue
        indent = _indent_of(raw)
        stripped = raw.strip()

        if indent == 0:
            if in_jobs:
                break
            if re.match(r"^jobs\s*:\s*$", stripped):
                in_jobs = True
            continue

        if not in_jobs:
            continue

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            m_job = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*$", stripped)
            if m_job:
                current_job = m_job.group(1)
                jobs[current_job] = {}
                prop_indent = None
                collecting_prop = None
            continue

        if current_job is None:
            continue

        if prop_indent is None and indent > job_indent:
            prop_indent = indent

        if prop_indent is not None and indent == prop_indent:
            collecting_prop = None
            m_prop = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", stripped)
            if m_prop:
                key, val = m_prop.group(1), m_prop.group(2).strip()
                if key in {"runs-on", "timeout-minutes", "permissions"}:
                    jobs[current_job][key] = val
                    if not val:
                        collecting_prop = key
        elif collecting_prop and prop_indent is not None and indent > prop_indent:
            item = stripped.lstrip("-").strip()
            existing = jobs[current_job].get(collecting_prop, "")
            jobs[current_job][collecting_prop] = f"{existing} {item}".strip()

    return jobs


def _audit_permissions(code_lines: list[tuple[int, str]], rel_path: str) -> list[str]:
    errors: list[str] = []
    found_permissions = False
    in_perm_block = False
    perm_indent = 0

    for lineno, raw in code_lines:
        if not raw.strip():
            continue
        indent = _indent_of(raw)
        stripped = raw.strip()

        if in_perm_block and indent <= perm_indent:
            in_perm_block = False

        m_perm = re.match(r"^permissions\s*:\s*(.*)$", stripped)
        if m_perm:
            found_permissions = True
            val = m_perm.group(1).strip().strip("\"'")
            if val.lower() == "write-all":
                errors.append(
                    f"{rel_path}:{lineno}: forbidden broad permission 'write-all'"
                )
            elif not val:
                in_perm_block = True
                perm_indent = indent
            continue

        if in_perm_block:
            m_scope = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*([A-Za-z0-9_-]+)", stripped)
            if m_scope:
                scope = m_scope.group(1).lower()
                level = m_scope.group(2).lower()
                if scope in FORBIDDEN_WRITE_PERMISSION_SCOPES and level == "write":
                    errors.append(
                        f"{rel_path}:{lineno}: forbidden write permission '{scope}: write' in CPU CI"
                    )

    if not found_permissions:
        errors.append(
            f"{rel_path}: missing explicit least-privilege 'permissions:' declaration"
        )
    return errors


def audit_workflow_file(workflow_path: Path, repo_root: Path) -> list[str]:
    """Validate a single GitHub Actions workflow file against CPU CI policies."""
    errors: list[str] = []
    rel_path = workflow_path.resolve().relative_to(repo_root.resolve()).as_posix()

    try:
        text = workflow_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel_path}: unable to read workflow as UTF-8: {exc}"]

    if not text.strip():
        return [f"{rel_path}: workflow file is empty"]

    raw_lines = text.splitlines()
    code_lines: list[tuple[int, str]] = []
    for lineno, line in enumerate(raw_lines, start=1):
        if line.startswith("\t") or re.match(r"^ +\t", line):
            errors.append(f"{rel_path}:{lineno}: tabs are invalid for YAML indentation")
        cleaned = _strip_yaml_comment(line)
        code_lines.append((lineno, cleaned))

    if _pyyaml is not None:
        try:
            parsed = _pyyaml.safe_load(text)
            if not isinstance(parsed, dict):
                errors.append(f"{rel_path}: YAML root must be a mapping")
        except Exception as exc:  # pragma: no cover - depends on optional PyYAML
            errors.append(f"{rel_path}: invalid YAML syntax: {exc}")

    triggers = _extract_triggers(code_lines)
    if not triggers:
        errors.append(f"{rel_path}: missing or unparseable top-level 'on:' trigger block")

    jobs = _extract_jobs(code_lines)
    if not jobs:
        errors.append(f"{rel_path}: missing or empty top-level 'jobs:' block")

    errors.extend(_audit_permissions(code_lines, rel_path))

    is_cpu_ci = workflow_path.name == "ci-cpu.yml"
    max_timeout = MAX_CPU_SMOKE_TIMEOUT_MINUTES if is_cpu_ci else MAX_CI_TIMEOUT_MINUTES

    for job_name, props in jobs.items():
        runs_on = props.get("runs-on", "").strip()
        if not runs_on:
            errors.append(f"{rel_path}: job '{job_name}' missing 'runs-on'")
        elif FORBIDDEN_RUNNER_RE.search(runs_on):
            errors.append(
                f"{rel_path}: job '{job_name}' uses forbidden GPU/self-hosted runner '{runs_on}'"
            )

        timeout_raw = props.get("timeout-minutes", "").strip().strip("\"'")
        if not timeout_raw:
            errors.append(
                f"{rel_path}: job '{job_name}' missing explicit 'timeout-minutes'"
            )
        else:
            try:
                timeout_val = int(timeout_raw)
                if timeout_val <= 0 or timeout_val > max_timeout:
                    errors.append(
                        f"{rel_path}: job '{job_name}' timeout-minutes={timeout_val} "
                        f"outside allowed range 1..{max_timeout}"
                    )
            except ValueError:
                errors.append(
                    f"{rel_path}: job '{job_name}' timeout-minutes='{timeout_raw}' is not an integer"
                )

    triggers_on_push_or_pr = bool(triggers & {"push", "pull_request", "pull_request_target"})

    for lineno, cleaned in code_lines:
        if not cleaned.strip():
            continue
        if SECRET_REF_RE.search(cleaned):
            errors.append(
                f"{rel_path}:{lineno}: secret reference is forbidden in CPU CI workflow"
            )
        if triggers_on_push_or_pr and FORBIDDEN_KAGGLE_RE.search(cleaned):
            errors.append(
                f"{rel_path}:{lineno}: Kaggle execution/credentials forbidden on push/pull_request"
            )
        if FORBIDDEN_PUBLISH_RE.search(cleaned):
            errors.append(
                f"{rel_path}:{lineno}: automated publishing command forbidden in CI"
            )

    errors.extend(scan_text_for_secrets(text, rel_path))
    return errors


def _decode_for_scan(raw: bytes) -> tuple[str, str]:
    """Decode bytes for scanning; credentials are ASCII, so binaries and
    non-UTF-8 files are scanned through a lossless latin-1 view."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    if b"\x00" not in raw[:4096]:
        try:
            return raw.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1"), "latin-1"


CIRCLECI_COMMAND = """mkdir -p /tmp/engmath-ci
timeout 14m bash -euo pipefail -c '
  python --version
  git rev-parse HEAD
  python -m pip install --no-cache-dir --require-hashes -r tests/ci/requirements.txt
  python -m pip freeze > /tmp/engmath-ci/pip-freeze.txt
  python tests/ci/ci_runner.py --mode all --report /tmp/engmath-ci/report.json --markdown-summary /tmp/engmath-ci/summary.md
  python scripts/kaggle_ops.py selftest
'
"""

CIRCLECI_EXPECTED_ENV = {
    "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
    "ENGMATH_CPU_ONLY": "1", "FORCE_CPU": "1", "PYTHONUTF8": "1",
    "PYTHONDONTWRITEBYTECODE": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
}


def audit_circleci_config(path: Path, root: Path) -> list[str]:
    """Allowlist the bootstrap pipeline exactly; this is not a security sandbox."""
    if not path.is_file():
        return [".circleci/config.yml missing"]
    if _pyyaml is None:
        return ["PyYAML is required for CircleCI policy audit"]
    class UniqueKeyLoader(_pyyaml.SafeLoader):
        pass

    def unique_mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if key in result:
                raise ValueError("duplicate YAML mapping key")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueKeyLoader.add_constructor(
        _pyyaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping
    )
    try:
        text = path.read_text(encoding="utf-8")
        cfg = _pyyaml.load(text, Loader=UniqueKeyLoader)
    except Exception as exc:
        return [f"CircleCI YAML invalid: {exc}"]
    if not isinstance(cfg, dict):
        return ["CircleCI YAML root must be a mapping"]
    expected = {
        "version": 2.1,
        "jobs": {"cpu-check": {
            "docker": [{"image": "cimg/python:3.11.14"}],
            "resource_class": "small",
            "environment": CIRCLECI_EXPECTED_ENV,
            "steps": [
                "checkout",
                {"run": {"name": "CPU audit and regression",
                         "no_output_timeout": "5m",
                         "command": CIRCLECI_COMMAND}},
                {"store_artifacts": {"path": "/tmp/engmath-ci", "destination": "engmath-ci"}},
            ],
        }},
        "workflows": {"cpu-ci": {"jobs": ["cpu-check"]}},
    }
    errors = []
    if cfg != expected:
        errors.append("CircleCI configuration differs from approved CPU bootstrap allowlist")
    if FORBIDDEN_KAGGLE_RE.search(text) or re.search(r"kaggle_ops\.py\s+(?!selftest\b)", text, re.I):
        errors.append("Kaggle remote execution/credentials forbidden")
    if FORBIDDEN_PUBLISH_RE.search(text) or SECRET_REF_RE.search(text):
        errors.append("Forbidden publishing or secret reference")
    errors.extend(scan_text_for_secrets(text, ".circleci/config.yml"))
    return errors


def audit_ci_policy(
    repo_root: Path,
    *,
    tracked_files: Iterable[str] | None = None,
    fixture_secret_allowlist: dict[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Run workflow policy audit and repository secret hygiene scan."""
    root = repo_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    allowlist = (
        SYNTHETIC_SECRET_FIXTURE_ALLOWLIST
        if fixture_secret_allowlist is None
        else fixture_secret_allowlist
    )
    for allowed_path in sorted(allowlist):
        if not allowed_path.startswith(FIXTURES_PREFIX):
            errors.append(
                f"{allowed_path}: synthetic secret allowlist entries must live under {FIXTURES_PREFIX}"
            )

    config = root / ".circleci" / "config.yml"
    workflows_dir = root / ".github" / "workflows"
    workflow_files = [config] if config.is_file() else []
    errors.extend(audit_circleci_config(config, root))
    if workflows_dir.is_dir() and any(p.suffix.lower() in {".yml", ".yaml"} for p in workflows_dir.iterdir()):
        errors.append("GitHub Actions workflow present; CircleCI is the sole CI provider")

    files, inventory_mode = list_repo_files(root, tracked_files=tracked_files)
    scanned_files = 0
    large_files: list[str] = []
    non_utf8_files: list[str] = []
    for fpath in files:
        rel_path = fpath.relative_to(root).as_posix()
        if fpath.name.lower() in FORBIDDEN_FILENAMES:
            errors.append(f"{rel_path}: forbidden credential file committed in repository")
            continue
        try:
            size = fpath.stat().st_size
            if size == 0:
                continue
            if size > MAX_SECRET_SCAN_HARD_LIMIT_BYTES:
                errors.append(
                    f"{rel_path}: {size} bytes exceeds secret-scan hard limit "
                    f"{MAX_SECRET_SCAN_HARD_LIMIT_BYTES}; large artifacts must not be versioned"
                )
                continue
            raw = fpath.read_bytes()
        except OSError as exc:
            errors.append(f"{rel_path}: unable to read file for secret scan: {exc.strerror}")
            continue
        if size > MAX_SECRET_SCAN_BYTES:
            large_files.append(rel_path)
        text, encoding = _decode_for_scan(raw)
        if encoding != "utf-8":
            non_utf8_files.append(rel_path)
        scanned_files += 1
        allowed = (
            allowlist.get(rel_path, frozenset())
            if rel_path.startswith(FIXTURES_PREFIX)
            else frozenset()
        )
        errors.extend(scan_text_for_secrets(text, rel_path, allowed_token_digests=allowed))

    # Staged/committed bytes of tracked files deleted from the work tree (or
    # replaced by a directory) are not scanned here; report them instead of
    # omitting them silently.
    tracked_missing = list_tracked_missing(root, tracked_files=tracked_files) or []
    if tracked_missing:
        warnings.append(
            f"{len(tracked_missing)} tracked path(s) absent from the work tree or not of "
            f"their tracked type were not scanned for secrets: {', '.join(tracked_missing[:20])}"
        )

    return {
        "ok": len(errors) == 0,
        "workflows_checked": len(workflow_files),
        "workflow_files": [
            wf.relative_to(root).as_posix() for wf in workflow_files
        ],
        "file_inventory": inventory_mode,
        "files_scanned_for_secrets": scanned_files,
        "large_files_scanned": large_files,
        "non_utf8_files_scanned": non_utf8_files,
        "tracked_missing_not_scanned": tracked_missing,
        "fixture_secret_allowlist_entries": len(allowlist),
        "errors": errors,
        "warnings": warnings,
    }
