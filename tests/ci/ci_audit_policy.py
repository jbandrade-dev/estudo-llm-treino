"""CI workflow policy and secret hygiene audits (Python + PyYAML, CPU-only).

Enforces Issue #4 and docs/COMPUTE_BUDGET.md / AGENTS.md guardrails:
- No secrets referenced in CPU CI workflows.
- No Kaggle job execution or Kaggle credentials on push/pull_request.
- CPU-only runners (no GPU or self-hosted GPU runners).
- Bounded timeout-minutes and least-privilege permissions.
- No automated package/model publishing commands in CI.
- High-precision repository scan for accidentally committed credentials.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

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

MAX_SECRET_SCAN_BYTES = 2 * 1024 * 1024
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

KNOWN_EXAMPLE_TOKENS = frozenset({"AKIAIOSFODNN7EXAMPLE"})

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


def scan_text_for_secrets(text: str, rel_path: str) -> list[str]:
    """Return high-confidence secret findings for text content."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in HIGH_CONFIDENCE_SECRET_PATTERNS:
            for match in pattern.finditer(line):
                token = match.group(0)
                if label != "private_key_block" and _looks_like_placeholder(token):
                    continue
                findings.append(
                    f"{rel_path}:{lineno}: potential hardcoded secret ({label})"
                )
    return findings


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


def _iter_repo_files(repo_root: Path) -> list[Path]:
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
            files.append(current / fname)
    return files


CIRCLECI_COMMAND = """mkdir -p /tmp/engmath-ci
timeout 14m bash -euo pipefail -c '
  python --version
  git rev-parse HEAD
  python -m pip install --no-cache-dir -r tests/ci/requirements.txt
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


def audit_ci_policy(repo_root: Path) -> dict[str, Any]:
    """Run workflow policy audit and repository secret hygiene scan."""
    root = repo_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    config = root / ".circleci" / "config.yml"
    workflows_dir = root / ".github" / "workflows"
    workflow_files = [config] if config.is_file() else []
    errors.extend(audit_circleci_config(config, root))
    if workflows_dir.is_dir() and any(p.suffix.lower() in {".yml", ".yaml"} for p in workflows_dir.iterdir()):
        errors.append("GitHub Actions workflow present; CircleCI is the sole CI provider")

    scanned_files = 0
    for fpath in _iter_repo_files(root):
        rel_path = fpath.relative_to(root).as_posix()
        if fpath.name.lower() in FORBIDDEN_FILENAMES:
            errors.append(f"{rel_path}: forbidden credential file committed in repository")
            continue
        try:
            size = fpath.stat().st_size
            if size == 0 or size > MAX_SECRET_SCAN_BYTES:
                continue
            raw = fpath.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        scanned_files += 1
        errors.extend(scan_text_for_secrets(text, rel_path))

    return {
        "ok": len(errors) == 0,
        "workflows_checked": len(workflow_files),
        "workflow_files": [
            wf.relative_to(root).as_posix() for wf in workflow_files
        ],
        "files_scanned_for_secrets": scanned_files,
        "errors": errors,
        "warnings": warnings,
    }
