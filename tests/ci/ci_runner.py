"""Unified CPU-only CI runner and check registry (Python + PyYAML).

Runs:
- Workflow policy & secret hygiene audit (`ci_audit_policy.py`)
- Offline Markdown link integrity audit (`ci_audit_links.py`)
- Basic scientific & provisional manifest audit (`ci_audit_manifests.py`)
- Existing unittest suites (legacy tests), new slice unittest suites when
  present (including hyphenated directories such as experiments/02-mlp/tests),
  and CI self-tests (`tests/ci/`).

Produces a verifiable JSON check report with SHA-256 digest and optional
Markdown summary for CircleCI artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_links import audit_markdown_links
from ci_audit_manifests import audit_manifests
from ci_audit_policy import audit_ci_policy, list_repo_files

REPORT_SCHEMA_VERSION = "ci-audit-report/0.1-provisional"
RAN_TESTS_RE = re.compile(r"Ran\s+(\d+)\s+test(?:s)?\s+in\b")

# Discovery convention (N2): a Python module whose name looks like a test
# (stem starts with "test" or has a "test"/"tests" token) must match
# TEST_MODULE_RE exactly and live in a directory covered by a test target.
TEST_MODULE_RE = re.compile(r"^test_[A-Za-z0-9_]+\.py$")

# R27-6: every discovered test module must contribute at least one passing
# unittest test. Modules legitimately without positive tests (e.g. an
# authorized load_tests hook or whole-module skip) are declared here with the
# reason, by repo-relative path, in a reviewed change. Currently empty.
TEST_MODULES_WITHOUT_POSITIVE_TESTS: dict[str, str] = {}

# Runs inside the test subprocess. It writes, per module, how many unittest
# tests were collected and how many passed, so an empty load_tests hook, a
# pytest-only module or a fully skipped module cannot hide behind a sibling
# module's positive tests. Tests are attributed to the module defining their
# TestCase class; this is accounting, not a sandbox against test code.
_UNITTEST_DRIVER = r"""
import collections, json, sys, unittest

summary_path, mode, start = sys.argv[1:4]
loader = unittest.TestLoader()
collected = collections.Counter()
load_problems = []
if mode == 'files':
    suite = unittest.TestSuite()
    for name in sys.argv[4:]:
        try:
            suite.addTests(loader.loadTestsFromName(name))
        except unittest.SkipTest as exc:  # discover reports this as ModuleSkipped
            load_problems.append(name + ': module skipped: ' + str(exc))
else:
    suite = loader.discover(start, pattern='test_*.py', top_level_dir=start)

def walk(node):
    for test in node:
        if isinstance(test, unittest.TestSuite):
            walk(test)
        elif type(test).__module__ == 'unittest.loader':
            load_problems.append(test.id())
        else:
            collected[type(test).__module__] += 1

walk(suite)

class Result(unittest.TextTestResult):
    positive = collections.Counter()

    def addSuccess(self, test):
        super().addSuccess(test)
        Result.positive[type(test).__module__] += 1

result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
with open(summary_path, 'w', encoding='utf-8') as fh:
    json.dump({'collected': collected, 'positive': Result.positive,
               'load_problems': load_problems}, fh)
sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 else 1)
"""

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


def _cpu_only_env(extra_pythonpath: list[Path]) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["FORCE_CPU"] = "1"
    env["ENGMATH_CPU_ONLY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"

    path_entries = [str(p.resolve()) for p in extra_pythonpath if p.exists()]
    existing = env.get("PYTHONPATH", "")
    if existing:
        path_entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(path_entries)
    return env


def _read_git_head_sha(repo_root: Path) -> str | None:
    """Read HEAD SHA via .git metadata without requiring git CLI."""
    dot_git = repo_root / ".git"
    git_dir: Path | None = None
    if dot_git.is_dir():
        git_dir = dot_git
    elif dot_git.is_file():
        try:
            content = dot_git.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                raw_dir = content.split(":", 1)[1].strip()
                git_dir = (repo_root / raw_dir).resolve()
        except OSError:
            return None
    if git_dir is None:
        return None

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head_text = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head_text.startswith("ref:"):
        return head_text if re.match(r"^[0-9a-fA-F]{7,40}$", head_text) else None

    ref_name = head_text.split(":", 1)[1].strip()
    ref_file = git_dir / ref_name
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()

    # Worktree common dir fallback for packed-refs / shared refs
    commondir_file = git_dir / "commondir"
    search_dirs = [git_dir]
    if commondir_file.is_file():
        common = (git_dir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
        search_dirs.append(common)

    for base in search_dirs:
        candidate = base / ref_name
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
        packed = base / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == ref_name:
                    return parts[0]
    return None


def _has_test_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.name.startswith("test_") and p.suffix == ".py"
    )


def _walk_test_dirs(base_dir: Path, *, skip_paths: set[Path]) -> list[Path]:
    found: list[Path] = []
    if not base_dir.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(base_dir):
        current = Path(dirpath).resolve()
        if current in skip_paths or any(sp in current.parents for sp in skip_paths):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_DIRS
            and d != "fixtures"
            and (current / d).resolve() not in skip_paths
        )
        if any(fn.startswith("test_") and fn.endswith(".py") for fn in filenames):
            found.append(current)
    return found


def discover_test_targets(repo_root: Path) -> list[dict[str, Any]]:
    """Discover legacy, slice, and CI self-test unittest targets."""
    root = repo_root.resolve()
    ci_dir = (root / "tests" / "ci").resolve()
    targets: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    # 1. Legacy tests: top-level tests/test_*.py (non-recursive so tests/ci isn't duplicated)
    tests_root = root / "tests"
    top_legacy_files = _has_test_files(tests_root)
    if top_legacy_files:
        targets.append(
            {
                "name": "unittest:legacy:tests-root",
                "category": "legacy_tests",
                "mode": "files",
                "directory": tests_root.resolve(),
                "files": top_legacy_files,
                "extra_pythonpath": [root, tests_root.resolve()],
            }
        )

    # 1b. Legacy root test_*.py if any exist directly in repo root
    root_test_files = _has_test_files(root)
    if root_test_files:
        targets.append(
            {
                "name": "unittest:legacy:repo-root",
                "category": "legacy_tests",
                "mode": "files",
                "directory": root,
                "files": root_test_files,
                "extra_pythonpath": [root],
            }
        )

    # 1c. Legacy tests under engmath/ or scripts/
    for legacy_parent in (root / "engmath", root / "scripts"):
        for tdir in _walk_test_dirs(legacy_parent, skip_paths={ci_dir}):
            if tdir in seen_dirs:
                continue
            seen_dirs.add(tdir)
            rel = tdir.relative_to(root).as_posix()
            targets.append(
                {
                    "name": f"unittest:legacy:{rel}",
                    "category": "legacy_tests",
                    "mode": "discover",
                    "directory": tdir,
                    "extra_pythonpath": [root, tdir],
                }
            )

    # 2. New slice tests under tests/<subdir>/ (excluding tests/ci/)
    if tests_root.is_dir():
        for child in sorted(tests_root.iterdir()):
            if not child.is_dir() or child.resolve() == ci_dir or child.name in EXCLUDED_DIRS:
                continue
            for tdir in _walk_test_dirs(child, skip_paths={ci_dir}):
                if tdir in seen_dirs:
                    continue
                seen_dirs.add(tdir)
                rel = tdir.relative_to(root).as_posix()
                targets.append(
                    {
                        "name": f"unittest:slice:{rel}",
                        "category": "slice_tests",
                        "mode": "discover",
                        "directory": tdir,
                        "extra_pythonpath": [root, tdir],
                    }
                )

    # 2b. Experiment slice tests (e.g., experiments/02-mlp/tests/)
    experiments_root = root / "experiments"
    if experiments_root.is_dir():
        for exp_dir in sorted(experiments_root.iterdir()):
            if not exp_dir.is_dir() or exp_dir.name in EXCLUDED_DIRS:
                continue
            exp_tests = exp_dir / "tests"
            extra_paths = [root, exp_dir.resolve()]
            if (exp_dir / "src").is_dir():
                extra_paths.append((exp_dir / "src").resolve())
            for tdir in _walk_test_dirs(exp_dir, skip_paths={ci_dir}):
                if tdir in seen_dirs:
                    continue
                seen_dirs.add(tdir)
                rel = tdir.relative_to(root).as_posix()
                targets.append(
                    {
                        "name": f"unittest:slice:{rel}",
                        "category": "slice_tests",
                        "mode": "discover",
                        "directory": tdir,
                        "extra_pythonpath": extra_paths + [tdir],
                    }
                )

    # 2c. Harness and infrastructure slice tests when present
    for slice_root in (root / "harness", root / "infrastructure"):
        for tdir in _walk_test_dirs(slice_root, skip_paths={ci_dir}):
            if tdir in seen_dirs:
                continue
            seen_dirs.add(tdir)
            rel = tdir.relative_to(root).as_posix()
            targets.append(
                {
                    "name": f"unittest:slice:{rel}",
                    "category": "slice_tests",
                    "mode": "discover",
                    "directory": tdir,
                    "extra_pythonpath": [root, tdir],
                }
            )

    # 3. CI self-tests in tests/ci/
    if _has_test_files(ci_dir):
        targets.append(
            {
                "name": "unittest:ci:tests/ci",
                "category": "ci_self_tests",
                "mode": "discover",
                "directory": ci_dir,
                "extra_pythonpath": [root, ci_dir],
            }
        )

    return targets


def _parse_tests_run(output: str) -> int:
    matches = RAN_TESTS_RE.findall(output)
    return sum(int(m) for m in matches)


def _looks_like_test_module(name: str) -> bool:
    if not name.lower().endswith(".py"):
        return False
    stem = name[:-3].casefold()
    tokens = [t for t in re.split(r"[^0-9a-z]+", stem) if t]
    return stem.startswith("test") or any(t in {"test", "tests"} for t in tokens)


def _target_test_files(target: dict[str, Any]) -> list[Path]:
    """Test modules a target is expected to load (unittest discover rules)."""
    if target["mode"] == "files":
        return [p.resolve() for p in target["files"]]
    found: list[Path] = []
    pending = [Path(target["directory"])]
    while pending:
        current = pending.pop()
        for child in sorted(current.iterdir()):
            if child.is_file() and TEST_MODULE_RE.match(child.name):
                found.append(child.resolve())
            elif (
                child.is_dir()
                and child.name not in EXCLUDED_DIRS
                and (child / "__init__.py").is_file()
            ):
                pending.append(child)
    return found


def _covered_test_files(targets: list[dict[str, Any]]) -> set[Path]:
    covered: set[Path] = set()
    for target in targets:
        covered.update(_target_test_files(target))
    return covered


def find_test_convention_violations(
    repo_root: Path, targets: list[dict[str, Any]]
) -> dict[str, list[str]]:
    """Return misnamed test-like modules and conforming but undiscovered tests."""
    root = repo_root.resolve()
    covered = _covered_test_files(targets)
    misnamed: list[str] = []
    undiscovered: list[str] = []
    files, _ = list_repo_files(root)
    for fpath in files:
        rel = fpath.relative_to(root).as_posix()
        if not _looks_like_test_module(fpath.name) or any(
            part in EXCLUDED_DIRS for part in rel.split("/")[:-1]
        ):
            continue
        if not TEST_MODULE_RE.match(fpath.name):
            misnamed.append(rel)
        elif fpath.resolve() not in covered:
            undiscovered.append(rel)
    return {"misnamed": sorted(misnamed), "undiscovered": sorted(undiscovered)}


def _run_test_target(target: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    start = time.monotonic()
    root = repo_root.resolve()
    env = _cpu_only_env(target["extra_pythonpath"])
    directory: Path = target["directory"]

    if target["mode"] == "files":
        driver_args = ["files", str(directory), *(p.stem for p in target["files"])]
    else:
        driver_args = ["discover", str(directory)]

    with tempfile.TemporaryDirectory(prefix="engmath-ci-") as tmp:
        summary_path = Path(tmp) / "module-summary.json"
        proc = subprocess.run(
            [sys.executable, "-c", _UNITTEST_DRIVER, str(summary_path), *driver_args],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        try:
            module_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            module_summary = None
    elapsed = round(time.monotonic() - start, 3)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    stderr = proc.stderr or ""
    summaries = list(re.finditer(r"(?m)^Ran (\d+) tests? in [^\r\n]+$", stderr))
    tests_run = int(summaries[-1].group(1)) if summaries else 0
    tail = stderr[summaries[-1].end():] if summaries else ""
    final = re.search(r"(?m)^(?:OK|FAILED)(?: \(([^\r\n]*)\))?\s*$", tail)
    summary = (final.group(1) or "") if final else ""

    def _count(label: str) -> int:
        m = re.search(rf"\b{label}=(\d+)\b", summary)
        return int(m.group(1)) if m else 0

    tests_skipped = _count("skipped")
    tests_expected_failures = _count("expected failures")
    tests_unexpected_successes = _count("unexpected successes")
    tests_executed = tests_run - tests_skipped
    # expectedFailure outcomes are executed but are not positive evidence (N1).
    tests_positive = tests_executed - tests_expected_failures

    errors: list[str] = []
    if proc.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-25:])
        errors.append(
            f"unittest target '{target['name']}' exited with code {proc.returncode}:\n{tail}"
        )
    elif not final or tests_positive <= 0:
        errors.append(
            f"unittest target '{target['name']}' has no positive (non-skipped, "
            f"non-expectedFailure) tests or lacks a final summary"
        )

    modules: dict[str, dict[str, int]] = {}
    if module_summary is None:
        errors.append(
            f"unittest target '{target['name']}' wrote no per-module summary "
            f"(process crashed or exited before reporting)"
        )
    else:
        for path in _target_test_files(target):
            rel = path.relative_to(root).as_posix()
            name = ".".join(path.relative_to(directory.resolve()).with_suffix("").parts)
            counts = {
                "collected": int(module_summary["collected"].get(name, 0)),
                "positive": int(module_summary["positive"].get(name, 0)),
            }
            modules[rel] = counts
            if counts["positive"] == 0 and rel not in TEST_MODULES_WITHOUT_POSITIVE_TESTS:
                errors.append(
                    f"test module '{rel}' collected {counts['collected']} unittest test(s) "
                    f"and none passed (empty load_tests, non-unittest tests, or all "
                    f"skipped/expectedFailure); declare it in "
                    f"TEST_MODULES_WITHOUT_POSITIVE_TESTS if intended"
                )
    ok = proc.returncode == 0 and final is not None and tests_positive > 0 and not errors

    return {
        "name": target["name"],
        "category": target["category"],
        "status": "PASS" if ok else "FAIL",
        "duration_seconds": elapsed,
        "details": {
            "directory": directory.relative_to(root).as_posix()
            if directory != root
            else ".",
            "exit_code": proc.returncode,
            "tests_run": tests_run,
            "tests_skipped": tests_skipped,
            "tests_executed": tests_executed,
            "tests_expected_failures": tests_expected_failures,
            "tests_unexpected_successes": tests_unexpected_successes,
            "tests_positive": tests_positive,
            "modules": modules,
            "load_problems": (module_summary or {}).get("load_problems", []),
        },
        "errors": errors,
    }


def run_ci(
    repo_root: Path,
    *,
    mode: str = "all",
    allow_zero_tests: bool = False,
    local_diagnostic: bool = False,
) -> dict[str, Any]:
    """Execute requested CI checks and return structured report dictionary.

    By default the manifest audit requires the audited paths to match the git
    HEAD snapshot. ``local_diagnostic`` reports dirty/untracked paths as
    warnings instead; such a report never claims snapshot verification.
    """
    root = repo_root.resolve()
    checks: list[dict[str, Any]] = []
    evidence_mode = "local-diagnostic" if local_diagnostic else "git-snapshot"

    def manifests_audit(path: Path) -> dict[str, Any]:
        return audit_manifests(path, require_git_snapshot=not local_diagnostic)

    if mode in {"all", "audit"}:
        for check_name, fn in (
            ("audit:workflow-and-security-policy", audit_ci_policy),
            ("audit:markdown-links", audit_markdown_links),
            ("audit:manifests-scientific", manifests_audit),
        ):
            t0 = time.monotonic()
            res = fn(root)
            elapsed = round(time.monotonic() - t0, 3)
            checks.append(
                {
                    "name": check_name,
                    "category": "scientific_audit",
                    "status": "PASS" if res["ok"] else "FAIL",
                    "duration_seconds": elapsed,
                    "details": {k: v for k, v in res.items() if k not in {"ok", "errors"}},
                    "errors": list(res.get("errors", [])),
                }
            )

    if mode in {"all", "tests"}:
        targets = discover_test_targets(root)
        violations = find_test_convention_violations(root, targets)
        if violations["misnamed"] or violations["undiscovered"]:
            convention_errors = []
            if violations["misnamed"]:
                convention_errors.append(
                    "Test-like modules must be named test_<identifier>.py: "
                    + ", ".join(violations["misnamed"])
                )
            if violations["undiscovered"]:
                convention_errors.append(
                    "Test modules outside discovered test directories are never run: "
                    + ", ".join(violations["undiscovered"])
                )
            checks.append({"name": "unittest:filename-convention", "category": "test_guard",
                           "status": "FAIL", "duration_seconds": 0.0,
                           "details": violations,
                           "errors": convention_errors})
        total_tests_run = 0
        for target in targets:
            check_res = _run_test_target(target, root)
            total_tests_run += int(check_res["details"].get("tests_positive", 0))
            checks.append(check_res)

        if not targets or (total_tests_run == 0 and not allow_zero_tests):
            checks.append(
                {
                    "name": "unittest:discovery-non-empty",
                    "category": "test_guard",
                    "status": "FAIL" if not allow_zero_tests else "PASS",
                    "duration_seconds": 0.0,
                    "details": {
                        "targets_discovered": len(targets),
                        "total_tests_run": total_tests_run,
                    },
                    "errors": (
                        ["No unit tests were discovered or executed."]
                        if not allow_zero_tests
                        else []
                    ),
                }
            )

    overall_ok = all(c["status"] == "PASS" for c in checks) and len(checks) > 0
    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "provisional": True,
        "mode": mode,
        "evidence_mode": evidence_mode,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head_sha": _read_git_head_sha(root),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "engmath_cpu_only": os.environ.get("ENGMATH_CPU_ONLY"),
            "test_subprocess_cpu_guards": {"CUDA_VISIBLE_DEVICES": "", "ENGMATH_CPU_ONLY": "1"},
        },
        "overall_status": "PASS" if overall_ok else "FAIL",
        "checks": checks,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["report_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise GitHub-flavored Markdown table for CI step summaries."""
    lines = [
        f"## EngMath CPU CI Summary (`mode={report['mode']}`)",
        "",
        f"- **Overall Status**: `{report['overall_status']}`",
        f"- **Git HEAD SHA**: `{report.get('git_head_sha') or 'unknown'}`",
        f"- **Evidence mode**: `{report.get('evidence_mode', 'unknown')}`"
        + (
            " (work tree bytes; not a git snapshot verification)"
            if report.get("evidence_mode") == "local-diagnostic"
            else ""
        ),
        f"- **Python**: `{report['environment']['python_version']}` (CPU-only)",
        f"- **Report SHA-256**: `{report['report_sha256']}`",
        "",
        "| Check | Category | Status | Duration (s) | Errors |",
        "|---|---|---|---:|---:|",
    ]
    for chk in report["checks"]:
        lines.append(
            f"| `{chk['name']}` | `{chk['category']}` | **{chk['status']}** | "
            f"{chk['duration_seconds']:.3f} | {len(chk['errors'])} |"
        )
    failing = [chk for chk in report["checks"] if chk["status"] != "PASS"]
    if failing:
        lines.extend(["", "### Failures", ""])
        for chk in failing:
            lines.append(f"- **{chk['name']}**:")
            for err in chk["errors"][:10]:
                first_line = err.splitlines()[0] if err else "unknown error"
                lines.append(f"  - `{first_line}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EngMath CPU-only CI checks and basic scientific audits."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "audit", "tests"),
        default="all",
        help="Check subset to run.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output path for JSON check report.",
    )
    parser.add_argument(
        "--markdown-summary",
        type=Path,
        default=None,
        help="Optional Markdown summary file to append (e.g. CircleCI artifact directory).",
    )
    parser.add_argument(
        "--allow-zero-tests",
        action="store_true",
        help="Allow zero discovered unit tests without failing.",
    )
    parser.add_argument(
        "--local-diagnostic",
        action="store_true",
        help=(
            "Audit work tree bytes and report dirty/untracked manifest paths as "
            "warnings instead of failing; the report then makes no git snapshot claim."
        ),
    )
    args = parser.parse_args(argv)

    report = run_ci(
        args.repo_root,
        mode=args.mode,
        allow_zero_tests=args.allow_zero_tests,
        local_diagnostic=args.local_diagnostic,
    )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    md_summary = format_markdown_summary(report)
    if args.markdown_summary is not None:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown_summary.open("a", encoding="utf-8") as fh:
            fh.write(md_summary + "\n")

    print(md_summary)
    for chk in report["checks"]:
        if chk["status"] != "PASS":
            print(f"\n=== FAILURE DETAILS: {chk['name']} ===", file=sys.stderr)
            for err in chk["errors"]:
                print(err, file=sys.stderr)

    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
