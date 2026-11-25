"""Basic scientific & manifest auditor (provisional v0.1, stdlib-only).

Per docs/CONVENTIONS.md, manifest checks here are explicitly marked provisional
until canonical schemas are introduced by issues #3 (harness) and #5 (data).

Checks performed:
- Strict RFC 8259 JSON syntax (rejects NaN, Infinity, -Infinity).
- Canonical vocabularies from docs/CONVENTIONS.md when keys are present.
- Scientific integrity guardrails (no holdout training, no gold mutation,
  no unauthorized automated fabrication).
- Hash formatting and local artifact SHA-256 verification when files exist.
- Rejection of path traversal / absolute local paths and leaked secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_policy import scan_text_for_secrets

PROVISIONAL_SCHEMA_TAG = "engmath-ci-manifest-audit/0.1-provisional"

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

CANONICAL_VOCABULARIES: dict[str, frozenset[str]] = {
    "issue_state": frozenset(
        {"BACKLOG", "READY", "CLAIMED", "RUNNING", "REVIEW", "DONE", "BLOCKED"}
    ),
    "run_state": frozenset(
        {"PLANNED", "RUNNING", "COMPLETED", "FAILED", "BLOCKED", "INVALIDATED"}
    ),
    "review_verdict": frozenset(
        {"PASS", "NEEDS_CHANGES", "BLOCKED", "INVALIDATED", "INCONCLUSIVO"}
    ),
    "adr_state": frozenset(
        {"PROPOSTO", "ACEITO", "VALIDADO", "SUPERADO", "REJEITADO"}
    ),
    "promotion": frozenset({"GO", "NO-GO", "INCONCLUSIVO"}),
}

SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{64}$")
GENERIC_HASH_RE = re.compile(r"^(?:(?:sha256|sha1|md5):)?[0-9a-fA-F]{7,64}$")
WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]|^\\\\")

PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "todo",
        "tbd",
        "placeholder",
        "fake",
        "xxx",
        "changeme",
        "none",
        "null",
        "n/a",
    }
)

HASH_MAP_KEYS = frozenset(
    {"hashes", "dataset_hashes", "artifact_hashes", "file_hashes"}
)
HASH_SCALAR_KEYS = frozenset({"commit", "base_sha", "git_sha", "config_hash"})


def _reject_non_standard_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {value}")


def load_strict_json(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_non_standard_constant)


def compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_sha256_prefix(value: str) -> str:
    return value[7:] if value.lower().startswith("sha256:") else value


def _is_unsafe_path_string(raw_path: str) -> bool:
    if not raw_path or raw_path.startswith("/") or WINDOWS_ABS_RE.match(raw_path):
        return True
    parts = Path(raw_path.replace("\\", "/")).parts
    return ".." in parts


def _validate_hash_value(
    value: Any, *, field_path: str, strict_sha256: bool, rel_file: str, errors: list[str]
) -> None:
    if not isinstance(value, str):
        errors.append(f"{rel_file}: '{field_path}' must be a hex digest string")
        return
    stripped = value.strip()
    if stripped.lower() in PLACEHOLDER_VALUES:
        errors.append(
            f"{rel_file}: '{field_path}' contains forbidden placeholder value '{value}'"
        )
        return
    pattern = SHA256_RE if strict_sha256 else GENERIC_HASH_RE
    if not pattern.match(stripped):
        expected = "64-char SHA-256 hex" if strict_sha256 else "7-64 char hex digest"
        errors.append(
            f"{rel_file}: '{field_path}' has invalid hash format '{value}' (expected {expected})"
        )


def _validate_artifact_entry(
    entry: dict[str, Any],
    *,
    field_path: str,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
) -> None:
    raw_path = entry.get("path")
    raw_sha = entry.get("sha256")
    if not isinstance(raw_path, str) or not raw_path.strip():
        errors.append(f"{rel_file}: '{field_path}.path' must be a non-empty relative path")
        return

    if _is_unsafe_path_string(raw_path):
        errors.append(
            f"{rel_file}: '{field_path}.path' must be a repo-relative path without '..' or absolute prefix: '{raw_path}'"
        )
        return

    _validate_hash_value(
        raw_sha,
        field_path=f"{field_path}.sha256",
        strict_sha256=True,
        rel_file=rel_file,
        errors=errors,
    )
    if not isinstance(raw_sha, str) or not SHA256_RE.match(raw_sha.strip()):
        return

    candidate = (repo_root / raw_path.replace("\\", "/")).resolve()
    try:
        candidate.relative_to(repo_root.resolve())
    except ValueError:
        errors.append(
            f"{rel_file}: '{field_path}.path' escapes repository root: '{raw_path}'"
        )
        return

    is_external = bool(entry.get("external")) or str(
        entry.get("storage", "")
    ).lower() in {"private", "external", "remote"}
    must_exist = bool(entry.get("must_exist_in_git"))

    if candidate.is_file():
        actual = compute_file_sha256(candidate)
        expected = _strip_sha256_prefix(raw_sha.strip()).lower()
        if actual.lower() != expected:
            errors.append(
                f"{rel_file}: '{field_path}' SHA-256 mismatch for '{raw_path}': "
                f"expected {expected}, observed {actual}"
            )
    elif must_exist and not is_external:
        errors.append(
            f"{rel_file}: '{field_path}' references missing required file '{raw_path}'"
        )


def _walk_manifest_node(
    node: Any,
    *,
    field_path: str,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
) -> None:
    if isinstance(node, dict):
        if "path" in node and "sha256" in node:
            _validate_artifact_entry(
                node,
                field_path=field_path or "<root>",
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
            )

        for key, value in node.items():
            sub_path = f"{field_path}.{key}" if field_path else str(key)
            key_lower = str(key).lower()

            if key in CANONICAL_VOCABULARIES:
                if not isinstance(value, str) or value not in CANONICAL_VOCABULARIES[key]:
                    allowed = sorted(CANONICAL_VOCABULARIES[key])
                    errors.append(
                        f"{rel_file}: '{sub_path}'='{value}' not in canonical vocabulary {allowed}"
                    )

            if key_lower == "trained_on_holdout" and value is True:
                errors.append(
                    f"{rel_file}: scientific violation: '{sub_path}' cannot be true"
                )
            if key_lower == "gold_modified" and value is True:
                errors.append(
                    f"{rel_file}: scientific violation: '{sub_path}' cannot be true"
                )
            if (
                key_lower in {"fabrication_authorized", "auto_fabrication_authorized"}
                and value is True
            ):
                errors.append(
                    f"{rel_file}: governance violation: '{sub_path}' cannot be true without external authorization"
                )

            if key_lower == "sha256" or key_lower.endswith("_sha256"):
                if not ("path" in node and key_lower == "sha256"):
                    _validate_hash_value(
                        value,
                        field_path=sub_path,
                        strict_sha256=True,
                        rel_file=rel_file,
                        errors=errors,
                    )
            elif key_lower in HASH_SCALAR_KEYS or key_lower.endswith("_hash"):
                _validate_hash_value(
                    value,
                    field_path=sub_path,
                    strict_sha256=False,
                    rel_file=rel_file,
                    errors=errors,
                )
            elif key_lower in HASH_MAP_KEYS and isinstance(value, dict):
                for item_k, item_v in value.items():
                    item_path = f"{sub_path}.{item_k}"
                    if isinstance(item_v, str):
                        _validate_hash_value(
                            item_v,
                            field_path=item_path,
                            strict_sha256=False,
                            rel_file=rel_file,
                            errors=errors,
                        )
                    elif isinstance(item_v, dict):
                        _walk_manifest_node(
                            item_v,
                            field_path=item_path,
                            rel_file=rel_file,
                            repo_root=repo_root,
                            errors=errors,
                        )
                continue

            _walk_manifest_node(
                value,
                field_path=sub_path,
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
            )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _walk_manifest_node(
                item,
                field_path=f"{field_path}[{idx}]",
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
            )


def validate_manifest_file(manifest_path: Path, repo_root: Path) -> list[str]:
    """Validate a single JSON manifest file."""
    root = repo_root.resolve()
    try:
        rel_file = manifest_path.resolve().relative_to(root).as_posix()
    except ValueError:
        rel_file = manifest_path.name

    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel_file}: unable to read JSON manifest as UTF-8: {exc}"]

    errors = scan_text_for_secrets(text, rel_file)

    try:
        data = load_strict_json(text)
    except ValueError as exc:
        errors.append(f"{rel_file}: invalid strict JSON: {exc}")
        return errors

    if not isinstance(data, dict):
        errors.append(f"{rel_file}: manifest root must be a JSON object")
        return errors
    if not data:
        errors.append(f"{rel_file}: manifest object is empty")
        return errors

    _walk_manifest_node(
        data,
        field_path="",
        rel_file=rel_file,
        repo_root=root,
        errors=errors,
    )
    return errors


def _validate_strict_json_file(json_path: Path, repo_root: Path) -> list[str]:
    root = repo_root.resolve()
    rel_file = json_path.resolve().relative_to(root).as_posix()
    try:
        text = json_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel_file}: unable to read JSON file as UTF-8: {exc}"]

    errors = scan_text_for_secrets(text, rel_file)
    try:
        load_strict_json(text)
    except ValueError as exc:
        errors.append(f"{rel_file}: invalid strict JSON: {exc}")
    return errors


def _validate_strict_jsonl_file(jsonl_path: Path, repo_root: Path) -> list[str]:
    root = repo_root.resolve()
    rel_file = jsonl_path.resolve().relative_to(root).as_posix()
    try:
        text = jsonl_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel_file}: unable to read JSONL file as UTF-8: {exc}"]

    errors = scan_text_for_secrets(text, rel_file)
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            load_strict_json(line)
        except ValueError as exc:
            errors.append(f"{rel_file}:{lineno}: invalid strict JSONL line: {exc}")
    return errors


def _is_manifest_candidate(rel_posix: str, name_lower: str) -> bool:
    if "manifest" in name_lower and name_lower.endswith(".json"):
        return True
    parts = Path(rel_posix).parts
    if "manifests" in parts and name_lower.endswith(".json"):
        return True
    return False


def _is_tracked_json_candidate(rel_posix: str, name_lower: str) -> bool:
    parts = Path(rel_posix).parts
    if not parts:
        return False
    if name_lower.endswith(".json"):
        if parts[0] == "reports":
            return True
        if parts[0] == "harness" and "schemas" in parts:
            return True
        if parts[0] == "experiments" and (
            "configs" in parts or "manifests" in parts or "results" in parts
        ):
            return True
    return False


def _is_tracked_jsonl_candidate(rel_posix: str, name_lower: str) -> bool:
    parts = Path(rel_posix).parts
    if not parts or not name_lower.endswith(".jsonl"):
        return False
    if parts[0] == "reports":
        return True
    if parts[0] == "experiments" and "manifests" in parts:
        return True
    return False


def audit_manifests(repo_root: Path) -> dict[str, Any]:
    """Run provisional scientific & manifest audit across the repository."""
    root = repo_root.resolve()
    fixtures_dir = (root / "tests" / "ci" / "fixtures").resolve()

    manifest_files: list[Path] = []
    json_files: list[Path] = []
    jsonl_files: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")
        )
        current = Path(dirpath).resolve()
        if current == fixtures_dir or fixtures_dir in current.parents:
            continue
        for fname in sorted(filenames):
            fpath = current / fname
            rel_posix = fpath.relative_to(root).as_posix()
            name_lower = fname.lower()
            if _is_manifest_candidate(rel_posix, name_lower):
                manifest_files.append(fpath)
            elif _is_tracked_json_candidate(rel_posix, name_lower):
                json_files.append(fpath)
            elif _is_tracked_jsonl_candidate(rel_posix, name_lower):
                jsonl_files.append(fpath)

    errors: list[str] = []
    for mf in manifest_files:
        errors.extend(validate_manifest_file(mf, root))
    for jf in json_files:
        errors.extend(_validate_strict_json_file(jf, root))
    for jlf in jsonl_files:
        errors.extend(_validate_strict_jsonl_file(jlf, root))

    return {
        "ok": len(errors) == 0,
        "provisional": True,
        "provisional_schema": PROVISIONAL_SCHEMA_TAG,
        "manifests_checked": len(manifest_files),
        "manifest_files": [p.relative_to(root).as_posix() for p in manifest_files],
        "json_files_checked": len(json_files),
        "jsonl_files_checked": len(jsonl_files),
        "errors": errors,
    }
