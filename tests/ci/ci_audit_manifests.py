"""Basic scientific & manifest auditor (provisional v0.2, stdlib-only).

Per docs/CONVENTIONS.md, manifest checks here are explicitly marked provisional
until canonical schemas are introduced by issues #3 (harness) and #5 (data).
A PASS is a diagnostic, not a certification of manifest integrity (REV04 R2
condition, recorded in DECISOES.md).

Checks performed:
- Strict RFC 8259 JSON syntax (rejects NaN, Infinity, -Infinity and duplicate
  object keys at any depth).
- Classification of each manifest candidate: a JSON Schema definition must be
  named ``*.schema.json`` and declare a json-schema.org meta-schema; it is
  audited schema-aware. Everything else is an instance (provisional,
  canonical-claimed or unclassified) audited with the guardrails below.
- Canonical vocabularies from docs/CONVENTIONS.md when keys are present;
  case/separator aliases of guarded keys are rejected.
- Scientific integrity guardrails (flags must be JSON booleans; no holdout
  training, no gold mutation, no unauthorized automated fabrication).
- Full SHA-256 / git object id formats (including camelCase/separator
  spellings of ``*_hash``/``*_sha256``); local artifact SHA-256 verification;
  non-external artifacts must exist locally and be in the audited file
  inventory with exact case; `artifacts` entries and `path` objects carrying
  any digest key (including ``*_hash``) must use `path` + `sha256`.
- Git evidence (R27-1/R27-3/R27-R2-01/02): tracked artifacts are also
  verified against their staged blob bytes; ``must_exist_in_git: true``
  requires a git index entry whose blob matches. Bytes are always read from
  the work tree. In git-snapshot mode ``snapshot_verified`` proves, without
  ``git diff``, that every audited path and every manifest/JSON candidate
  of HEAD and the index is a regular file whose raw work tree bytes equal
  its HEAD blob, with an equal index entry and no hiding index flag; any
  other state fails. An artifact declared external and absent from disk is
  truly external only if HEAD, the index and conflicts hold nothing at its
  path; otherwise those git paths join the proof (R27-R3-01).
  local-diagnostic never claims a snapshot. Tracked
  candidates absent from disk or replaced by a directory always fail.
- Rejection of path traversal / absolute local paths, artifact path
  components ending in '.' or ' ' (Windows aliases, R27-R4-01) and leaked
  secrets.
- Rejection of unsupported manifest formats (YAML, TOML, JSON5, JSONC).
- Listed negative fixtures must still fail; manifests under tests/**/fixtures
  are reported as test inputs, never as evidence (but are fully audited).
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_policy import (
    REGULAR_BLOB_MODES,
    list_repo_files,
    list_tracked_missing,
    read_git_blob,
    read_git_snapshot_state,
    scan_text_for_secrets,
)

PROVISIONAL_SCHEMA_TAG = "engmath-ci-manifest-audit/0.2-provisional"
AUDIT_NOTICE = (
    "Provisional diagnostic audit; a PASS does not certify manifest integrity "
    "and must not gate real manifests before #27 closes with independent review."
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
GIT_OBJECT_ID_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]|^\\\\")
JSON_SCHEMA_META_RE = re.compile(
    r"^https?://json-schema\.org/(?:draft-0[4-7]/schema|draft/20(?:19-09|20-12)/schema)#?$"
)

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

SCIENTIFIC_FLAG_KEYS = frozenset({"trained_on_holdout", "gold_modified"})
GOVERNANCE_FLAG_KEYS = frozenset({"fabrication_authorized", "auto_fabrication_authorized"})
FLAG_KEYS = SCIENTIFIC_FLAG_KEYS | GOVERNANCE_FLAG_KEYS

HASH_MAP_KEYS = frozenset(
    {"hashes", "dataset_hashes", "artifact_hashes", "file_hashes"}
)
GIT_SHA_KEYS = frozenset({"commit", "base_sha", "git_sha"})
ARTIFACT_KEYS = frozenset({"path", "sha256", "external", "storage", "must_exist_in_git"})
# Values must be a list/object of artifact entries (each with path + sha256).
ARTIFACT_LIST_KEYS = frozenset({"artifacts"})
EXTERNAL_STORAGE = frozenset({"private", "external", "remote"})
# Compacted digest-like keys that, next to 'path', claim file integrity but
# would not be verified unless spelled 'sha256' (keys ending in sha256 and
# every generic digest suffix key, e.g. datasetHash, too: R27-R2-03).
DIGEST_KEY_COMPACTS = frozenset(
    {"hash", "digest", "checksum", "sha", "sha1", "md5", "sha512", "sha256sum",
     "contenthash", "filehash"}
)

GLOBAL_GUARDED_KEYS = (
    frozenset(CANONICAL_VOCABULARIES)
    | FLAG_KEYS
    | HASH_MAP_KEYS
    | GIT_SHA_KEYS
    | ARTIFACT_LIST_KEYS
    | {"config_hash", "provisional", "schema_version"}
)

MANIFEST_JSON_SUFFIX = ".json"
MANIFEST_JSONL_SUFFIX = ".jsonl"
UNSUPPORTED_MANIFEST_SUFFIXES = (".yaml", ".yml", ".toml", ".json5", ".jsonc")

# Intentionally invalid fixtures: their errors are not reported, but each one
# present must still FAIL at audit time; every other fixture is audited like
# any repository file.
NEGATIVE_MANIFEST_FIXTURES = frozenset(
    {"tests/ci/fixtures/invalid_run_manifest.provisional.json"}
)

ROLE_TEST_INPUT = "test-input"
ROLE_EVIDENCE_CANDIDATE = "evidence-candidate"
TEST_DIR_NAMES = frozenset({"tests", "test"})

# JSON Schema keywords (drafts 04..2020-12) by how their values are audited.
SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
SCHEMA_SINGLE_KEYWORDS = frozenset(
    {
        "additionalProperties", "unevaluatedProperties", "additionalItems",
        "unevaluatedItems", "contains", "propertyNames", "not", "if", "then",
        "else", "contentSchema", "items",
    }
)
SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
# Subschemas that constrain (or offer alternatives for) the same instance as
# their parent: a flag property's context carries into them, so a branch that
# allows true or a non-boolean fails. `not` (inverted polarity) and `if` (a
# condition, not an assertion) do not carry it, to avoid false positives such
# as {"not": {"const": true}}; a flag allowed only through `not`/`$ref` is not
# judged (documented false negative).
SCHEMA_SAME_INSTANCE_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "then", "else"})
SCHEMA_DATA_KEYWORDS = frozenset({"default", "const", "enum", "examples"})
SCHEMA_ANNOTATION_KEYWORDS = frozenset(
    {
        "$schema", "$id", "id", "$ref", "$anchor", "$dynamicRef", "$dynamicAnchor",
        "$recursiveRef", "$recursiveAnchor", "$vocabulary", "$comment", "title",
        "description", "deprecated", "readOnly", "writeOnly", "type", "required",
        "minProperties", "maxProperties", "dependentRequired", "minItems",
        "maxItems", "uniqueItems", "minContains", "maxContains", "format",
        "pattern", "minLength", "maxLength", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "contentEncoding",
        "contentMediaType",
    }
)


def _compact_key(key: str) -> str:
    return re.sub(r"[^0-9a-z]", "", unicodedata.normalize("NFKC", key).casefold())


def _snake_key(key: str) -> str:
    """snake_case view of a key: datasetHash, Dataset-Hash -> dataset_hash."""
    text = unicodedata.normalize("NFKC", key)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", text)
    return re.sub(r"[^0-9a-z]+", "_", text.casefold()).strip("_")


def _is_digest_suffix_key(key: str) -> bool:
    """Generic digest fields: ``sha256``, ``*_sha256`` and ``*_hash`` in any
    case/separator spelling. Hash maps (``*_hashes``) are only the listed keys."""
    snake = _snake_key(key)
    return snake == "sha256" or snake.endswith(("_sha256", "_hash"))


_GLOBAL_COMPACT = {_compact_key(k): k for k in GLOBAL_GUARDED_KEYS}
_ARTIFACT_COMPACT = {_compact_key(k): k for k in ARTIFACT_KEYS}


def _reject_non_standard_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key not allowed: {key!r}")
        result[key] = value
    return result


def load_strict_json(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN/Infinity and duplicate object keys."""
    try:
        return json.loads(
            text,
            parse_constant=_reject_non_standard_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc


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
    if ":" in raw_path or "\x00" in raw_path:
        return True
    parts = Path(raw_path.replace("\\", "/")).parts
    return ".." in parts


def _ambiguous_path_components(raw_path: str) -> list[str]:
    """Raw components (split on '/' and '\\') ending in an ASCII dot or space.

    Windows drops those trailing characters when resolving, so
    ``payload.bin.``, ``payload.bin `` and ``payload./part.bin`` read
    ``payload.bin``/``payload/part.bin`` there, while git and Linux keep them
    as other names (R27-R4-01). Same rule as the #3 PATH_ALIASES_PATTERN,
    except that a bare ``.`` (current directory, identical everywhere) stays
    accepted and ``..`` is rejected by _is_unsafe_path_string. Paths are
    rejected, never stripped.
    """
    return [
        part for part in re.split(r"[\\/]", raw_path)
        if part not in ("", ".", "..") and part.endswith((".", " "))
    ]


def _is_artifact_like(node: dict[str, Any]) -> bool:
    compact = {_compact_key(k) for k in node}
    return "path" in compact and "sha256" in compact


def _key_alias_errors(
    node: dict[str, Any], *, field_path: str, rel_file: str, artifact_like: bool
) -> list[str]:
    errors: list[str] = []
    folded_seen: dict[str, str] = {}
    for key in node:
        sub_path = f"{field_path}.{key}" if field_path else key
        folded = unicodedata.normalize("NFKC", key).casefold()
        if folded in folded_seen:
            errors.append(
                f"{rel_file}: '{sub_path}' collides case-insensitively with '{folded_seen[folded]}'"
            )
        folded_seen.setdefault(folded, key)
        compact = _compact_key(key)
        canonical = _GLOBAL_COMPACT.get(compact)
        if canonical is None and artifact_like:
            canonical = _ARTIFACT_COMPACT.get(compact)
        if canonical is not None and key != canonical:
            errors.append(
                f"{rel_file}: '{sub_path}' is an alias of guarded key '{canonical}'; "
                f"use the exact canonical spelling"
            )
    return errors


def _validate_hash_value(
    value: Any, *, field_path: str, kind: str, rel_file: str, errors: list[str]
) -> None:
    if not isinstance(value, str):
        errors.append(
            f"{rel_file}: '{field_path}' must be a hex digest string, got {type(value).__name__}"
        )
        return
    stripped = value.strip()
    if stripped.lower() in PLACEHOLDER_VALUES:
        errors.append(
            f"{rel_file}: '{field_path}' contains forbidden placeholder value '{value}'"
        )
        return
    if kind == "git":
        if not GIT_OBJECT_ID_RE.match(stripped):
            errors.append(
                f"{rel_file}: '{field_path}' has invalid hash format '{value}' "
                f"(expected full 40/64-char git object id)"
            )
    elif not SHA256_RE.match(stripped):
        errors.append(
            f"{rel_file}: '{field_path}' has invalid hash format '{value}' "
            f"(expected full 64-char SHA-256 hex)"
        )


def _validate_flag(
    value: Any, *, canonical: str, field_path: str, rel_file: str, errors: list[str]
) -> None:
    if not isinstance(value, bool):
        errors.append(
            f"{rel_file}: '{field_path}' ({canonical}) must be a JSON boolean, "
            f"got {type(value).__name__}"
        )
    elif value is True:
        if canonical in SCIENTIFIC_FLAG_KEYS:
            errors.append(
                f"{rel_file}: scientific violation: '{field_path}' cannot be true"
            )
        else:
            errors.append(
                f"{rel_file}: governance violation: '{field_path}' cannot be true without external authorization"
            )


def _validate_artifact_entry(
    entry: dict[str, Any],
    *,
    field_path: str,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
    artifacts: list[dict[str, Any]] | None = None,
) -> None:
    for flag in ("external", "must_exist_in_git"):
        if flag in entry and not isinstance(entry[flag], bool):
            errors.append(f"{rel_file}: '{field_path}.{flag}' must be a JSON boolean")
    storage = entry.get("storage")
    if "storage" in entry and not isinstance(storage, str):
        errors.append(f"{rel_file}: '{field_path}.storage' must be a string")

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

    # Before any filesystem resolution or external classification: the
    # recorded path must be the one git and every checkout read.
    ambiguous = _ambiguous_path_components(raw_path)
    if ambiguous:
        errors.append(
            f"{rel_file}: '{field_path}.path' has path component(s) ending in '.' or ' ' "
            f"({', '.join(repr(p) for p in ambiguous)}), which Windows resolves to another "
            f"name; rename the artifact (not normalized): {raw_path!r}"
        )
        return

    _validate_hash_value(
        raw_sha,
        field_path=f"{field_path}.sha256",
        kind="sha256",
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

    is_external = entry.get("external") is True or (
        isinstance(storage, str) and storage.lower() in EXTERNAL_STORAGE
    )
    if is_external and entry.get("must_exist_in_git") is True:
        errors.append(
            f"{rel_file}: '{field_path}' is declared external but also must_exist_in_git"
        )

    expected = _strip_sha256_prefix(raw_sha.strip()).lower()
    record = {
        "manifest": rel_file,
        "field": field_path,
        "path": posixpath.normpath(raw_path.replace("\\", "/")),
        "sha256": expected,
        "must_exist_in_git": entry.get("must_exist_in_git") is True,
    }
    if candidate.is_file():
        actual = compute_file_sha256(candidate)
        if actual.lower() != expected:
            errors.append(
                f"{rel_file}: '{field_path}' SHA-256 mismatch for '{raw_path}': "
                f"expected {expected}, observed {actual}"
            )
        elif artifacts is not None:
            artifacts.append({**record, "status": "verified-local"})
    elif candidate.exists():
        errors.append(
            f"{rel_file}: '{field_path}' path '{raw_path}' is not a regular file"
        )
    elif not is_external:
        errors.append(
            f"{rel_file}: '{field_path}' references missing local artifact '{raw_path}' "
            f"(declare \"external\": true for private/remote storage)"
        )
    elif artifacts is not None:
        artifacts.append({**record, "status": "external-unverified"})


def _unverifiable_digest_errors(
    node: dict[str, Any], *, field_path: str, rel_file: str
) -> list[str]:
    compacts = {_compact_key(k): k for k in node}
    if "path" not in compacts:
        return []
    label = field_path or "<root>"
    # Same predicate as the digest format rule: a hash of another object
    # belongs outside the object that names 'path'.
    return [
        f"{rel_file}: '{label}' pairs 'path' with digest key '{key}' but has no "
        f"'sha256'; the local artifact would not be verified"
        for compact, key in compacts.items()
        if compact in DIGEST_KEY_COMPACTS or compact.endswith("sha256")
        or _is_digest_suffix_key(key)
    ]


def _walk_manifest_node(
    node: Any,
    *,
    field_path: str,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
    artifacts: list[dict[str, Any]] | None = None,
) -> None:
    if isinstance(node, dict):
        artifact_like = _is_artifact_like(node)
        errors.extend(
            _key_alias_errors(
                node, field_path=field_path, rel_file=rel_file, artifact_like=artifact_like
            )
        )
        if artifact_like:
            _validate_artifact_entry(
                node,
                field_path=field_path or "<root>",
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
                artifacts=artifacts,
            )
        else:
            errors.extend(
                _unverifiable_digest_errors(node, field_path=field_path, rel_file=rel_file)
            )

        for key, value in node.items():
            sub_path = f"{field_path}.{key}" if field_path else str(key)
            canonical = _GLOBAL_COMPACT.get(_compact_key(key))

            if artifact_like and _ARTIFACT_COMPACT.get(_compact_key(key)) is not None:
                continue

            if canonical in CANONICAL_VOCABULARIES:
                if not isinstance(value, str) or value not in CANONICAL_VOCABULARIES[canonical]:
                    allowed = sorted(CANONICAL_VOCABULARIES[canonical])
                    errors.append(
                        f"{rel_file}: '{sub_path}'='{value}' not in canonical vocabulary {allowed}"
                    )
            elif canonical in FLAG_KEYS:
                _validate_flag(
                    value, canonical=canonical, field_path=sub_path,
                    rel_file=rel_file, errors=errors,
                )
            elif canonical == "provisional" and not isinstance(value, bool):
                errors.append(f"{rel_file}: '{sub_path}' must be a JSON boolean")
            elif canonical == "schema_version" and (
                not isinstance(value, str) or not value.strip()
            ):
                errors.append(f"{rel_file}: '{sub_path}' must be a non-empty string")

            if canonical in GIT_SHA_KEYS:
                _validate_hash_value(
                    value, field_path=sub_path, kind="git",
                    rel_file=rel_file, errors=errors,
                )
            elif _is_digest_suffix_key(str(key)) or canonical == "config_hash":
                _validate_hash_value(
                    value, field_path=sub_path, kind="sha256",
                    rel_file=rel_file, errors=errors,
                )
            elif canonical in HASH_MAP_KEYS:
                if not isinstance(value, dict):
                    errors.append(
                        f"{rel_file}: '{sub_path}' must be an object mapping names to SHA-256 digests or artifact entries"
                    )
                    continue
                for item_k, item_v in value.items():
                    item_path = f"{sub_path}.{item_k}"
                    if isinstance(item_v, dict):
                        if not _is_artifact_like(item_v):
                            errors.append(
                                f"{rel_file}: '{item_path}' must be a SHA-256 string or an artifact entry with 'path' and 'sha256'"
                            )
                        _walk_manifest_node(
                            item_v,
                            field_path=item_path,
                            rel_file=rel_file,
                            repo_root=repo_root,
                            errors=errors,
                            artifacts=artifacts,
                        )
                    else:
                        _validate_hash_value(
                            item_v, field_path=item_path, kind="sha256",
                            rel_file=rel_file, errors=errors,
                        )
                continue
            elif canonical in ARTIFACT_LIST_KEYS:
                if isinstance(value, list):
                    entries = [(f"{sub_path}[{i}]", v) for i, v in enumerate(value)]
                elif isinstance(value, dict):
                    entries = [(f"{sub_path}.{k}", v) for k, v in value.items()]
                else:
                    errors.append(
                        f"{rel_file}: '{sub_path}' must be an array or object of artifact entries"
                    )
                    continue
                for item_path, item_v in entries:
                    if not isinstance(item_v, dict) or not _is_artifact_like(item_v):
                        errors.append(
                            f"{rel_file}: '{item_path}' must be an artifact entry with 'path' and 'sha256'"
                        )
                    _walk_manifest_node(
                        item_v,
                        field_path=item_path,
                        rel_file=rel_file,
                        repo_root=repo_root,
                        errors=errors,
                        artifacts=artifacts,
                    )
                continue

            _walk_manifest_node(
                value,
                field_path=sub_path,
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
                artifacts=artifacts,
            )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _walk_manifest_node(
                item,
                field_path=f"{field_path}[{idx}]",
                rel_file=rel_file,
                repo_root=repo_root,
                errors=errors,
                artifacts=artifacts,
            )


def _embedded_data_errors(value: Any, *, field_path: str, rel_file: str) -> list[str]:
    """Concrete data inside default/const/enum/examples: guarded keys must use
    the canonical spelling and flags must be JSON booleans other than true.
    Hashes, vocabularies and artifact paths in examples are not checked."""
    errors: list[str] = []
    if isinstance(value, dict):
        errors.extend(
            _key_alias_errors(value, field_path=field_path, rel_file=rel_file, artifact_like=False)
        )
        for key, item in value.items():
            sub_path = f"{field_path}.{key}"
            canonical = _GLOBAL_COMPACT.get(_compact_key(key))
            if canonical in FLAG_KEYS:
                _validate_flag(
                    item, canonical=canonical, field_path=sub_path,
                    rel_file=rel_file, errors=errors,
                )
            errors.extend(_embedded_data_errors(item, field_path=sub_path, rel_file=rel_file))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            errors.extend(
                _embedded_data_errors(item, field_path=f"{field_path}[{idx}]", rel_file=rel_file)
            )
    return errors


def _annotation_shape_ok(key: str, value: Any) -> bool:
    """Structured annotation values with their expected JSON Schema shape."""
    if not isinstance(value, (dict, list)):
        return True
    if key in {"required", "type"}:
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if key == "dependentRequired":
        return isinstance(value, dict) and all(
            isinstance(v, list) and all(isinstance(s, str) for s in v) for v in value.values()
        )
    if key == "$vocabulary":
        return isinstance(value, dict) and all(isinstance(v, bool) for v in value.values())
    return False


def _flag_schema_errors(node: dict[str, Any], *, label: str, rel_file: str) -> list[str]:
    errors: list[str] = []
    enum = node.get("enum")
    if (
        node.get("const") is True
        or node.get("default") is True
        or (isinstance(enum, list) and enum and all(v is True for v in enum))
    ):
        errors.append(
            f"{rel_file}: '{label}' schema explicitly allows or defaults a forbidden true flag"
        )
    # Explicit weakenings only; a bare $ref is not resolved (documented limitation).
    if "type" in node and node["type"] not in ("boolean", ["boolean"]):
        errors.append(f"{rel_file}: '{label}' flag schema must declare type 'boolean'")
    if "const" in node and not isinstance(node["const"], bool):
        errors.append(f"{rel_file}: '{label}' flag schema const must be a JSON boolean")
    if isinstance(enum, list) and not all(isinstance(v, bool) for v in enum):
        errors.append(f"{rel_file}: '{label}' flag schema enum must contain only JSON booleans")
    if "default" in node and not isinstance(node["default"], bool):
        errors.append(f"{rel_file}: '{label}' flag schema default must be a JSON boolean")
    examples = node.get("examples")
    if isinstance(examples, list) and not all(v is False for v in examples):
        errors.append(f"{rel_file}: '{label}' flag schema examples must all be JSON false")
    return errors


def _audit_schema_node(
    node: Any,
    *,
    field_path: str,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
    property_name: str | None = None,
    artifacts: list[dict[str, Any]] | None = None,
) -> None:
    """Audit a JSON Schema (sub)schema without applying instance rules to
    keyword structure; unknown keywords are audited as instance data."""
    if isinstance(node, bool):
        return
    label = field_path or "<root>"
    if not isinstance(node, dict):
        errors.append(f"{rel_file}: '{label}' must be a JSON Schema object or boolean")
        return

    if property_name is not None and _GLOBAL_COMPACT.get(_compact_key(property_name)) in FLAG_KEYS:
        errors.extend(_flag_schema_errors(node, label=label, rel_file=rel_file))

    def as_instance(key: str, value: Any) -> None:
        _walk_manifest_node(
            {key: value},
            field_path=field_path,
            rel_file=rel_file,
            repo_root=repo_root,
            errors=errors,
            artifacts=artifacts,
        )

    def sub(subschema: Any, path: str, name: str | None = None) -> None:
        _audit_schema_node(
            subschema,
            field_path=path,
            rel_file=rel_file,
            repo_root=repo_root,
            errors=errors,
            property_name=name,
            artifacts=artifacts,
        )

    for key, value in node.items():
        sub_path = f"{field_path}.{key}" if field_path else key
        if key in SCHEMA_MAP_KEYWORDS:
            if not isinstance(value, dict):
                errors.append(f"{rel_file}: '{sub_path}' must be an object of subschemas")
                continue
            if key == "properties":
                errors.extend(
                    _key_alias_errors(
                        value, field_path=sub_path, rel_file=rel_file,
                        artifact_like=_is_artifact_like(value),
                    )
                )
            for name, subschema in value.items():
                sub(subschema, f"{sub_path}.{name}", name if key == "properties" else None)
        elif key in SCHEMA_SINGLE_KEYWORDS:
            items = value if key == "items" and isinstance(value, list) else [value]
            name = property_name if key in SCHEMA_SAME_INSTANCE_KEYWORDS else None
            for idx, subschema in enumerate(items):
                sub(subschema, f"{sub_path}[{idx}]" if items is value else sub_path, name)
        elif key in SCHEMA_LIST_KEYWORDS:
            if not isinstance(value, list):
                errors.append(f"{rel_file}: '{sub_path}' must be an array of subschemas")
                continue
            name = property_name if key in SCHEMA_SAME_INSTANCE_KEYWORDS else None
            for idx, subschema in enumerate(value):
                sub(subschema, f"{sub_path}[{idx}]", name)
        elif key == "dependencies":
            if not isinstance(value, dict):
                errors.append(f"{rel_file}: '{sub_path}' must be an object")
                continue
            for name, dep in value.items():
                if not isinstance(dep, list):
                    sub(dep, f"{sub_path}.{name}")
        elif key in SCHEMA_DATA_KEYWORDS:
            errors.extend(_embedded_data_errors(value, field_path=sub_path, rel_file=rel_file))
        elif key in SCHEMA_ANNOTATION_KEYWORDS:
            # Objects/arrays hidden in annotation slots fail closed.
            if not _annotation_shape_ok(key, value):
                errors.append(
                    f"{rel_file}: '{sub_path}' has a malformed {type(value).__name__} value "
                    f"for JSON Schema keyword '{key}'"
                )
                as_instance(key, value)
        else:
            # Unknown keyword: fail closed by auditing it as instance content.
            as_instance(key, value)


def _classify_instance(data: dict[str, Any], rel_file: str, errors: list[str]) -> str:
    schema_version = data.get("schema_version")
    provisional = data.get("provisional")
    version_is_provisional = (
        isinstance(schema_version, str) and "provisional" in schema_version.lower()
    )
    if provisional is True and isinstance(schema_version, str) and not version_is_provisional:
        errors.append(
            f"{rel_file}: 'provisional'=true contradicts non-provisional schema_version '{schema_version}'"
        )
    if provisional is False and version_is_provisional:
        errors.append(
            f"{rel_file}: 'provisional'=false contradicts provisional schema_version '{schema_version}'"
        )
    if provisional is True or version_is_provisional:
        return "instance:provisional"
    if isinstance(schema_version, str) or isinstance(data.get("$schema"), str):
        return "instance:canonical-claimed"
    return "instance:unclassified"


def _safe_walk(
    walker: Any,
    data: Any,
    *,
    rel_file: str,
    repo_root: Path,
    errors: list[str],
    artifacts: list[dict[str, Any]],
) -> None:
    try:
        walker(
            data, field_path="", rel_file=rel_file, repo_root=repo_root,
            errors=errors, artifacts=artifacts,
        )
    except RecursionError:
        errors.append(f"{rel_file}: manifest nesting too deep to audit")


def inspect_manifest_file(manifest_path: Path, repo_root: Path) -> dict[str, Any]:
    """Classify and validate a single manifest candidate.

    Returns ``kind``, ``errors`` and ``artifacts`` (artifact entries whose
    format checks passed, with status ``verified-local`` or
    ``external-unverified``).
    """
    root = repo_root.resolve()
    try:
        rel_file = manifest_path.resolve().relative_to(root).as_posix()
    except ValueError:
        rel_file = manifest_path.name
    name_lower = manifest_path.name.lower()
    artifacts: list[dict[str, Any]] = []

    def result(kind: str) -> dict[str, Any]:
        return {"kind": kind, "errors": errors, "artifacts": artifacts}

    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors = [f"{rel_file}: unable to read manifest as UTF-8: {exc}"]
        return result("invalid")

    errors = scan_text_for_secrets(text, rel_file)

    if name_lower.endswith(UNSUPPORTED_MANIFEST_SUFFIXES):
        errors.append(
            f"{rel_file}: unsupported manifest format; only JSON/JSONL manifests are "
            f"audited (provisional policy, see tests/ci/README.md)"
        )
        return result("unsupported-format")

    if name_lower.endswith(MANIFEST_JSONL_SUFFIX):
        records = 0
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            records += 1
            line_ref = f"{rel_file}:{lineno}"
            try:
                data = load_strict_json(line)
            except ValueError as exc:
                errors.append(f"{line_ref}: invalid strict JSONL manifest line: {exc}")
                continue
            if not isinstance(data, dict) or not data:
                errors.append(f"{line_ref}: manifest record must be a non-empty JSON object")
                continue
            _classify_instance(data, line_ref, errors)
            _safe_walk(
                _walk_manifest_node, data, rel_file=line_ref, repo_root=root,
                errors=errors, artifacts=artifacts,
            )
        if records == 0:
            errors.append(f"{rel_file}: JSONL manifest has no records")
        return result("instance:jsonl")

    try:
        data = load_strict_json(text)
    except ValueError as exc:
        errors.append(f"{rel_file}: invalid strict JSON: {exc}")
        return result("invalid")

    if not isinstance(data, dict):
        errors.append(f"{rel_file}: manifest root must be a JSON object")
        return result("invalid")
    if not data:
        errors.append(f"{rel_file}: manifest object is empty")
        return result("invalid")

    meta = data.get("$schema")
    declares_meta = isinstance(meta, str) and bool(JSON_SCHEMA_META_RE.match(meta))
    named_schema = name_lower.endswith(".schema.json")

    if named_schema and declares_meta:
        _safe_walk(
            _audit_schema_node, data, rel_file=rel_file, repo_root=root,
            errors=errors, artifacts=artifacts,
        )
        return result("json-schema-definition")

    if named_schema:
        errors.append(
            f"{rel_file}: named as JSON Schema definition (*.schema.json) but lacks a "
            f"json-schema.org meta-schema '$schema'; audited as instance"
        )
    elif declares_meta:
        errors.append(
            f"{rel_file}: declares a JSON Schema meta-schema but is not named "
            f"*.schema.json; audited as instance"
        )
    kind = _classify_instance(data, rel_file, errors)
    _safe_walk(
        _walk_manifest_node, data, rel_file=rel_file, repo_root=root,
        errors=errors, artifacts=artifacts,
    )
    return result(kind)


def validate_manifest_file(manifest_path: Path, repo_root: Path) -> list[str]:
    """Validate a single manifest file (JSON instance, JSONL or JSON Schema)."""
    return inspect_manifest_file(manifest_path, repo_root)["errors"]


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
    # JSON, JSONL and unsupported formats share one rule (R27-2): the name
    # contains "manifest" or the file lives under any manifests/ directory.
    in_manifests_dir = any(p.casefold() == "manifests" for p in rel_posix.split("/")[:-1])
    if name_lower.endswith(
        (*UNSUPPORTED_MANIFEST_SUFFIXES, MANIFEST_JSON_SUFFIX, MANIFEST_JSONL_SUFFIX)
    ):
        return "manifest" in name_lower or in_manifests_dir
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
    # JSONL under manifests/ is a manifest candidate (checked first), not
    # syntax-only.
    parts = Path(rel_posix).parts
    return bool(parts) and name_lower.endswith(".jsonl") and parts[0] == "reports"


def _candidate_kind(rel_posix: str) -> str | None:
    name_lower = posixpath.basename(rel_posix).lower()
    if _is_manifest_candidate(rel_posix, name_lower):
        return "negative" if rel_posix in NEGATIVE_MANIFEST_FIXTURES else "manifest"
    if _is_tracked_json_candidate(rel_posix, name_lower):
        return "json"
    if _is_tracked_jsonl_candidate(rel_posix, name_lower):
        return "jsonl"
    return None


def _manifest_role(rel_posix: str) -> str:
    """Manifests under tests/**/fixtures/ are test inputs, never evidence.

    The role only labels the report; test inputs are audited identically.
    """
    parts = rel_posix.split("/")[:-1]
    if "fixtures" in parts and TEST_DIR_NAMES & set(parts[: parts.index("fixtures")]):
        return ROLE_TEST_INPUT
    return ROLE_EVIDENCE_CANDIDATE


def _verify_artifact_in_git(
    check: dict[str, Any],
    *,
    root: Path,
    git_state: dict[str, Any] | None,
    tracked: set[str] | None,
    require_git_snapshot: bool,
    errors: list[str],
    issue_of: Any = None,
) -> None:
    """Upgrade a worktree-verified artifact to git blob evidence when possible.

    ``must_exist_in_git`` needs a stage-0 index entry whose blob bytes match
    the declared SHA-256; matching work tree bytes alone never satisfy it.
    ``git_state`` is ``dirty`` when the path has a snapshot issue.
    """
    where = f"{check['manifest']}: '{check['field']}' artifact '{check['path']}'"
    must = check["must_exist_in_git"]
    if git_state is None:
        check["git_state"] = "no-git-index" if tracked is None else "tracked-list-only"
        if must and tracked is None:
            errors.append(
                f"{where} declares must_exist_in_git but no git index is available to prove it"
            )
        elif must and check["path"] not in tracked:
            errors.append(f"{where} declares must_exist_in_git but is not in the tracked file list")
        return
    oid = git_state["index"].get(check["path"])
    if oid is None:
        check["git_state"] = "untracked"
        if must:
            errors.append(
                f"{where} declares must_exist_in_git but is not tracked in the git index"
            )
        return
    blob = read_git_blob(root, oid)
    observed = hashlib.sha256(blob).hexdigest() if blob is not None else None
    if observed != check["sha256"]:
        check["git_state"] = "index-blob-mismatch"
        if must or require_git_snapshot:
            errors.append(
                f"{where}: staged git blob {oid} has SHA-256 {observed or 'unreadable'}, not "
                f"the declared digest; only the work tree bytes match"
            )
        return
    dirty = issue_of is not None and issue_of(check["path"]) is not None
    check.update(status="verified-git-blob", git_blob=oid, git_state="dirty" if dirty else "clean")


def _git_paths_at(rel: str, git_paths: Iterable[str]) -> list[str]:
    """HEAD/index/conflict paths holding content at ``rel``: the path itself,
    entries below it (``rel`` is a directory in git) and case variants of
    either, which a case-insensitive checkout places at ``rel``."""
    folded = rel.casefold()
    return sorted(
        p for p in git_paths
        if p.casefold() == folded or p.casefold().startswith(folded + "/")
    )


def _normalize_eol(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _path_snapshot_issue(rel: str, *, root: Path, git_state: dict[str, Any]) -> str | None:
    """Why the work tree bytes of ``rel`` are not proven to be its HEAD blob.

    Not based on ``git diff``, which trusts index flags and applies EOL
    filters (R27-R2-02): HEAD/index entries come from ls-tree/ls-files even
    when the path is missing locally, the index entry must equal HEAD by
    mode and object id, hiding index flags are rejected, and the raw work
    tree bytes must equal the raw HEAD blob.
    """
    if rel in git_state["conflicted"]:
        return "has unresolved merge conflicts"
    head = git_state["head_tree"].get(rel)
    staged = git_state["index_entries"].get(rel)
    if staged is None:
        if head is not None:
            return "deleted from the git index but present in HEAD; its HEAD content was not audited"
        return "is untracked, so it is not part of the git snapshot"
    if head is None:
        return "is in the git index but not in HEAD"
    if head[0] not in REGULAR_BLOB_MODES:
        return f"is not a regular file blob in HEAD (mode {head[0]}); its content was not audited as a file"
    if staged != head:
        return "has staged content or mode that differs from HEAD"
    reasons: list[str] = []
    flag = git_state["hidden"].get(rel)
    if flag:
        reasons.append(f"is marked {flag} in the git index, so git ignores its work tree changes")
    path = root / rel
    if path.is_symlink() or not path.is_file():
        if not os.path.lexists(path):
            reasons.append("is tracked but absent from the work tree, so its HEAD content was not audited")
        else:
            kind = "a directory" if path.is_dir() else "not a regular file"
            reasons.append(
                f"is a regular file in HEAD but {kind} in the work tree, so its HEAD "
                f"content was not audited"
            )
        return "; ".join(reasons)
    blob = read_git_blob(root, head[1])
    try:
        data: bytes | None = path.read_bytes()
    except OSError as exc:
        data = None
        reasons.append(f"is unreadable in the work tree ({exc.strerror})")
    if blob is None:
        reasons.append(f"has an unreadable HEAD blob {head[1]}")
    elif data is not None and data != blob:
        if _normalize_eol(data) == _normalize_eol(blob):
            reasons.append(
                "has work tree bytes that differ from the raw HEAD blob only in line "
                "endings (EOL conversion); the audit read the converted bytes, not the blob"
            )
        else:
            reasons.append(
                "has work tree bytes that differ from the raw HEAD blob; the audit read "
                "the work tree bytes"
            )
    return "; ".join(reasons) or None


def _snapshot_issues(
    paths: Iterable[str],
    *,
    git_state: dict[str, Any] | None,
    inventory_mode: str,
    issue_of: Any,
) -> list[str]:
    """Reasons why the audited bytes may differ from the HEAD snapshot."""
    if git_state is None:
        return [
            f"no git index available ({inventory_mode}); audited bytes come from the "
            f"work tree only and are not tied to a commit"
        ]
    issues: list[str] = []
    if git_state["head"] is None:
        issues.append("HEAD has no commit; audited paths are not part of a git snapshot")
    for rel in sorted(set(paths)):
        reason = issue_of(rel)
        if reason:
            issues.append(f"{rel}: {reason}")
    return issues


def audit_manifests(
    repo_root: Path,
    *,
    tracked_files: Iterable[str] | None = None,
    require_git_snapshot: bool = False,
) -> dict[str, Any]:
    """Run provisional scientific & manifest audit across the repository.

    Content is always read from the work tree. With ``require_git_snapshot``
    every audited path (manifest/JSON candidates, verified artifacts and git
    paths held at an absent external artifact) and every candidate path of
    HEAD or the index must be a tracked regular file
    whose raw bytes equal its HEAD blob (see _path_snapshot_issue), otherwise
    the audit fails. Without it (local diagnostic) those differences are
    warnings and ``snapshot_verified`` is always false. Tracked candidates
    missing from disk or of the wrong type, and unproven
    ``must_exist_in_git`` claims, fail in both modes.
    """
    root = repo_root.resolve()
    tracked_list = list(tracked_files) if tracked_files is not None else None
    files, inventory_mode = list_repo_files(root, tracked_files=tracked_list)
    git_state = read_git_snapshot_state(root) if inventory_mode == "git-ls-files" else None
    if git_state is not None:
        tracked: set[str] | None = set(git_state["index"]) | git_state["conflicted"]
    elif tracked_list is not None:
        tracked = {p.replace("\\", "/") for p in tracked_list}
    else:
        tracked = None

    manifest_files: list[Path] = []
    json_files: list[Path] = []
    jsonl_files: list[Path] = []
    negative_fixtures: list[str] = []
    buckets = {"manifest": manifest_files, "json": json_files, "jsonl": jsonl_files}

    for fpath in files:
        rel_posix = fpath.relative_to(root).as_posix()
        kind = _candidate_kind(rel_posix)
        if kind == "negative":
            negative_fixtures.append(rel_posix)
        elif kind is not None:
            buckets[kind].append(fpath)

    errors: list[str] = []
    warnings: list[str] = []
    if git_state is not None:
        # Uses index modes, so a regular file replaced by a directory counts.
        tracked_missing = list_tracked_missing(root) or []
    elif tracked_list is not None:
        tracked_missing = list_tracked_missing(root, tracked_files=tracked_list) or []
    else:
        tracked_missing = []
    missing_candidates = [p for p in tracked_missing if _candidate_kind(p) is not None]
    for rel in missing_candidates:
        if not os.path.lexists(root / rel):
            state = "tracked but absent from the work tree"
        else:
            kind = "a directory" if (root / rel).is_dir() else "a non-regular file"
            state = f"tracked as a file but the work tree holds {kind}"
        errors.append(
            f"{rel}: {state}; its staged/committed content was not audited "
            f"(restore the file or stage its deletion)"
        )
    classification: dict[str, str] = {}
    artifact_checks: list[dict[str, Any]] = []
    for mf in manifest_files:
        result = inspect_manifest_file(mf, root)
        classification[mf.relative_to(root).as_posix()] = result["kind"]
        errors.extend(result["errors"])
        artifact_checks.extend(result["artifacts"])
    for rel in negative_fixtures:
        # Their findings are expected and not reported, but a negative fixture
        # that stops failing no longer tests anything and must not hide.
        if not inspect_manifest_file(root / rel, root)["errors"]:
            errors.append(
                f"{rel}: listed in NEGATIVE_MANIFEST_FIXTURES but passes the audit; "
                f"it is no longer an adversarial input"
            )
    for jf in json_files:
        errors.extend(_validate_strict_json_file(jf, root))
    for jlf in jsonl_files:
        errors.extend(_validate_strict_jsonl_file(jlf, root))

    # A locally verified artifact must be in the audited inventory with exact
    # case, otherwise a clean (case-sensitive) checkout would not reproduce it.
    inventory = {f.relative_to(root).as_posix() for f in files}
    audited = {f.relative_to(root).as_posix() for f in manifest_files + json_files + jsonl_files}
    audited.update(negative_fixtures)
    issue_cache: dict[str, str | None] = {}

    def issue_of(rel: str) -> str | None:
        if rel not in issue_cache:
            issue_cache[rel] = _path_snapshot_issue(rel, root=root, git_state=git_state)
        return issue_cache[rel]

    git_paths: set[str] = set()
    if git_state is not None:
        git_paths = (
            set(git_state["head_tree"]) | set(git_state["index_entries"]) | git_state["conflicted"]
        )
    for check in artifact_checks:
        if check["status"] == "external-unverified":
            if git_state is None:
                # Declared external yet tracked: git holds bytes the audit did
                # not read, which _snapshot_issues reports as a difference.
                if tracked and check["path"] in tracked:
                    audited.add(check["path"])
                continue
            # R27-R3-01: absent from disk, yet HEAD (also after a staged
            # `git rm`), the index or a conflict may hold content there. Those
            # git paths join the snapshot proof; only a path git does not hold
            # is truly external.
            held = _git_paths_at(check["path"], git_paths)
            check["git_state"] = "held-by-git" if held else "absent-from-git"
            if held:
                check["git_paths"] = held
                audited.update(held)
                warnings.append(
                    f"{check['manifest']}: '{check['field']}' artifact '{check['path']}' is "
                    f"declared external and absent from the work tree, but HEAD/the git index "
                    f"holds {', '.join(held)}; that content was not audited as the artifact"
                )
            continue
        if check["status"] != "verified-local":
            continue
        if check["path"] not in inventory:
            errors.append(
                f"{check['manifest']}: '{check['field']}' artifact '{check['path']}' exists "
                f"locally but is not in the audited file inventory ({inventory_mode}); it is "
                f"untracked/ignored or differs in case"
            )
            continue
        audited.add(check["path"])
        _verify_artifact_in_git(
            check, root=root, git_state=git_state, tracked=tracked,
            require_git_snapshot=require_git_snapshot, errors=errors,
            issue_of=issue_of if git_state is not None else None,
        )

    # R27-R2-01: the snapshot covers every candidate that HEAD or the index
    # holds, not only those that reached the work tree inventory.
    snapshot_paths = set(audited)
    snapshot_paths.update(p for p in git_paths if _candidate_kind(p) is not None)
    snapshot_issues = _snapshot_issues(
        snapshot_paths, git_state=git_state, inventory_mode=inventory_mode, issue_of=issue_of
    )
    (errors if require_git_snapshot else warnings).extend(snapshot_issues)
    git_head = git_state["head"] if git_state is not None else None
    # R27-R2-04: only git-snapshot mode makes a snapshot claim.
    snapshot_verified = (
        require_git_snapshot and git_state is not None
        and not snapshot_issues and not missing_candidates
    )

    roles = {p: _manifest_role(p) for p in classification}
    schema_files = sorted(p for p, k in classification.items() if k == "json-schema-definition")
    return {
        "ok": len(errors) == 0,
        "provisional": True,
        "provisional_schema": PROVISIONAL_SCHEMA_TAG,
        "certifies_integrity": False,
        "notice": AUDIT_NOTICE,
        "evidence_mode": "git-snapshot" if require_git_snapshot else "local-diagnostic",
        "content_source": "worktree",
        # git-snapshot mode only: every path in snapshot_paths_checked is a
        # regular file whose raw work tree bytes equal its HEAD blob. Covers
        # those paths, not the whole tree. Always false in local-diagnostic,
        # where snapshot_issues are informational warnings.
        "snapshot_verified": snapshot_verified,
        "snapshot_commit": git_head if snapshot_verified else None,
        "snapshot_paths_checked": len(snapshot_paths) if git_state is not None else 0,
        "git_head": git_head,
        "snapshot_issues": snapshot_issues,
        "tracked_missing_from_worktree": tracked_missing,
        "file_inventory": inventory_mode,
        "manifests_checked": len(manifest_files),
        "manifest_files": [p.relative_to(root).as_posix() for p in manifest_files],
        "manifest_classification": classification,
        "schema_definitions_checked": len(schema_files),
        "schema_definition_files": schema_files,
        "manifest_roles": roles,
        "evidence_candidates_checked": sum(
            1 for p, r in roles.items()
            if r == ROLE_EVIDENCE_CANDIDATE and classification[p] != "json-schema-definition"
        ),
        "negative_fixtures_skipped": negative_fixtures,
        "artifact_checks": artifact_checks,
        "artifacts_verified_git_blob": sum(
            1 for c in artifact_checks if c["status"] == "verified-git-blob"
        ),
        "artifacts_verified_local": sum(
            1 for c in artifact_checks if c["status"] == "verified-local"
        ),
        "artifacts_external_unverified": sum(
            1 for c in artifact_checks if c["status"] == "external-unverified"
        ),
        "json_files_checked": len(json_files),
        "jsonl_files_checked": len(jsonl_files),
        "warnings": warnings,
        "errors": errors,
    }
