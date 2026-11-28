"""Unit tests for provisional scientific & manifest auditor."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_manifests import (
    NEGATIVE_MANIFEST_FIXTURES,
    _ambiguous_path_components,
    _walk_manifest_node,
    audit_manifests,
    inspect_manifest_file,
    load_strict_json,
    validate_manifest_file,
)

REPO_ROOT = _CI_DIR.parents[1]
FIXTURES_DIR = _CI_DIR / "fixtures"
SCHEMA_FIXTURE = FIXTURES_DIR / "synthetic_run_manifest.v1.schema.json"
META_2020_12 = "https://json-schema.org/draft/2020-12/schema"

METRICS_BYTES = b"mae=0.05\n"
METRICS_SHA = hashlib.sha256(METRICS_BYTES).hexdigest()


def _write(root: Path, rel: str, content: Any) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content)
    path.write_text(text, encoding="utf-8")
    return path


def _base_manifest() -> dict[str, Any]:
    return {
        "schema_version": "engmath-run-manifest/0.1-provisional",
        "provisional": True,
        "run_id": "m3-base",
        "commit": "ca6c960a3c8469acec80e4b5c95056f99aaa5041",
        "config_hash": "sha256:" + METRICS_SHA,
        "run_state": "COMPLETED",
        "review_verdict": "PASS",
        "promotion": "NO-GO",
        "trained_on_holdout": False,
        "gold_modified": False,
        "fabrication_authorized": False,
        "dataset_hashes": {"smoke": METRICS_SHA},
        "artifact_hashes": {
            "metrics": {"path": "reports/metrics.txt", "sha256": METRICS_SHA},
            "checkpoint": {
                "path": "artifacts/private/model.bin",
                "sha256": METRICS_SHA,
                "external": True,
            },
        },
        "artifacts": [{"path": "reports/metrics.txt", "sha256": METRICS_SHA}],
    }


def _set(path: list[Any], value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(m: dict[str, Any]) -> None:
        node = m
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return mutate


def _rename(old: str, new: str, value: Any = None) -> Callable[[dict[str, Any]], None]:
    def mutate(m: dict[str, Any]) -> None:
        current = m.pop(old)
        m[new] = current if value is None else value
    return mutate


# REV04 M3 mutations: each must turn the passing base manifest into a FAIL.
M3_DICT_MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("flag as string 'false'", _set(["trained_on_holdout"], "false")),
    ("flag as string 'true'", _set(["gold_modified"], "true")),
    ("flag as integer 0", _set(["gold_modified"], 0)),
    ("flag as null", _set(["fabrication_authorized"], None)),
    ("flag true", _set(["trained_on_holdout"], True)),
    ("provisional as string", _set(["provisional"], "true")),
    ("provisional contradicts schema_version", _set(["provisional"], False)),
    ("dataset hash integer", _set(["dataset_hashes", "smoke"], 123)),
    ("dataset hash list", _set(["dataset_hashes", "smoke"], [METRICS_SHA])),
    ("dataset hash null", _set(["dataset_hashes", "smoke"], None)),
    ("dataset hash abbreviated", _set(["dataset_hashes", "smoke"], METRICS_SHA[:7])),
    ("dataset hash 63 chars", _set(["dataset_hashes", "smoke"], METRICS_SHA[:63])),
    ("dataset hash sha1 length", _set(["dataset_hashes", "smoke"], METRICS_SHA[:40])),
    ("dataset hash md5 prefix", _set(["dataset_hashes", "smoke"], "md5:" + METRICS_SHA[:32])),
    ("dataset hash non-artifact object", _set(["dataset_hashes", "smoke"], {"value": METRICS_SHA})),
    ("dataset_hashes not an object", _set(["dataset_hashes"], [METRICS_SHA])),
    ("commit abbreviated", _set(["commit"], "ca6c960")),
    ("commit integer", _set(["commit"], 1234567)),
    ("config_hash abbreviated", _set(["config_hash"], METRICS_SHA[:12])),
    ("artifact sha256 integer", _set(["artifact_hashes", "metrics", "sha256"], 42)),
    ("missing local artifact", _set(["artifact_hashes", "metrics", "path"], "reports/missing.txt")),
    ("external as string", _set(["artifact_hashes", "checkpoint", "external"], "true")),
    ("external and must_exist_in_git", _set(["artifact_hashes", "checkpoint", "must_exist_in_git"], True)),
    ("storage not a string", _set(["artifact_hashes", "checkpoint", "storage"], ["private"])),
    ("artifact path with stream", _set(["artifact_hashes", "metrics", "path"], "reports/metrics.txt:ads")),
    ("alias Trained_On_Holdout", _rename("trained_on_holdout", "Trained_On_Holdout")),
    ("alias trained-on-holdout", _rename("trained_on_holdout", "trained-on-holdout")),
    ("alias trainedOnHoldout", _rename("trained_on_holdout", "trainedOnHoldout")),
    ("alias RUN_STATE bypassing vocabulary", _rename("run_state", "RUN_STATE", "SHIP_IT")),
    ("alias Dataset_Hashes", _rename("dataset_hashes", "Dataset_Hashes")),
    ("case collision run_id/Run_ID", _set(["Run_ID"], "other")),
    ("artifact path case differs from checkout", _set(["artifact_hashes", "metrics", "path"], "REPORTS/metrics.txt")),
    ("artifacts item without sha256", _set(["artifacts"], [{"path": "reports/metrics.txt"}])),
    ("artifacts item with digest instead of sha256",
     _set(["artifacts"], [{"path": "reports/metrics.txt", "digest": METRICS_SHA}])),
    ("artifacts item is a string", _set(["artifacts"], ["reports/metrics.txt"])),
    ("artifacts not a list or object", _set(["artifacts"], "reports/metrics.txt")),
    ("artifacts item missing locally", _set(["artifacts", 0, "path"], "reports/missing.txt")),
    ("alias Artifacts", _rename("artifacts", "Artifacts")),
    ("path with file_sha256 outside artifact keys",
     _set(["outputs"], [{"path": "reports/metrics.txt", "file_sha256": METRICS_SHA}])),
    ("path with checksum outside artifact keys",
     _set(["outputs"], {"path": "reports/metrics.txt", "checksum": METRICS_SHA})),
    # R27-5: generic digest suffixes in any case/separator spelling.
    ("camelCase digest suffix datasetHash", _set(["datasetHash"], "bad")),
    ("kebab digest suffix model-sha256", _set(["model-sha256"], "bad")),
    ("Pascal digest suffix ConfigSHA256", _set(["ConfigSHA256"], METRICS_SHA[:12])),
    ("nested camelCase digest suffix", _set(["outputs"], {"splitHash": 7})),
    ("camelCase alias datasetHashes", _rename("dataset_hashes", "datasetHashes")),
    # R27-R2-03: any digest suffix key next to 'path' without 'sha256'.
    ("path missing with valid datasetHash outside artifact keys",
     _set(["outputs"], {"path": "reports/missing.txt", "datasetHash": METRICS_SHA})),
    ("path with config_hash outside artifact keys",
     _set(["outputs"], [{"path": "reports/metrics.txt", "config_hash": METRICS_SHA}])),
]


def _artifact_alias(m: dict[str, Any]) -> None:
    entry = m["artifact_hashes"]["metrics"]
    entry["Path"] = entry.pop("path")
    entry["SHA256"] = entry.pop("sha256")


M3_DICT_MUTATIONS.append(("artifact key aliases Path/SHA256", _artifact_alias))
# R27-R4-01: Windows aliases of an absent external artifact, rejected lexically
# (on Linux these names simply do not exist and used to pass as external).
M3_DICT_MUTATIONS.extend(
    (f"external path alias {alias!r}", _set(["artifact_hashes", "checkpoint", "path"], alias))
    for alias in (
        "artifacts/private/model.bin.", "artifacts/private/model.bin ",
        "artifacts/private./model.bin", "artifacts\\private.\\model.bin",
    )
)


class TestCIAuditManifests(unittest.TestCase):
    def test_real_repo_manifests_audit_passes(self) -> None:
        res = audit_manifests(REPO_ROOT)
        self.assertTrue(res["ok"], f"Repo manifest audit failed: {res['errors']}")
        self.assertTrue(res["provisional"])
        self.assertFalse(res["certifies_integrity"])
        rel_schema = SCHEMA_FIXTURE.relative_to(REPO_ROOT).as_posix()
        self.assertEqual(res["manifest_classification"].get(rel_schema), "json-schema-definition")
        self.assertIn(
            "tests/ci/fixtures/valid_run_manifest.provisional.json", res["manifest_files"]
        )
        self.assertEqual(sorted(res["negative_fixtures_skipped"]), sorted(NEGATIVE_MANIFEST_FIXTURES))

    def test_valid_provisional_fixture_passes(self) -> None:
        fixture = FIXTURES_DIR / "valid_run_manifest.provisional.json"
        self.assertTrue(fixture.is_file())
        errors = validate_manifest_file(fixture, REPO_ROOT)
        self.assertEqual(errors, [], f"Valid fixture should pass, got: {errors}")

    def test_invalid_provisional_fixture_fails_all_guardrails(self) -> None:
        fixture = FIXTURES_DIR / "invalid_run_manifest.provisional.json"
        self.assertTrue(fixture.is_file())
        errors = validate_manifest_file(fixture, REPO_ROOT)
        self.assertGreaterEqual(len(errors), 6)
        joined = "\n".join(errors)
        self.assertIn("run_state", joined)
        self.assertIn("review_verdict", joined)
        self.assertIn("promotion", joined)
        self.assertIn("trained_on_holdout", joined)
        self.assertIn("gold_modified", joined)
        self.assertIn("fabrication_authorized", joined)

    def test_negative_fixture_allowlist_only_contains_failing_fixtures(self) -> None:
        for rel in NEGATIVE_MANIFEST_FIXTURES:
            with self.subTest(rel=rel):
                self.assertTrue(rel.startswith("tests/ci/fixtures/"))
                self.assertTrue(validate_manifest_file(REPO_ROOT / rel, REPO_ROOT))

    def test_other_fixture_manifests_are_audited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "tests/ci/fixtures/invalid_run_manifest.provisional.json",
                   {"run_id": "neg", "trained_on_holdout": True})
            _write(root, "tests/ci/fixtures/smuggled_manifest.json",
                   {"run_id": "x", "gold_modified": True})
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("smuggled_manifest.json" in e for e in res["errors"]))
            self.assertFalse(any("invalid_run_manifest" in e for e in res["errors"]))

    def test_rejects_nan_and_infinity_in_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "reports" / "run_manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"run_id": "r1", "loss": NaN}\n', encoding="utf-8")
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(
                any("Non-standard JSON numeric constant" in e for e in res["errors"])
            )

    def test_verifies_local_artifact_sha256_match_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = root / "reports" / "metrics.txt"
            data_file.parent.mkdir(parents=True)
            data_file.write_bytes(b"mae=0.05\n")
            real_sha = hashlib.sha256(b"mae=0.05\n").hexdigest()

            manifest = root / "reports" / "run_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "run_id": "r1",
                        "run_state": "COMPLETED",
                        "artifact_hashes": {
                            "metrics": {
                                "path": "reports/metrics.txt",
                                "sha256": real_sha,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ok_res = audit_manifests(root)
            self.assertTrue(ok_res["ok"], f"Expected matching SHA-256 to pass: {ok_res['errors']}")
            self.assertEqual(ok_res["artifacts_verified_local"], 1)
            self.assertEqual(ok_res["artifacts_verified_git_blob"], 0)
            self.assertFalse(ok_res["snapshot_verified"])

            # Tamper with the local file without updating manifest -> must FAIL
            data_file.write_bytes(b"mae=9.99\n")
            bad_res = audit_manifests(root)
            self.assertFalse(bad_res["ok"])
            self.assertTrue(
                any("SHA-256 mismatch" in e for e in bad_res["errors"]),
                f"Expected SHA-256 mismatch error, got: {bad_res['errors']}",
            )

    def test_rejects_path_traversal_and_absolute_paths_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "experiments" / "02-mlp" / "manifests" / "data_manifest.json"
            manifest.parent.mkdir(parents=True)
            valid_sha = "a" * 64
            manifest.write_text(
                json.dumps(
                    {
                        "run_id": "r2",
                        "artifact_hashes": {
                            "abs_win": {"path": "C:\\Users\\secret\\file.bin", "sha256": valid_sha},
                            "escape": {"path": "../../outside.bin", "sha256": valid_sha},
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertGreaterEqual(len(res["errors"]), 2)

    def test_ambiguous_trailing_dot_or_space_components_are_lexical(self) -> None:
        # R27-R4-01: raw components split on both separators; no filesystem.
        for raw, expected in (
            ("reports/payload.bin.", ["payload.bin."]),
            ("reports/payload.bin ", ["payload.bin "]),
            ("reports/payload./part.bin", ["payload."]),
            ("reports\\payload. \\part.bin", ["payload. "]),
            ("a/.../b", ["..."]),
            ("a/. /b", [". "]),
            ("reports/run 01.v2/model file.bin", []),
            ("./reports/./a.txt", []),
            (".cache/x.bin", []),
            ("reports\\a.txt", []),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_ambiguous_path_components(raw), expected)

    def test_validates_strict_jsonl_in_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jl = root / "reports" / "eval.jsonl"
            jl.parent.mkdir(parents=True)
            jl.write_text('{"id": 1}\n{"id": 2, "score": Infinity}\n', encoding="utf-8")
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("invalid strict JSONL" in e for e in res["errors"]))


class TestM3Mutations(unittest.TestCase):
    """REV04 M3: adversarial mutations of a passing provisional manifest."""

    def _audit(self, text: str) -> dict[str, Any]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "reports").mkdir()
        (root / "reports" / "metrics.txt").write_bytes(METRICS_BYTES)
        _write(root, "reports/run_manifest.json", text)
        return audit_manifests(root)

    def test_base_manifest_passes(self) -> None:
        res = self._audit(json.dumps(_base_manifest()))
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(
            res["manifest_classification"]["reports/run_manifest.json"], "instance:provisional"
        )
        # The PASS is backed by actual hash checks, reported separately from
        # external entries that were not verified.
        self.assertEqual(res["artifacts_verified_local"], 2)
        self.assertEqual(res["artifacts_external_unverified"], 1)
        self.assertEqual(
            sorted(c["field"] for c in res["artifact_checks"] if c["status"] == "verified-local"),
            ["artifact_hashes.metrics", "artifacts[0]"],
        )
        self.assertEqual(res["manifest_roles"]["reports/run_manifest.json"], "evidence-candidate")
        self.assertEqual(res["evidence_candidates_checked"], 1)

    def test_dict_mutations_fail(self) -> None:
        for label, mutate in M3_DICT_MUTATIONS:
            with self.subTest(mutation=label):
                manifest = copy.deepcopy(_base_manifest())
                mutate(manifest)
                res = self._audit(json.dumps(manifest))
                self.assertFalse(res["ok"], f"mutation '{label}' was accepted")

    def test_digest_suffix_spellings_accept_full_sha256(self) -> None:
        manifest = _base_manifest()
        manifest.update({"datasetHash": METRICS_SHA, "model-sha256": "sha256:" + METRICS_SHA,
                         "hashing_note": "free text", "rehash": "not a digest key"})
        res = self._audit(json.dumps(manifest))
        self.assertTrue(res["ok"], res["errors"])

    def test_independent_hash_metadata_outside_path_objects_passes(self) -> None:
        # R27-R2-03 policy: a hash of another object sits beside, not inside,
        # the object that names 'path'; it is format-checked only.
        manifest = _base_manifest()
        manifest["outputs"] = {
            "file": {"path": "reports/metrics.txt", "sha256": METRICS_SHA},
            "datasetHash": METRICS_SHA,
        }
        res = self._audit(json.dumps(manifest))
        self.assertTrue(res["ok"], res["errors"])
        self.assertIn("outputs.file", {c["field"] for c in res["artifact_checks"]})
        manifest["outputs"]["datasetHash"] = METRICS_SHA[:12]
        self.assertFalse(self._audit(json.dumps(manifest))["ok"])

    def test_duplicate_keys_fail_even_when_last_value_is_benign(self) -> None:
        bad_first = _base_manifest()
        bad_first["trained_on_holdout"] = True
        top_level = json.dumps(bad_first)[:-1] + ', "trained_on_holdout": false}'
        self.assertIs(json.loads(top_level)["trained_on_holdout"], False)
        nested = json.dumps(_base_manifest()).replace(
            '"path": "reports/metrics.txt"',
            '"path": "reports/missing.txt", "path": "reports/metrics.txt"',
        )
        self.assertNotEqual(nested, json.dumps(_base_manifest()))
        for label, text in (("top-level", top_level), ("nested artifact", nested)):
            with self.subTest(location=label):
                res = self._audit(text)
                self.assertFalse(res["ok"])
                self.assertTrue(any("duplicate JSON object key" in e for e in res["errors"]))

    def test_duplicate_keys_rejected_by_strict_loader(self) -> None:
        with self.assertRaises(ValueError):
            load_strict_json('{"a": {"b": 1, "b": 2}}')

    def test_excessive_nesting_fails_closed(self) -> None:
        res = self._audit('{"a":' * 5000 + "1" + "}" * 5000)
        self.assertFalse(res["ok"])

    def test_missing_external_artifact_is_allowed_only_when_declared(self) -> None:
        manifest = _base_manifest()
        del manifest["artifact_hashes"]["checkpoint"]["external"]
        res = self._audit(json.dumps(manifest))
        self.assertFalse(res["ok"])
        self.assertTrue(any("missing local artifact" in e for e in res["errors"]))
        manifest["artifact_hashes"]["checkpoint"]["storage"] = "private"
        self.assertTrue(self._audit(json.dumps(manifest))["ok"])


class TestSchemaVersusInstance(unittest.TestCase):
    """Regression for the #3 post-H02 block: schemas are not instances."""

    def _schema_data(self) -> dict[str, Any]:
        return json.loads(SCHEMA_FIXTURE.read_text(encoding="utf-8"))

    def test_schema_fixture_is_classified_and_passes(self) -> None:
        result = inspect_manifest_file(SCHEMA_FIXTURE, REPO_ROOT)
        self.assertEqual(result["kind"], "json-schema-definition")
        self.assertEqual(result["errors"], [])

    def test_schema_fixture_would_fail_if_audited_as_instance(self) -> None:
        errors: list[str] = []
        _walk_manifest_node(
            self._schema_data(), field_path="", rel_file="schema", repo_root=REPO_ROOT, errors=errors
        )
        self.assertGreaterEqual(len(errors), 9)

    def test_schema_in_harness_layout_passes_and_invalid_instance_still_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "harness/schemas/run_manifest.v1.schema.json",
                   SCHEMA_FIXTURE.read_text(encoding="utf-8"))
            clean = audit_manifests(root)
            self.assertTrue(clean["ok"], clean["errors"])
            self.assertEqual(clean["schema_definition_files"],
                             ["harness/schemas/run_manifest.v1.schema.json"])

            _write(root, "harness/schemas/examples/run_manifest.example.json", {
                "$schema": "../run_manifest.v1.schema.json",
                "schema_version": "run_manifest.v1",
                "run_id": "bad",
                "commit": "ca6c960",
                "run_state": "SHIP_IT",
                "trained_on_holdout": True,
            })
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(all("examples/run_manifest.example.json" in e for e in res["errors"]))
            self.assertGreaterEqual(len(res["errors"]), 3)
            self.assertEqual(
                res["manifest_classification"]["harness/schemas/examples/run_manifest.example.json"],
                "instance:canonical-claimed",
            )

    def test_path_alias_rule_applies_to_instances_not_schema_keywords(self) -> None:
        # R27-R4-01: a schema definition may describe the rule; only instance
        # artifact paths are judged.
        schema = {"$schema": META_2020_12, "type": "object", "properties": {"path": {
            "type": "string", "pattern": "^(?!(?:[^/]*/)*[^/]*(?:[. ](?:/|$)|~[0-9]))",
            "description": "No component may end in '.' or ' ', e.g. 'payload.bin.'",
        }}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "harness/schemas/artifact_manifest.schema.json", schema)
            clean = audit_manifests(root)
            self.assertTrue(clean["ok"], clean["errors"])
            _write(root, "reports/run_manifest.json", {"run_id": "x", "artifacts": [
                {"path": "remote/payload.bin.", "sha256": METRICS_SHA, "external": True},
            ]})
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(all(e.startswith("reports/run_manifest.json") for e in res["errors"]))
            self.assertTrue(any("ending in '.' or ' '" in e for e in res["errors"]))
            self.assertEqual(res["artifact_checks"], [])

    def test_disguised_or_malformed_schemas_fail(self) -> None:
        bad_instance = {"run_id": "x", "run_state": "SHIP_IT", "trained_on_holdout": True}
        cases: list[tuple[str, str, Any]] = [
            ("schema suffix without meta-schema", "harness/schemas/run_manifest.v2.schema.json",
             bad_instance),
            ("schema suffix with non-meta $schema", "harness/schemas/run_manifest.v3.schema.json",
             {"$schema": "./other.schema.json", **bad_instance}),
            ("meta-schema without schema suffix", "reports/run_manifest.json",
             {"$schema": META_2020_12, "type": "object"}),
            ("meta-schema with instance fields at root", "harness/schemas/x_manifest.schema.json",
             {"$schema": META_2020_12, "type": "object", **bad_instance}),
            ("instance nested under unknown keyword", "harness/schemas/y_manifest.schema.json",
             {"$schema": META_2020_12, "x-payload": {"gold_modified": True}}),
            ("const true flag", "harness/schemas/c_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"trained_on_holdout": {"const": True}}}),
            ("default true flag", "harness/schemas/d_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"gold_modified": {"default": True}}}),
            ("enum only true", "harness/schemas/e_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"fabrication_authorized": {"enum": [True]}}}),
            ("example with true flag", "harness/schemas/f_manifest.schema.json",
             {"$schema": META_2020_12, "examples": [{"trained_on_holdout": True}]}),
            ("aliased property name", "harness/schemas/g_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"Trained_On_Holdout": {"type": "boolean"}}}),
            ("invalid subschema type", "harness/schemas/h_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"run_id": "string"}}),
            ("duplicate keys", "harness/schemas/i_manifest.schema.json",
             '{"$schema": "%s", "type": "object", "type": "array"}' % META_2020_12),
            ("flag property typed string", "harness/schemas/j_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"trained_on_holdout": {"type": "string"}}}),
            ("flag property nullable", "harness/schemas/k_manifest.schema.json",
             {"$schema": META_2020_12,
              "properties": {"gold_modified": {"type": ["boolean", "null"]}}}),
            ("flag const string 'false'", "harness/schemas/l_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"gold_modified": {"const": "false"}}}),
            ("flag enum with string", "harness/schemas/m_manifest.schema.json",
             {"$schema": META_2020_12,
              "properties": {"fabrication_authorized": {"enum": [False, "false"]}}}),
            ("instance smuggled in description", "harness/schemas/n_manifest.schema.json",
             {"$schema": META_2020_12, "description": {"gold_modified": True}}),
            ("object in title", "harness/schemas/o_manifest.schema.json",
             {"$schema": META_2020_12, "title": {"note": "x"}}),
            ("object in required", "harness/schemas/p_manifest.schema.json",
             {"$schema": META_2020_12, "required": [{"trained_on_holdout": False}]}),
            ("unverifiable artifact under unknown keyword", "harness/schemas/q_manifest.schema.json",
             {"$schema": META_2020_12, "x-run": {"artifacts": [{"path": "reports/x.txt"}]}}),
            ("dependencies not an object", "harness/schemas/r_manifest.schema.json",
             {"$schema": META_2020_12, "dependencies": [{"gold_modified": True}]}),
            # R27-4: the flag context carries into same-instance composition.
            ("allOf const true flag", "harness/schemas/s_manifest.schema.json",
             {"$schema": META_2020_12,
              "properties": {"gold_modified": {"allOf": [{"const": True}]}}}),
            ("nested allOf/anyOf default true", "harness/schemas/t_manifest.schema.json",
             {"$schema": META_2020_12,
              "properties": {"gold_modified": {"allOf": [{"anyOf": [{"default": True}]}]}}}),
            ("anyOf branch allows true", "harness/schemas/u_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {
                 "trained_on_holdout": {"anyOf": [{"const": False}, {"const": True}]}}}),
            ("oneOf branch typed string", "harness/schemas/v_manifest.schema.json",
             {"$schema": META_2020_12,
              "properties": {"fabrication_authorized": {"oneOf": [{"type": "string"}]}}}),
            ("then branch const true", "harness/schemas/w_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"gold_modified": {
                 "if": {"type": "boolean"}, "then": {"const": True}}}}),
            ("root example with string flag", "harness/schemas/x1_manifest.schema.json",
             {"$schema": META_2020_12, "examples": [{"gold_modified": "true"}]}),
            ("root example with aliased flag", "harness/schemas/x2_manifest.schema.json",
             {"$schema": META_2020_12, "examples": [{"goldModified": False}]}),
            ("flag default string", "harness/schemas/x3_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {"gold_modified": {"default": "false"}}}),
            ("flag examples include true", "harness/schemas/x4_manifest.schema.json",
             {"$schema": META_2020_12, "properties": {
                 "trained_on_holdout": {"type": "boolean", "examples": [False, True]}}}),
        ]
        for label, rel, content in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write(root, rel, content)
                res = audit_manifests(root)
                self.assertFalse(res["ok"], f"case '{label}' was accepted")
                self.assertNotEqual(res["manifest_classification"].get(rel), None)

    def test_well_formed_structured_keywords_are_not_false_positives(self) -> None:
        # $ref is not resolved; a $ref-only flag property is not judged (limitation).
        schema = {
            "$schema": META_2020_12,
            "$vocabulary": {"https://json-schema.org/draft/2020-12/vocab/core": True},
            "type": ["object"],
            "required": ["run_id", "gold_modified"],
            "dependentRequired": {"run_id": ["commit"]},
            "properties": {
                "gold_modified": {"type": ["boolean"], "const": False},
                "trained_on_holdout": {"$ref": "#/$defs/false_flag"},
                "fabrication_authorized": {"enum": [False]},
            },
            "$defs": {"false_flag": {"type": "boolean", "const": False}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = "harness/schemas/ok_manifest.schema.json"
            _write(root, rel, schema)
            res = audit_manifests(root)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["manifest_classification"][rel], "json-schema-definition")
            self.assertEqual(res["evidence_candidates_checked"], 0)

    def test_composition_without_false_positives_and_documented_false_negatives(self) -> None:
        cases = {
            # Forbidding true through `not` and conditioning on `if` are valid.
            "not const true": {"type": "boolean", "not": {"const": True}},
            "allOf boolean and const false": {"allOf": [{"type": "boolean"}, {"const": False}]},
            "if const true then false": {
                "if": {"const": True}, "then": False, "else": {"const": False}},
            "anyOf false only": {"anyOf": [{"const": False}, {"enum": [False]}]},
            # Intentional false negative (documented limitation): `not` has
            # inverted polarity and is not interpreted, so this schema, which
            # allows true, is not judged. #3 owns canonical schema validation.
            "not const false (allows true, not judged)": {"not": {"const": False}},
        }
        for label, flag_schema in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rel = "harness/schemas/comp_manifest.schema.json"
                _write(root, rel, {
                    "$schema": META_2020_12,
                    "properties": {"gold_modified": flag_schema},
                    "examples": [{"run_id": "x", "gold_modified": False}],
                })
                res = audit_manifests(root)
                self.assertTrue(res["ok"], res["errors"])
                self.assertEqual(res["manifest_classification"][rel], "json-schema-definition")


SYNTHETIC_ARTIFACTS = {
    f"harness/tests/fixtures/artifacts/synthetic_{i}.txt": f"engmath-synthetic-{i}".encode("ascii")
    for i in range(6)
}


class TestEvidenceVersusTestInputs(unittest.TestCase):
    """Negative/positive test inputs are labelled, never exempted (except the
    explicit NEGATIVE_MANIFEST_FIXTURES list, which must keep failing)."""

    def _harness_layout(self, root: Path) -> dict[str, Any]:
        # Mirrors the #3 fixture layout synthetically: six ASCII files without
        # a trailing newline and a canonical-claimed manifest referencing them.
        for rel, data in SYNTHETIC_ARTIFACTS.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        return {
            "schema_version": "run_manifest.v1",
            "run_id": "synthetic-fixture",
            "commit": "ca6c960a3c8469acec80e4b5c95056f99aaa5041",
            "run_state": "COMPLETED",
            "trained_on_holdout": False,
            "gold_modified": False,
            "artifacts": [
                {"path": rel, "sha256": hashlib.sha256(data).hexdigest()}
                for rel, data in SYNTHETIC_ARTIFACTS.items()
            ],
        }

    def test_harness_style_fixture_artifacts_are_hash_verified(self) -> None:
        rel_manifest = "harness/tests/fixtures/run_manifest.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._harness_layout(root)
            _write(root, rel_manifest, manifest)
            res = audit_manifests(root)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["artifacts_verified_local"], 6)
            self.assertEqual(res["artifacts_external_unverified"], 0)
            self.assertEqual(res["manifest_classification"][rel_manifest], "instance:canonical-claimed")
            self.assertEqual(res["manifest_roles"][rel_manifest], "test-input")
            self.assertEqual(res["evidence_candidates_checked"], 0)

            first = next(iter(SYNTHETIC_ARTIFACTS))
            (root / first).write_bytes(SYNTHETIC_ARTIFACTS[first] + b"\n")
            tampered = audit_manifests(root)
            self.assertFalse(tampered["ok"])
            self.assertTrue(any("SHA-256 mismatch" in e for e in tampered["errors"]))
            (root / first).write_bytes(SYNTHETIC_ARTIFACTS[first])

            for label, mutate in (
                ("sha256 removed", lambda m: m["artifacts"][1].pop("sha256")),
                ("path removed", lambda m: m["artifacts"][2].pop("path")),
                ("sha256 abbreviated", lambda m: m["artifacts"][3].update(
                    sha256=m["artifacts"][3]["sha256"][:12])),
                ("file deleted reference", lambda m: m["artifacts"][4].update(
                    path="harness/tests/fixtures/artifacts/absent.txt")),
            ):
                with self.subTest(mutation=label):
                    bad = copy.deepcopy(manifest)
                    mutate(bad)
                    _write(root, rel_manifest, bad)
                    self.assertFalse(audit_manifests(root)["ok"], f"'{label}' was accepted")

    def test_test_inputs_are_fully_audited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "harness/tests/fixtures/bad_run_manifest.json",
                   {"run_id": "neg", "trained_on_holdout": "false"})
            _write(root, "tests/ci/fixtures/other_manifest.json", {"run_id": "ok"})
            _write(root, "reports/run_manifest.json", {"run_id": "real"})
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(
                all("harness/tests/fixtures/bad_run_manifest.json" in e for e in res["errors"])
            )
            self.assertEqual(res["manifest_roles"], {
                "harness/tests/fixtures/bad_run_manifest.json": "test-input",
                "reports/run_manifest.json": "evidence-candidate",
                "tests/ci/fixtures/other_manifest.json": "test-input",
            })
            self.assertEqual(res["evidence_candidates_checked"], 1)

    def test_role_requires_fixtures_below_a_tests_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ("fixtures/run_manifest.json", "harness/fixtures/tests/run_manifest.json",
                        "reports/tests_fixtures_manifest.json"):
                _write(root, rel, {"run_id": "x"})
            res = audit_manifests(root)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(set(res["manifest_roles"].values()), {"evidence-candidate"})

    def test_listed_negative_fixture_that_passes_fails_the_audit(self) -> None:
        (rel,) = sorted(NEGATIVE_MANIFEST_FIXTURES)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, rel, {"run_id": "now-valid", "trained_on_holdout": False})
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertEqual(res["negative_fixtures_skipped"], [rel])
            self.assertTrue(any("no longer an adversarial input" in e for e in res["errors"]))

    def test_verified_artifact_outside_inventory_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build").mkdir()
            (root / "build" / "out.txt").write_bytes(METRICS_BYTES)
            _write(root, "reports/run_manifest.json", {
                "run_id": "r",
                "artifacts": [{"path": "build/out.txt", "sha256": METRICS_SHA}],
            })
            ignored = audit_manifests(root, tracked_files=["reports/run_manifest.json"])
            self.assertFalse(ignored["ok"])
            self.assertTrue(
                any("not in the audited file inventory" in e for e in ignored["errors"])
            )
            tracked = audit_manifests(
                root, tracked_files=["reports/run_manifest.json", "build/out.txt"]
            )
            self.assertTrue(tracked["ok"], tracked["errors"])
            self.assertEqual(tracked["artifacts_verified_local"], 1)


class TestInventoryAndFormats(unittest.TestCase):
    def test_manifests_under_excluded_dirs_are_audited_without_git(self) -> None:
        for directory in ("env", "build", "dist", "venv", ".venv", "node_modules"):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rel = f"{directory}/run_manifest.json"
                _write(root, rel, {"run_id": "x", "trained_on_holdout": True})
                res = audit_manifests(root)
                self.assertEqual(res["file_inventory"], "filesystem-walk-all")
                self.assertFalse(res["ok"])
                self.assertTrue(any(rel in e for e in res["errors"]))

    def test_tracked_manifests_under_excluded_dirs_are_audited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = {"run_id": "x", "gold_modified": True}
            _write(root, "build/run_manifest.json", bad)
            _write(root, ".venv/lib/pkg/manifest.json", bad)
            res = audit_manifests(root, tracked_files=["build/run_manifest.json"])
            self.assertEqual(res["file_inventory"], "explicit-tracked-list")
            self.assertFalse(res["ok"])
            self.assertTrue(any("build/run_manifest.json" in e for e in res["errors"]))
            self.assertFalse(any(".venv" in e for e in res["errors"]))

    def test_yaml_and_other_unsupported_manifest_formats_fail(self) -> None:
        for rel in (
            "reports/run_manifest.yaml",
            "reports/run_manifest.yml",
            "experiments/02-mlp/manifests/data.yml",
            "reports/run_manifest.toml",
            "reports/run_manifest.json5",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write(root, rel, "run_id: x\ntrained_on_holdout: false\n")
                res = audit_manifests(root)
                self.assertFalse(res["ok"])
                self.assertEqual(res["manifest_classification"][rel], "unsupported-format")
                self.assertTrue(any("unsupported manifest format" in e for e in res["errors"]))

    def test_non_manifest_yaml_is_not_a_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, ".circleci/config.yml", "version: 2.1\n")
            res = audit_manifests(root)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["manifests_checked"], 0)

    def test_jsonl_manifest_records_are_audited_as_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "data/split_manifest.jsonl",
                   '{"run_id": "a", "trained_on_holdout": false}\n'
                   '{"run_id": "b", "trained_on_holdout": "false"}\n')
            res = audit_manifests(root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("data/split_manifest.jsonl:2" in e for e in res["errors"]))

    def test_jsonl_under_manifests_directory_is_audited_per_record(self) -> None:
        # R27-2: JSONL follows the same candidacy rule as JSON.
        records = '{"run_id": "a", "gold_modified": false}\n{"run_id": "b", "gold_modified": true}\n'
        for rel in (
            "experiments/01/manifests/run.jsonl",
            "experiments/01/manifests/run_manifest.jsonl",
            "data/manifests/splits.jsonl",
            "experiments/01/Manifests/nested/run.jsonl",
            "experiments/01/manifests/run.json",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                content = records if rel.endswith(".jsonl") else {"gold_modified": True}
                _write(root, rel, content)
                res = audit_manifests(root)
                self.assertFalse(res["ok"], f"'{rel}' was accepted")
                self.assertIn(rel, res["manifest_files"])
                self.assertTrue(any(rel in e and "gold_modified" in e for e in res["errors"]))
                if rel.endswith(".jsonl"):
                    self.assertEqual(res["manifest_classification"][rel], "instance:jsonl")
                    self.assertTrue(any(f"{rel}:2" in e for e in res["errors"]))
                    self.assertFalse(any(f"{rel}:1" in e for e in res["errors"]))

    def test_jsonl_outside_manifest_patterns_is_syntax_only(self) -> None:
        # Scope, not certification: reports/*.jsonl is strict-JSONL only.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "reports/eval.jsonl", '{"id": 1}\n')
            res = audit_manifests(root)
            self.assertEqual(res["jsonl_files_checked"], 1)
            self.assertEqual(res["manifests_checked"], 0)

    def test_instance_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "a/provisional_manifest.json",
                   {"schema_version": "x/0.1-provisional", "run_id": "a"})
            _write(root, "a/canonical_manifest.json", {"schema_version": "run_manifest.v1", "run_id": "b"})
            _write(root, "a/legacy_manifest.json", {"generator_seed": 1})
            res = audit_manifests(root)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["manifest_classification"], {
                "a/canonical_manifest.json": "instance:canonical-claimed",
                "a/legacy_manifest.json": "instance:unclassified",
                "a/provisional_manifest.json": "instance:provisional",
            })
            self.assertFalse(res["certifies_integrity"])


GIT = shutil.which("git")
ART_REL = "reports/a.txt"
MANIFEST_REL = "reports/run_manifest.json"
GOLD_MODIFIED = {"run_id": "r2", "gold_modified": True}


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=EngMath CI", "-c", "user.email=ci@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=str(root), capture_output=True, check=True,
    )
    return proc.stdout.decode("utf-8").strip()


def _artifact_manifest(data: bytes, *, must_exist_in_git: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": ART_REL, "sha256": hashlib.sha256(data).hexdigest()}
    if must_exist_in_git:
        entry["must_exist_in_git"] = True
    return {"run_id": "git-evidence", "artifacts": [entry]}


@unittest.skipUnless(GIT, "git CLI required for git index/HEAD evidence tests")
class TestGitEvidence(unittest.TestCase):
    """R27-1/R27-3: tracked vs untracked, index/HEAD vs work tree bytes."""

    def _repo(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        _git(root, "init", "-q")
        # Byte-exact blobs regardless of the developer's global EOL settings.
        _git(root, "config", "core.autocrlf", "false")
        return root

    def _commit(self, root: Path, *paths: str) -> str:
        _git(root, "add", "--", *paths)
        _git(root, "commit", "-q", "--no-verify", "-m", "fixture")
        return _git(root, "rev-parse", "HEAD")

    def _both(self, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        return audit_manifests(root), audit_manifests(root, require_git_snapshot=True)

    def _clone(self, src: Path) -> Path:
        """Clean checkout of src's HEAD (local clone, index flags not copied)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dst = Path(tmp.name) / "clone"
        _git(src, "clone", "-q", "--no-hardlinks", "--config", "core.autocrlf=false",
             str(src), str(dst))
        return dst

    def _assert_head_content_fails(self, root: Path) -> None:
        for res in self._both(self._clone(root)):
            self.assertFalse(res["ok"])
            self.assertTrue(any(MANIFEST_REL in e and "gold_modified" in e for e in res["errors"]))

    def test_tracked_clean_artifact_is_git_blob_evidence(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=True))
        head = self._commit(root, ART_REL, MANIFEST_REL)
        local, strict = self._both(root)
        self.assertTrue(strict["snapshot_verified"])
        self.assertEqual(strict["snapshot_commit"], head)
        self.assertEqual(strict["snapshot_paths_checked"], 2)
        # R27-R2-04: a clean local diagnostic still makes no snapshot claim.
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        self.assertEqual(local["git_head"], head)
        for res in (local, strict):
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["file_inventory"], "git-ls-files")
            self.assertEqual(res["snapshot_issues"], [])
            self.assertEqual(res["warnings"], [])
            (check,) = res["artifact_checks"]
            self.assertEqual(check["status"], "verified-git-blob")
            self.assertEqual(check["git_state"], "clean")
            self.assertEqual(check["git_blob"], _git(root, "rev-parse", f":{ART_REL}"))
            self.assertEqual(res["artifacts_verified_git_blob"], 1)
            self.assertEqual(res["artifacts_verified_local"], 0)

    def test_untracked_must_exist_in_git_fails(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=True))
        self._commit(root, MANIFEST_REL)
        for res in self._both(root):
            self.assertFalse(res["ok"])
            self.assertTrue(any("must_exist_in_git but is not tracked" in e for e in res["errors"]))
            self.assertFalse(res["snapshot_verified"])

    def test_untracked_artifact_without_flag_is_local_only(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=False))
        self._commit(root, MANIFEST_REL)
        local, strict = self._both(root)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        self.assertTrue(any(ART_REL in w and "untracked" in w for w in local["warnings"]))
        self.assertEqual(local["artifact_checks"][0]["status"], "verified-local")
        self.assertEqual(local["artifact_checks"][0]["git_state"], "untracked")
        self.assertFalse(strict["ok"])
        self.assertTrue(any(ART_REL in e and "untracked" in e for e in strict["errors"]))

    def test_worktree_bytes_differing_from_index_fail(self) -> None:
        for must in (True, False):
            with self.subTest(must_exist_in_git=must):
                root = self._repo()
                (root / "reports").mkdir()
                (root / ART_REL).write_bytes(b"old")
                _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=must))
                self._commit(root, ART_REL, MANIFEST_REL)
                (root / ART_REL).write_bytes(b"abc")
                local, strict = self._both(root)
                self.assertFalse(strict["ok"])
                self.assertTrue(any("staged git blob" in e for e in strict["errors"]))
                self.assertFalse(local["snapshot_verified"])
                self.assertEqual(local["artifact_checks"][0]["git_state"], "index-blob-mismatch")
                if must:
                    self.assertFalse(local["ok"])
                else:
                    self.assertTrue(local["ok"], local["errors"])
                    self.assertTrue(any(ART_REL in w for w in local["warnings"]))

    def test_staged_change_not_in_head_fails_snapshot(self) -> None:
        root = self._repo()
        _write(root, MANIFEST_REL, {"run_id": "a"})
        self._commit(root, MANIFEST_REL)
        _write(root, MANIFEST_REL, {"run_id": "b"})
        _git(root, "add", "--", MANIFEST_REL)
        local, strict = self._both(root)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertFalse(strict["ok"])
        self.assertTrue(any("differs from HEAD" in e for e in strict["errors"]))

    def test_dirty_manifest_is_reported_not_certified(self) -> None:
        root = self._repo()
        _write(root, MANIFEST_REL, {"run_id": "a"})
        self._commit(root, MANIFEST_REL)
        _write(root, MANIFEST_REL, {"run_id": "edited"})
        local, strict = self._both(root)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertTrue(any(MANIFEST_REL in w and "work tree" in w for w in local["warnings"]))
        self.assertFalse(strict["ok"])

    def test_staged_manifest_removed_from_disk_fails(self) -> None:
        root = self._repo()
        _write(root, "docs/readme.json", {"x": 1})
        self._commit(root, "docs/readme.json")
        bad_rel = "reports/bad_manifest.json"
        _write(root, bad_rel, {"run_id": "bad", "gold_modified": True})
        _git(root, "add", "--", bad_rel)
        (root / bad_rel).unlink()
        for res in self._both(root):
            self.assertFalse(res["ok"])
            self.assertIn(bad_rel, res["tracked_missing_from_worktree"])
            self.assertTrue(any(bad_rel in e and "absent from the work tree" in e for e in res["errors"]))

    def test_candidate_deleted_from_index_but_in_head_is_not_snapshot(self) -> None:
        root = self._repo()
        _write(root, MANIFEST_REL, {"run_id": "a"})
        bad_rel = "reports/bad_manifest.json"
        _write(root, bad_rel, {"run_id": "bad", "gold_modified": True})
        head = self._commit(root, MANIFEST_REL, bad_rel)
        _git(root, "rm", "-q", "--", bad_rel)
        local, strict = self._both(root)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        self.assertEqual(local["git_head"], head)
        self.assertTrue(any(bad_rel in w and "present in HEAD" in w for w in local["warnings"]))
        self.assertFalse(strict["ok"])
        self.assertTrue(any(bad_rel in e and "present in HEAD" in e for e in strict["errors"]))

    def test_tracked_artifact_absent_and_declared_external_is_not_snapshot(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        manifest = _artifact_manifest(b"abc", must_exist_in_git=False)
        manifest["artifacts"][0]["external"] = True
        _write(root, MANIFEST_REL, manifest)
        self._commit(root, ART_REL, MANIFEST_REL)
        (root / ART_REL).unlink()
        local, strict = self._both(root)
        self.assertTrue(local["ok"], local["errors"])
        self.assertEqual(local["artifact_checks"][0]["status"], "external-unverified")
        self.assertFalse(local["snapshot_verified"])
        self.assertTrue(any(ART_REL in w and "absent from the work tree" in w for w in local["warnings"]))
        self.assertFalse(strict["ok"])

    def _external_repo(self, artifact: bytes, declared: bytes) -> tuple[Path, str]:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(artifact)
        manifest = _artifact_manifest(declared, must_exist_in_git=False)
        manifest["artifacts"][0]["external"] = True
        _write(root, MANIFEST_REL, manifest)
        return root, self._commit(root, ART_REL, MANIFEST_REL)

    def _assert_external_held_not_snapshot(
        self, root: Path, head: str, reason: str, held: list[str]
    ) -> None:
        local, strict = self._both(root)
        self.assertFalse(strict["ok"])
        self.assertFalse(strict["snapshot_verified"])
        self.assertIsNone(strict["snapshot_commit"])
        # The diagnostic may pass, records the discrepancy and claims nothing.
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        self.assertEqual(local["git_head"], head)
        for rel in held:
            self.assertTrue(any(e.startswith(rel) and reason in e for e in strict["errors"]))
            self.assertTrue(any(w.startswith(rel) and reason in w for w in local["warnings"]))
        for res in (local, strict):
            self.assertTrue(any("declared external" in w for w in res["warnings"]))
            self.assertEqual(res["artifacts_external_unverified"], len(res["artifact_checks"]))
            for check in res["artifact_checks"]:
                self.assertEqual(check["git_state"], "held-by-git")
            self.assertEqual(
                sorted(p for c in res["artifact_checks"] for p in c["git_paths"]), sorted(held)
            )

    def test_external_artifact_held_by_head_after_removal_is_not_snapshot(self) -> None:
        # R27-R3-01: after `git rm` the path is only in HEAD; R3 dropped it
        # from the proof and claimed the snapshot even over a mismatching blob.
        for declared in (b"abc", b"xyz"):
            for removal, reason in (
                ("staged", "present in HEAD"), ("unstaged", "absent from the work tree")
            ):
                with self.subTest(head_digest_matches=declared == b"abc", removal=removal):
                    root, head = self._external_repo(b"abc", declared)
                    clean = audit_manifests(root, require_git_snapshot=True)
                    if declared == b"abc":
                        self.assertTrue(clean["snapshot_verified"], clean["errors"])
                        self.assertEqual(clean["artifact_checks"][0]["status"], "verified-git-blob")
                    else:
                        self.assertFalse(clean["ok"])
                        self.assertTrue(any("SHA-256 mismatch" in e for e in clean["errors"]))
                    if removal == "staged":
                        _git(root, "rm", "-q", "--", ART_REL)
                        self.assertEqual(_git(root, "ls-files", "--", ART_REL), "")
                    else:
                        (root / ART_REL).unlink()
                    self._assert_external_held_not_snapshot(root, head, reason, [ART_REL])

    def test_external_artifact_staged_readd_is_judged_against_head(self) -> None:
        # HEAD holds "abc" but the manifest declares "xyz": re-adding matching
        # bytes is a staged change, with or without the file on disk.
        root, head = self._external_repo(b"abc", b"xyz")
        _git(root, "rm", "-q", "--", ART_REL)
        (root / ART_REL).write_bytes(b"xyz")
        _git(root, "add", "--", ART_REL)
        local, strict = self._both(root)
        self.assertFalse(strict["ok"])
        self.assertTrue(any(e.startswith(ART_REL) and "differs from HEAD" in e for e in strict["errors"]))
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertEqual(local["artifact_checks"][0]["status"], "verified-git-blob")
        self.assertEqual(local["artifact_checks"][0]["git_state"], "dirty")
        (root / ART_REL).unlink()
        self._assert_external_held_not_snapshot(root, head, "differs from HEAD", [ART_REL])
        # Positive control: re-adding the HEAD bytes restores the snapshot.
        root, head = self._external_repo(b"abc", b"abc")
        _git(root, "rm", "-q", "--", ART_REL)
        (root / ART_REL).write_bytes(b"abc")
        _git(root, "add", "--", ART_REL)
        strict = audit_manifests(root, require_git_snapshot=True)
        self.assertTrue(strict["ok"], strict["errors"])
        self.assertTrue(strict["snapshot_verified"])
        self.assertEqual(strict["snapshot_commit"], head)
        self.assertEqual(strict["artifact_checks"][0]["git_state"], "clean")

    def test_truly_external_artifact_absent_from_git_keeps_snapshot(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        sha = hashlib.sha256(b"abc").hexdigest()
        # "reports/a" is a name prefix of a tracked file, not a directory in git.
        _write(root, MANIFEST_REL, {"run_id": "remote", "artifacts": [
            {"path": "remote/run.bin", "sha256": sha, "external": True},
            {"path": "reports/a", "sha256": sha, "storage": "private"},
        ]})
        head = self._commit(root, ART_REL, MANIFEST_REL)
        local, strict = self._both(root)
        self.assertTrue(strict["ok"], strict["errors"])
        self.assertTrue(strict["snapshot_verified"])
        self.assertEqual(strict["snapshot_commit"], head)
        self.assertEqual(strict["snapshot_paths_checked"], 1)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        for res in (local, strict):
            self.assertEqual(res["warnings"], [])
            self.assertEqual(res["artifacts_external_unverified"], 2)
            for check in res["artifact_checks"]:
                self.assertEqual(check["git_state"], "absent-from-git")
                self.assertNotIn("git_paths", check)

    def test_external_path_held_as_git_directory_or_case_variant_is_not_snapshot(self) -> None:
        # Analogous inventory gaps: git holds the path as a directory, or
        # with other case (which a case-insensitive checkout reads).
        root = self._repo()
        dir_rel, part_rel = "reports/payload", "reports/payload/part.bin"
        (root / "reports" / "payload").mkdir(parents=True)
        (root / part_rel).write_bytes(b"abc")
        (root / ART_REL).write_bytes(b"abc")
        sha = hashlib.sha256(b"abc").hexdigest()
        _write(root, MANIFEST_REL, {"run_id": "held", "artifacts": [
            {"path": dir_rel, "sha256": sha, "external": True},
            {"path": ART_REL.upper(), "sha256": sha, "external": True},
        ]})
        head = self._commit(root, part_rel, ART_REL, MANIFEST_REL)
        for res in self._both(root):
            self.assertFalse(res["ok"])
            self.assertTrue(any(dir_rel in e and "not a regular file" in e for e in res["errors"]))
        _git(root, "rm", "-q", "--", part_rel, ART_REL)
        self.assertFalse((root / dir_rel).exists())
        self._assert_external_held_not_snapshot(
            root, head, "present in HEAD", [part_rel, ART_REL]
        )

    def test_windows_alias_artifact_paths_are_rejected_before_resolution(self) -> None:
        # R27-R4-01: on Windows these aliases resolved to the HEAD file (SHA
        # mismatch); after `git rm` they became "truly external" and the
        # snapshot was claimed for the same HEAD. The rejection is lexical, so
        # Linux, where the alias names do not exist, fails identically.
        cases = (
            ("reports/payload.bin.", "reports/payload.bin", "payload.bin."),
            ("reports/payload.bin ", "reports/payload.bin", "payload.bin "),
            ("reports/payload./part.bin", "reports/payload/part.bin", "payload."),
            ("reports\\payload.bin.", "reports/payload.bin", "payload.bin."),
            ("reports\\payload.\\part.bin", "reports/payload/part.bin", "payload."),
        )
        for alias, real, component in cases:
            for removal in ("clean", "staged"):
                with self.subTest(alias=alias, removal=removal):
                    root = self._repo()
                    (root / real).parent.mkdir(parents=True, exist_ok=True)
                    (root / real).write_bytes(b"abc")
                    _write(root, MANIFEST_REL, {"run_id": "alias", "artifacts": [{
                        "path": alias, "sha256": hashlib.sha256(b"xyz").hexdigest(),
                        "external": True,
                    }]})
                    head = self._commit(root, real, MANIFEST_REL)
                    if removal == "staged":
                        _git(root, "rm", "-q", "--", real)
                        self.assertEqual(_git(root, "ls-files", "--", real), "")
                    for res in self._both(root):
                        self.assertFalse(res["ok"])
                        # Byte provenance is independent of content validity.
                        # Only the invalid manifest itself is audited here;
                        # the rejected path never enters artifact_checks.
                        strict = res["evidence_mode"] == "git-snapshot"
                        self.assertEqual(res["snapshot_verified"], strict)
                        self.assertEqual(res["snapshot_commit"], head if strict else None)
                        self.assertEqual(res["snapshot_paths_checked"], 1)
                        self.assertFalse(res["certifies_integrity"])
                        self.assertEqual(res["git_head"], head)
                        self.assertEqual(res["artifact_checks"], [])
                        self.assertEqual(len(res["errors"]), 1, res["errors"])
                        error = res["errors"][0]
                        self.assertTrue(error.startswith(
                            f"{MANIFEST_REL}: 'artifacts[0].path' has path component(s) "
                            f"ending in '.' or ' ' ({component!r})"
                        ), error)
                        self.assertIn(repr(alias), error)

    def test_internal_dot_space_and_dot_segment_paths_are_unaffected(self) -> None:
        # R27-R4-01 positive controls: internal '.'/' ', leading-dot names,
        # bare '.' segments and '\\' separators keep their previous behavior.
        local_rel = "reports/run 01.v2/model file.bin"
        remote_rel = "remote/.cache/run 01.v2/model file.bin"
        sha = hashlib.sha256(b"abc").hexdigest()
        root = self._repo()
        (root / local_rel).parent.mkdir(parents=True)
        (root / local_rel).write_bytes(b"abc")
        _write(root, MANIFEST_REL, {"run_id": "portable", "artifacts": [
            {"path": local_rel, "sha256": sha, "must_exist_in_git": True},
            {"path": "./reports\\run 01.v2/./model file.bin", "sha256": sha},
            {"path": remote_rel, "sha256": sha, "external": True},
        ]})
        head = self._commit(root, local_rel, MANIFEST_REL)
        local, strict = self._both(root)
        self.assertTrue(strict["ok"], strict["errors"])
        self.assertTrue(strict["snapshot_verified"])
        self.assertEqual(strict["snapshot_commit"], head)
        self.assertEqual(strict["snapshot_paths_checked"], 2)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertIsNone(local["snapshot_commit"])
        for res in (local, strict):
            self.assertEqual(res["warnings"], [])
            self.assertEqual(
                [(c["path"], c["status"], c["git_state"]) for c in res["artifact_checks"]],
                [(local_rel, "verified-git-blob", "clean"),
                 (local_rel, "verified-git-blob", "clean"),
                 (remote_rel, "external-unverified", "absent-from-git")],
            )
        # The same legitimate name declared external and removed with a
        # staged `git rm` is still held by git (R27-R3-01 preserved).
        root = self._repo()
        (root / local_rel).parent.mkdir(parents=True)
        (root / local_rel).write_bytes(b"abc")
        _write(root, MANIFEST_REL, {"run_id": "held", "artifacts": [
            {"path": local_rel, "sha256": hashlib.sha256(b"xyz").hexdigest(), "external": True},
        ]})
        head = self._commit(root, local_rel, MANIFEST_REL)
        _git(root, "rm", "-q", "--", local_rel)
        self._assert_external_held_not_snapshot(root, head, "present in HEAD", [local_rel])

    def test_candidate_replaced_by_directory_fails(self) -> None:
        # R27-R2-01: the forbidden HEAD bytes were neither inventoried nor
        # reported missing, and the snapshot was claimed with 0 manifests.
        root = self._repo()
        _write(root, MANIFEST_REL, GOLD_MODIFIED)
        head = self._commit(root, MANIFEST_REL)
        (root / MANIFEST_REL).unlink()
        (root / MANIFEST_REL).mkdir()
        local, strict = self._both(root)
        for res in (local, strict):
            self.assertFalse(res["ok"])
            self.assertFalse(res["snapshot_verified"])
            self.assertIsNone(res["snapshot_commit"])
            self.assertEqual(res["git_head"], head)
            self.assertEqual(res["manifests_checked"], 0)
            self.assertEqual(res["snapshot_paths_checked"], 1)
            self.assertIn(MANIFEST_REL, res["tracked_missing_from_worktree"])
            self.assertTrue(any(
                e.startswith(MANIFEST_REL) and "work tree holds a directory" in e
                for e in res["errors"]
            ))
        self.assertTrue(any(
            MANIFEST_REL in e and "a directory in the work tree" in e for e in strict["errors"]
        ))
        self._assert_head_content_fails(root)

    def test_index_flags_hiding_work_tree_bytes_fail_snapshot(self) -> None:
        # R27-R2-02: git diff honours these flags, so R1 claimed the snapshot
        # while auditing benign work tree bytes over a forbidden HEAD blob.
        for flag, tag in (("assume-unchanged", "h"), ("skip-worktree", "S")):
            with self.subTest(flag=flag):
                root = self._repo()
                _write(root, MANIFEST_REL, GOLD_MODIFIED)
                head = self._commit(root, MANIFEST_REL)
                _git(root, "update-index", f"--{flag}", "--", MANIFEST_REL)
                _write(root, MANIFEST_REL, {"run_id": "r2", "gold_modified": False})
                self.assertEqual(_git(root, "ls-files", "-v", "--", MANIFEST_REL)[0], tag)
                self.assertEqual(_git(root, "diff", "--name-only"), "")
                local, strict = self._both(root)
                self.assertFalse(strict["ok"])
                self.assertFalse(strict["snapshot_verified"])
                self.assertIsNone(strict["snapshot_commit"])
                self.assertTrue(any(
                    MANIFEST_REL in e and flag in e and "raw HEAD blob" in e
                    for e in strict["errors"]
                ))
                # The diagnostic audits the work tree bytes and claims nothing.
                self.assertTrue(local["ok"], local["errors"])
                self.assertFalse(local["snapshot_verified"])
                self.assertIsNone(local["snapshot_commit"])
                self.assertEqual(local["git_head"], head)
                self.assertTrue(any(MANIFEST_REL in w and flag in w for w in local["warnings"]))
                self._assert_head_content_fails(root)

    def test_hiding_flag_fails_snapshot_even_with_identical_bytes(self) -> None:
        root = self._repo()
        _write(root, MANIFEST_REL, {"run_id": "a"})
        self._commit(root, MANIFEST_REL)
        _git(root, "update-index", "--assume-unchanged", "--", MANIFEST_REL)
        strict = audit_manifests(root, require_git_snapshot=True)
        self.assertFalse(strict["ok"])
        self.assertEqual(len(strict["snapshot_issues"]), 1)
        self.assertNotIn("raw HEAD blob", strict["snapshot_issues"][0])

    def test_eol_only_difference_is_reported_and_not_snapshot(self) -> None:
        root = self._repo()
        (root / "reports").mkdir()
        (root / MANIFEST_REL).write_bytes(b'{"run_id": "eol"}\n')
        self._commit(root, MANIFEST_REL)
        (root / MANIFEST_REL).write_bytes(b'{"run_id": "eol"}\r\n')
        local, strict = self._both(root)
        self.assertFalse(strict["ok"])
        self.assertFalse(strict["snapshot_verified"])
        self.assertTrue(any(MANIFEST_REL in e and "only in line endings" in e for e in strict["errors"]))
        self.assertTrue(local["ok"], local["errors"])
        self.assertTrue(any("only in line endings" in w for w in local["warnings"]))
        (root / MANIFEST_REL).write_bytes(b'{"run_id": "eol"}\n')
        self.assertTrue(audit_manifests(root, require_git_snapshot=True)["snapshot_verified"])

    def test_candidate_with_non_regular_git_mode_is_not_snapshot(self) -> None:
        root = self._repo()
        rel = "reports/link_manifest.json"
        _write(root, rel, {"run_id": "link"})
        oid = _git(root, "hash-object", "-w", "--", rel)
        _git(root, "update-index", "--add", "--cacheinfo", f"120000,{oid},{rel}")
        _git(root, "commit", "-q", "--no-verify", "-m", "symlink entry")
        self.assertTrue(_git(root, "ls-tree", "HEAD", "--", rel).startswith("120000 "))
        local, strict = self._both(root)
        self.assertFalse(strict["ok"])
        self.assertTrue(any(rel in e and "mode 120000" in e for e in strict["errors"]))
        self.assertFalse(local["snapshot_verified"])
        self.assertTrue(any(rel in w and "mode 120000" in w for w in local["warnings"]))

    def test_clean_clone_of_valid_head_is_snapshot_evidence(self) -> None:
        # Positive control: a clean checkout of a valid HEAD passes both modes.
        root = self._repo()
        (root / "reports").mkdir()
        (root / ART_REL).write_bytes(b"abc")
        _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=True))
        head = self._commit(root, ART_REL, MANIFEST_REL)
        local, strict = self._both(self._clone(root))
        self.assertTrue(strict["ok"], strict["errors"])
        self.assertTrue(strict["snapshot_verified"])
        self.assertEqual(strict["snapshot_commit"], head)
        self.assertEqual(strict["snapshot_paths_checked"], 2)
        self.assertEqual(strict["artifacts_verified_git_blob"], 1)
        self.assertTrue(local["ok"], local["errors"])
        self.assertFalse(local["snapshot_verified"])
        self.assertEqual(local["warnings"], [])


class TestNoGitEvidence(unittest.TestCase):
    def test_without_git_index_snapshot_and_must_exist_in_git_are_unproven(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            (root / ART_REL).write_bytes(b"abc")
            _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=False))
            local = audit_manifests(root)
            self.assertTrue(local["ok"], local["errors"])
            self.assertEqual(local["evidence_mode"], "local-diagnostic")
            self.assertFalse(local["snapshot_verified"])
            self.assertIsNone(local["git_head"])
            strict = audit_manifests(root, require_git_snapshot=True)
            self.assertFalse(strict["ok"])
            self.assertTrue(any("no git index available" in e for e in strict["errors"]))

            _write(root, MANIFEST_REL, _artifact_manifest(b"abc", must_exist_in_git=True))
            flagged = audit_manifests(root)
            self.assertFalse(flagged["ok"])
            self.assertTrue(any("no git index is available to prove it" in e for e in flagged["errors"]))

    def test_simulated_tracked_list_reports_absent_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, MANIFEST_REL, {"run_id": "a"})
            res = audit_manifests(
                root, tracked_files=[MANIFEST_REL, "reports/gone_manifest.json", "docs/x.md"]
            )
            self.assertFalse(res["ok"])
            self.assertEqual(
                res["tracked_missing_from_worktree"], ["docs/x.md", "reports/gone_manifest.json"]
            )
            self.assertEqual(
                [e for e in res["errors"] if "absent from the work tree" in e],
                ["reports/gone_manifest.json: tracked but absent from the work tree; its "
                 "staged/committed content was not audited (restore the file or stage its deletion)"],
            )


if __name__ == "__main__":
    unittest.main()
