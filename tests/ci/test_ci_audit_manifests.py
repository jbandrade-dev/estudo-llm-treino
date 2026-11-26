"""Unit tests for provisional scientific & manifest auditor."""

from __future__ import annotations

import copy
import hashlib
import json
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
]


def _artifact_alias(m: dict[str, Any]) -> None:
    entry = m["artifact_hashes"]["metrics"]
    entry["Path"] = entry.pop("path")
    entry["SHA256"] = entry.pop("sha256")


M3_DICT_MUTATIONS.append(("artifact key aliases Path/SHA256", _artifact_alias))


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
                                "must_exist_in_git": True,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ok_res = audit_manifests(root)
            self.assertTrue(ok_res["ok"], f"Expected matching SHA-256 to pass: {ok_res['errors']}")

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


if __name__ == "__main__":
    unittest.main()
