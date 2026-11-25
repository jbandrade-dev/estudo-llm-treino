"""Unit tests for provisional scientific & manifest auditor."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_audit_manifests import audit_manifests, validate_manifest_file

REPO_ROOT = _CI_DIR.parents[1]
FIXTURES_DIR = _CI_DIR / "fixtures"


class TestCIAuditManifests(unittest.TestCase):
    def test_real_repo_manifests_audit_passes(self) -> None:
        res = audit_manifests(REPO_ROOT)
        self.assertTrue(res["ok"], f"Repo manifest audit failed: {res['errors']}")
        self.assertTrue(res["provisional"])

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


if __name__ == "__main__":
    unittest.main()
