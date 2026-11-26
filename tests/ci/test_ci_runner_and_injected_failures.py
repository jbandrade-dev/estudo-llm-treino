"""End-to-end tests for ci_runner discovery, check registration, and injected failures."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

import ci_runner
from ci_runner import format_markdown_summary, main as ci_runner_main, run_ci

VALID_WORKFLOW = (Path(__file__).resolve().parents[2] / ".circleci" / "config.yml").read_text(encoding="utf-8")


def _build_clean_synthetic_repo(root: Path) -> None:
    """Create a minimal valid repository mirroring EngMath layout."""
    wf = root / ".circleci" / "config.yml"
    wf.parent.mkdir(parents=True)
    wf.write_text(VALID_WORKFLOW, encoding="utf-8")

    (root / "docs").mkdir()
    (root / "docs" / "SPEC.md").write_text("# Spec\n", encoding="utf-8")
    (root / "README.md").write_text("# Repo\nSee [Spec](docs/SPEC.md).\n", encoding="utf-8")

    (root / "engmath").mkdir()
    (root / "engmath" / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")

    # Legacy root unittest file (preserving existing tests)
    (root / "tests").mkdir()
    (root / "tests" / "test_legacy_engmath.py").write_text(
        "\n".join(
            [
                "import os",
                "import unittest",
                "import engmath",
                "",
                "class TestLegacy(unittest.TestCase):",
                "    def test_legacy_contract_and_cpu_env(self):",
                "        self.assertEqual(engmath.VALUE, 42)",
                "        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')",
                "        self.assertEqual(os.environ.get('ENGMATH_CPU_ONLY'), '1')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # New slice test inside hyphenated experiment directory (experiments/02-mlp/tests/)
    slice_src = root / "experiments" / "02-mlp" / "src"
    slice_src.mkdir(parents=True)
    (slice_src / "mlp_helper.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")

    slice_tests = root / "experiments" / "02-mlp" / "tests"
    slice_tests.mkdir(parents=True)
    (slice_tests / "test_mlp_smoke.py").write_text(
        "\n".join(
            [
                "import unittest",
                "from mlp_helper import add",
                "",
                "class TestMLPSlice(unittest.TestCase):",
                "    def test_add(self):",
                "        self.assertEqual(add(2, 3), 5)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Valid provisional manifest with verified local artifact SHA-256
    metrics = root / "reports" / "smoke_metrics.txt"
    metrics.parent.mkdir(parents=True)
    metrics.write_bytes(b"ok=1\n")
    digest = hashlib.sha256(b"ok=1\n").hexdigest()
    (root / "reports" / "run_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "engmath-run-manifest/0.1-provisional",
                "provisional": True,
                "run_id": "smoke-001",
                "run_state": "COMPLETED",
                "review_verdict": "PASS",
                "promotion": "NO-GO",
                "trained_on_holdout": False,
                "gold_modified": False,
                # No must_exist_in_git: this synthetic tree has no git index
                # to prove it (see test_ci_audit_manifests.TestGitEvidence).
                "artifact_hashes": {
                    "metrics": {
                        "path": "reports/smoke_metrics.txt",
                        "sha256": digest,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


class TestCIRunnerAndInjectedFailures(unittest.TestCase):
    def test_clean_synthetic_repo_passes_and_registers_checks_with_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _build_clean_synthetic_repo(root)

            report_path = Path(tmp) / "out" / "ci-report.json"
            summary_path = Path(tmp) / "out" / "summary.md"

            rc = ci_runner_main(
                [
                    "--repo-root",
                    str(root),
                    "--mode",
                    "all",
                    "--report",
                    str(report_path),
                    "--markdown-summary",
                    str(summary_path),
                    "--local-diagnostic",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["overall_status"], "PASS")
            self.assertRegex(report["report_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(report["evidence_mode"], "local-diagnostic")
            manifests = next(c for c in report["checks"] if c["name"] == "audit:manifests-scientific")
            # Without git the PASS is a work-tree diagnostic, never a snapshot claim.
            self.assertFalse(manifests["details"]["snapshot_verified"])
            self.assertIsNone(manifests["details"]["snapshot_commit"])
            self.assertTrue(manifests["details"]["warnings"])
            self.assertIn("not a git snapshot verification", summary_path.read_text(encoding="utf-8"))

            check_names = {c["name"] for c in report["checks"]}
            self.assertIn("audit:workflow-and-security-policy", check_names)
            self.assertIn("audit:markdown-links", check_names)
            self.assertIn("audit:manifests-scientific", check_names)
            self.assertIn("unittest:legacy:tests-root", check_names)
            self.assertIn("unittest:slice:experiments/02-mlp/tests", check_names)

            md = format_markdown_summary(report)
            self.assertIn("EngMath CPU CI Summary", md)
            self.assertIn("unittest:slice:experiments/02-mlp/tests", md)

            legacy = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(
                legacy["details"]["modules"],
                {"tests/test_legacy_engmath.py": {"collected": 1, "positive": 1}},
            )

    def test_default_mode_requires_git_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            report = run_ci(root, mode="audit")
            self.assertEqual(report["evidence_mode"], "git-snapshot")
            by_name = {c["name"]: c for c in report["checks"]}
            manifests = by_name["audit:manifests-scientific"]
            self.assertEqual(manifests["status"], "FAIL")
            self.assertTrue(any("no git index available" in e for e in manifests["errors"]))
            self.assertEqual(run_ci(root, mode="audit", local_diagnostic=True)["overall_status"], "PASS")

    def test_nested_experiment_reference_failure_is_discovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            d = root / "experiments/03-pinn/reference/tests"
            d.mkdir(parents=True)
            (d / "test_nested.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_fail(self): self.fail('injected')\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            checks = {c["name"]: c["status"] for c in report["checks"]}
            self.assertEqual(checks["unittest:slice:experiments/03-pinn/reference/tests"], "FAIL")
            self.assertEqual(report["overall_status"], "FAIL")

    def test_all_skipped_target_fails_and_records_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/test_legacy_engmath.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    @unittest.skip('missing dependency')\n    def test_skip(self): pass\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            item = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(report["overall_status"], "FAIL")
            self.assertEqual(item["status"], "FAIL")
            self.assertEqual(item["details"]["tests_run"], 1)
            self.assertEqual(item["details"]["tests_skipped"], 1)
            self.assertEqual(item["details"]["tests_executed"], 0)

    def test_partial_skip_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/test_legacy_engmath.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    @unittest.skip('optional')\n    def test_skip(self): pass\n    def test_pass(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            item = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(item["status"], "PASS")
            self.assertEqual(item["details"]["tests_skipped"], 1)
            self.assertEqual(item["details"]["tests_executed"], 1)

    def test_all_expected_failure_target_fails_and_records_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/test_legacy_engmath.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n"
                "    @unittest.expectedFailure\n    def test_a(self): self.assertEqual(1, 2)\n"
                "    @unittest.expectedFailure\n    def test_b(self): self.assertEqual(1, 3)\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            item = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(report["overall_status"], "FAIL")
            self.assertEqual(item["status"], "FAIL")
            self.assertEqual(item["details"]["exit_code"], 0)
            self.assertEqual(item["details"]["tests_run"], 2)
            self.assertEqual(item["details"]["tests_executed"], 2)
            self.assertEqual(item["details"]["tests_expected_failures"], 2)
            self.assertEqual(item["details"]["tests_positive"], 0)

    def test_mixed_expected_failure_skip_and_pass_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/test_legacy_engmath.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n"
                "    @unittest.expectedFailure\n    def test_xfail(self): self.assertEqual(1, 2)\n"
                "    @unittest.skip('optional')\n    def test_skip(self): pass\n"
                "    def test_pass(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            item = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(item["status"], "PASS")
            self.assertEqual(item["details"]["tests_run"], 3)
            self.assertEqual(item["details"]["tests_skipped"], 1)
            self.assertEqual(item["details"]["tests_expected_failures"], 1)
            self.assertEqual(item["details"]["tests_positive"], 1)

    def test_expected_failure_target_cannot_satisfy_non_empty_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            for rel in ("tests/test_legacy_engmath.py", "experiments/02-mlp/tests/test_mlp_smoke.py"):
                (root / rel).write_text(
                    "import unittest\nclass T(unittest.TestCase):\n"
                    "    @unittest.expectedFailure\n    def test_x(self): self.fail('x')\n",
                    encoding="utf-8",
                )
            report = run_ci(root, mode="tests")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(by_name["unittest:discovery-non-empty"]["status"], "FAIL")
            self.assertEqual(by_name["unittest:discovery-non-empty"]["details"]["total_tests_run"], 0)

    def test_wrong_test_filename_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/x_test.py").write_text("raise RuntimeError('not run')\n", encoding="utf-8")
            report = run_ci(root, mode="tests")
            self.assertEqual(report["overall_status"], "FAIL")
            self.assertIn("unittest:filename-convention", [c["name"] for c in report["checks"]])

    def test_misnamed_test_modules_are_detected_anywhere(self):
        for rel in (
            "tests/x_tests.py",
            "experiments/02-mlp/tests/mlp_tests.py",
            "tools/x_tests.py",
            "tests/Test_Foo.py",
            "tests/tests.py",
            "tests/test-foo.py",
            "harness/tests/test_eval.PY",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _build_clean_synthetic_repo(root)
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("raise RuntimeError('not run')\n", encoding="utf-8")
                report = run_ci(root, mode="tests")
                by_name = {c["name"]: c for c in report["checks"]}
                self.assertEqual(report["overall_status"], "FAIL")
                self.assertIn(rel, by_name["unittest:filename-convention"]["details"]["misnamed"])

    def test_conforming_but_undiscovered_test_module_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            orphan = root / "notebooks" / "test_orphan.py"
            orphan.parent.mkdir(parents=True)
            orphan.write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): self.fail('never run')\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="tests")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(report["overall_status"], "FAIL")
            self.assertEqual(
                by_name["unittest:filename-convention"]["details"]["undiscovered"],
                ["notebooks/test_orphan.py"],
            )

    def test_conforming_layout_has_no_convention_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests" / "latest_helpers.py").write_text("X = 1\n", encoding="utf-8")
            report = run_ci(root, mode="tests")
            self.assertNotIn("unittest:filename-convention", [c["name"] for c in report["checks"]])
            self.assertEqual(report["overall_status"], "PASS")

    def test_modules_without_positive_tests_fail_despite_sibling(self):
        # R27-6: each case adds a module next to a passing sibling module, in
        # a files-mode target (tests/) and a discover-mode target.
        cases = {
            "empty load_tests hides a failing test": (
                "import unittest\nclass T(unittest.TestCase):\n"
                "    def test_x(self): self.fail('hidden')\n"
                "def load_tests(loader, tests, pattern):\n    return unittest.TestSuite()\n",
                0,
            ),
            "pytest-style function only": ("def test_x():\n    assert False\n", 0),
            "whole module skipped": (
                "import unittest\nraise unittest.SkipTest('optional dependency')\n", 0,
            ),
            "all tests skipped": (
                "import unittest\nclass T(unittest.TestCase):\n"
                "    @unittest.skip('x')\n    def test_x(self): pass\n",
                1,
            ),
        }
        targets = {
            "tests/test_hidden.py": "unittest:legacy:tests-root",
            "experiments/02-mlp/tests/test_hidden.py": "unittest:slice:experiments/02-mlp/tests",
        }
        for label, (source, collected) in cases.items():
            for rel, target in targets.items():
                with self.subTest(case=label, rel=rel), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _build_clean_synthetic_repo(root)
                    (root / rel).write_text(source, encoding="utf-8")
                    report = run_ci(root, mode="tests")
                    item = next(c for c in report["checks"] if c["name"] == target)
                    self.assertEqual(item["status"], "FAIL")
                    self.assertGreater(item["details"]["tests_positive"], 0)
                    self.assertEqual(item["details"]["modules"][rel]["positive"], 0)
                    if label != "whole module skipped":
                        self.assertEqual(item["details"]["modules"][rel]["collected"], collected)
                    self.assertTrue(any(f"test module '{rel}'" in e for e in item["errors"]))

    def test_legitimate_load_tests_and_declared_modules_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests/test_hooked.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n"
                "    def test_x(self): self.assertTrue(True)\n"
                "def load_tests(loader, tests, pattern):\n    return tests\n",
                encoding="utf-8",
            )
            (root / "tests/test_empty.py").write_text(
                "def load_tests(loader, tests, pattern):\n    return tests\n", encoding="utf-8"
            )
            report = run_ci(root, mode="tests")
            item = next(c for c in report["checks"] if c["name"] == "unittest:legacy:tests-root")
            self.assertEqual(item["status"], "FAIL")
            self.assertEqual(item["details"]["modules"]["tests/test_hooked.py"]["positive"], 1)
            with mock.patch.dict(
                ci_runner.TEST_MODULES_WITHOUT_POSITIVE_TESTS,
                {"tests/test_empty.py": "synthetic declared module"},
            ):
                declared = run_ci(root, mode="tests")
            self.assertEqual(declared["overall_status"], "PASS")

    def test_injected_failing_legacy_test_breaks_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "tests" / "test_legacy_engmath.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_fail(self): self.assertEqual(1, 2)\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="all", local_diagnostic=True)
            self.assertEqual(report["overall_status"], "FAIL")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(by_name["unittest:legacy:tests-root"]["status"], "FAIL")

    def test_injected_failing_slice_test_breaks_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "experiments" / "02-mlp" / "tests" / "test_mlp_smoke.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_fail(self): self.fail('injected')\n",
                encoding="utf-8",
            )
            report = run_ci(root, mode="all", local_diagnostic=True)
            self.assertEqual(report["overall_status"], "FAIL")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(
                by_name["unittest:slice:experiments/02-mlp/tests"]["status"], "FAIL"
            )

    def test_injected_broken_link_breaks_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "README.md").write_text(
                "# Repo\n[Broken](docs/NON_EXISTENT.md)\n", encoding="utf-8"
            )
            report = run_ci(root, mode="all", local_diagnostic=True)
            self.assertEqual(report["overall_status"], "FAIL")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(by_name["audit:markdown-links"]["status"], "FAIL")

    def test_injected_manifest_violation_breaks_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            (root / "reports" / "run_manifest.json").write_text(
                json.dumps({"run_id": "bad", "trained_on_holdout": True}),
                encoding="utf-8",
            )
            report = run_ci(root, mode="all", local_diagnostic=True)
            self.assertEqual(report["overall_status"], "FAIL")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(by_name["audit:manifests-scientific"]["status"], "FAIL")

    def test_injected_kaggle_push_workflow_breaks_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_clean_synthetic_repo(root)
            wf = root / ".circleci" / "config.yml"
            wf.write_text(
                VALID_WORKFLOW.replace("python scripts/kaggle_ops.py selftest", "kaggle kernels push -p notebooks/"),
                encoding="utf-8",
            )
            report = run_ci(root, mode="all", local_diagnostic=True)
            self.assertEqual(report["overall_status"], "FAIL")
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(
                by_name["audit:workflow-and-security-policy"]["status"], "FAIL"
            )


if __name__ == "__main__":
    unittest.main()
