"""Testes da CLI validate-run (stdlib unittest). CPU, sem rede."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.schemas import cli  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def run(*args):
    out = io.StringIO()
    code = cli.main(list(args), out=out)
    return code, out.getvalue()


class CliTests(unittest.TestCase):
    def test_exit_codes_distinguish_ok_pending_fail(self):
        self.assertEqual(run("validate-run", str(FIXTURES / "valid" / "run_manifest_completed.json"))[0], cli.EXIT_OK)
        self.assertEqual(run("validate-run", str(FIXTURES / "valid" / "run_manifest_planned.json"))[0], cli.EXIT_PENDENTE)
        self.assertEqual(run("validate-run", str(FIXTURES / "invalid" / "run_manifest_missing_metric.json"))[0], cli.EXIT_FAIL)
        self.assertEqual(len({cli.EXIT_OK, cli.EXIT_PENDENTE, cli.EXIT_FAIL, cli.EXIT_USAGE}), 4)

    def test_json_output(self):
        code, text = run("validate-run", "--format", "json", str(FIXTURES / "invalid" / "run_manifest_missing_hash.json"))
        report = json.loads(text)
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["validator"], "engmath-validate-run/1")
        self.assertEqual(report["error_catalog"], "engmath-validation-errors/1")
        self.assertEqual(report["errors"][0]["code"], "E_MISSING_HASH")
        self.assertEqual(report["errors"][0]["path"], "/config/sha256")

    def test_text_output_names_pending(self):
        code, text = run("validate-run", str(FIXTURES / "valid" / "run_manifest_planned.json"))
        self.assertEqual(code, cli.EXIT_PENDENTE)
        self.assertTrue(text.startswith("PENDENTE "))
        self.assertIn("PENDENTE: run_state=PLANNED", text)

    def test_kind_is_inferred_and_can_be_forced(self):
        spec = str(FIXTURES / "valid" / "experiment_spec.json")
        self.assertEqual(run("validate-run", spec)[0], cli.EXIT_OK)
        self.assertEqual(run("validate-run", "--kind", "experiment_spec", spec)[0], cli.EXIT_OK)
        self.assertEqual(run("validate-run", "--kind", "review", spec)[0], cli.EXIT_FAIL)

    def test_invalid_json_and_missing_file_fail(self):
        self.assertEqual(run("validate-run", str(FIXTURES / "invalid" / "not_json.json"))[0], cli.EXIT_FAIL)
        self.assertEqual(run("validate-run", str(FIXTURES / "nao-existe.json"))[0], cli.EXIT_FAIL)

    def test_overflow_limit_is_fail_not_ok(self):
        text = (FIXTURES / "valid" / "run_manifest_completed.json").read_text(encoding="utf-8")
        self.assertIn('"max_steps": 30', text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overflow.json"
            path.write_text(text.replace('"max_steps": 30', '"max_steps": 1e999'), encoding="utf-8")
            code, out = run("validate-run", "--format", "json", str(path))
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertEqual(json.loads(out)["errors"][0]["code"], "E_INVALID_JSON")

    def test_holdout_collision_is_fail(self):
        doc = json.loads((FIXTURES / "valid" / "run_manifest_completed.json").read_text(encoding="utf-8"))
        doc["dataset"]["files"].append(dict(doc["dataset"]["files"][0], role="holdout"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "collision.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            code, out = run("validate-run", "--format", "json", str(path))
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertIn("E_HOLDOUT_TRAINING", [e["code"] for e in json.loads(out)["errors"]])

    def test_usage_error(self):
        with self.assertRaises(SystemExit) as ctx:
            cli.main([], out=io.StringIO())
        self.assertEqual(ctx.exception.code, cli.EXIT_USAGE)

    def test_module_entrypoint_subprocess(self):
        proc = subprocess.run(
            [sys.executable, "-m", "harness.schemas", "validate-run", "--format", "json",
             str(FIXTURES / "valid" / "review_pass.json")],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["status"], "OK")


if __name__ == "__main__":
    unittest.main()
