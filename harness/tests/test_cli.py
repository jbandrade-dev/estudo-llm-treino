"""Testes da CLI validate-run (stdlib unittest). CPU, sem rede."""

import io
import json
import os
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

    def _ascii_subprocess(self, doc_text, fmt):
        """Roda a CLI com stdout ASCII estrito: qualquer caractere não ASCII na saída viraria UnicodeEncodeError."""
        env = dict(os.environ, PYTHONIOENCODING="ascii", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONUTF8", None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            path.write_text(doc_text, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "harness.schemas", "validate-run", "--format", fmt, str(path)],
                cwd=str(ROOT), env=env, capture_output=True, timeout=60,
            )
        self.assertEqual(proc.stderr, b"")  # sem traceback
        return proc.returncode, proc.stdout.decode("ascii")  # falha se não for ASCII puro

    def _manifest_with(self, old, new):
        text = (FIXTURES / "valid" / "run_manifest_completed.json").read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, old)
        return text.replace(old, new)

    def test_surrogate_report_is_structured_json_on_ascii_stdout(self):
        """F07/R2-02: surrogate isolado em chave desconhecida ou métrica dá exit 1 e JSON parseável, não traceback."""
        cases = [
            ('"issue": 3,', '"issue": 3, "\\ud800": 1,', "/\ud800"),
            ('"metric_a",\n    "metric_b"\n  ],\n  "observed"', '"\\ud800",\n    "metric_b"\n  ],\n  "observed"',
             "/metrics_planned/0"),
            ('"fixture: sem autorização real"', '"\\ud800"', "/authorization/source"),
            ('"x-provisional": true,', '"x-provisional": true, "x-note": "\\udfff",', "/x-note"),
        ]
        for old, new, pointer in cases:
            with self.subTest(pointer):
                code, out = self._ascii_subprocess(self._manifest_with(old, new), "json")
                self.assertEqual(code, cli.EXIT_FAIL)
                report = json.loads(out)
                self.assertEqual(report["status"], "FAIL")
                self.assertIn(("E_INVALID_UNICODE", pointer), [(e["code"], e["path"]) for e in report["errors"]])

    def test_surrogate_report_in_text_format_on_ascii_stdout(self):
        code, out = self._ascii_subprocess(self._manifest_with('"issue": 3,', '"issue": 3, "\\ud800": 1,'), "text")
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertTrue(out.startswith("FAIL "))
        self.assertIn("E_INVALID_UNICODE /\\ud800", out)

    def test_common_error_keeps_unicode_through_ascii_stdout(self):
        """Mensagens em português (não ASCII) saem escapadas e voltam idênticas no parse; nada se perde."""
        code, out = self._ascii_subprocess(
            (FIXTURES / "invalid" / "run_manifest_missing_hash.json").read_text(encoding="utf-8"), "json")
        self.assertEqual(code, cli.EXIT_FAIL)
        err = json.loads(out)["errors"][0]
        self.assertEqual((err["code"], err["path"]), ("E_MISSING_HASH", "/config/sha256"))
        self.assertEqual(err["message"], "campo obrigatório ausente: sha256")
        code, out = self._ascii_subprocess(
            self._manifest_with('"fixture: sem autorização real"', '"fixture \\ud83d\\ude00 válido"'), "json")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(json.loads(out)["errors"], [])

    def test_extreme_exponent_is_structured_fail_and_zero_is_ok(self):
        """R3-01: expoente além do limite de Decimal (ambos os sinais) dá exit 1 estruturado; zero com ele dá OK."""
        nines = "9" * 40
        for token in ("1e" + nines, "1e-" + nines, "-1E+" + nines):
            for fmt in ("json", "text"):
                with self.subTest(token=token[:4], fmt=fmt):
                    code, out = self._ascii_subprocess(self._manifest_with('"max_cost": 0', '"max_cost": ' + token), fmt)
                    self.assertEqual(code, cli.EXIT_FAIL)
                    if fmt == "json":
                        report = json.loads(out)
                        self.assertEqual(report["status"], "FAIL")
                        self.assertEqual([e["code"] for e in report["errors"]], ["E_INVALID_JSON"])
                    else:
                        self.assertTrue(out.startswith("FAIL "))
                        self.assertIn("E_INVALID_JSON /:", out)
        for token in ("0e" + nines, "0e-" + nines, "-0.0E+" + nines):
            for fmt in ("json", "text"):
                with self.subTest(token=token[:5], fmt=fmt):
                    code, out = self._ascii_subprocess(self._manifest_with('"max_cost": 0', '"max_cost": ' + token), fmt)
                    self.assertEqual(code, cli.EXIT_OK)
                    if fmt == "json":
                        self.assertEqual((json.loads(out)["status"], json.loads(out)["errors"]), ("OK", []))
                    else:
                        self.assertTrue(out.startswith("OK "))

    def test_in_process_writer_never_raises_on_surrogate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            path.write_text(self._manifest_with('"issue": 3,', '"issue": 3, "\\ud800": 1,'), encoding="utf-8")
            for fmt in ("json", "text"):
                with self.subTest(fmt):
                    code, out = run("validate-run", "--format", fmt, str(path))
                    self.assertEqual(code, cli.EXIT_FAIL)
                    self.assertTrue(out.isascii() if fmt == "json" else "\\ud800" in out)


if __name__ == "__main__":
    unittest.main()
