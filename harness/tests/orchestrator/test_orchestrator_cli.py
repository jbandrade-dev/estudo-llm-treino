"""CLI do orquestrador: códigos de saída, saída determinística e ausência de --apply."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orch_helpers import BASE, EXEC, NOW, base_scenario, issue

ROOT = Path(__file__).resolve().parents[3]
from harness.orchestrator import cli  # noqa: E402


def run(*argv):
    out = io.StringIO()
    code = cli.main(list(argv), out=out)
    return code, out.getvalue()


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fx = os.path.join(self.tmp.name, "s.json")
        with open(self.fx, "w", encoding="utf-8") as fh:
            json.dump(base_scenario(issue(7)), fh)

    def test_list_ready_json_and_table(self):
        code, out = run("list-ready", "--fixture", self.fx, "--now", NOW, "--gates-verified", "7", "--format", "json")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(json.loads(out)["ready"], [7])
        code, out = run("list-ready", "--fixture", self.fx, "--now", NOW)
        self.assertIn("UNVERIFIED", out)
        self.assertIn("ready: (nenhuma)", out)

    def test_claim_dry_run_and_refusal_codes(self):
        base = ["claim", "7", "--fixture", self.fx, "--now", NOW, "--executor", EXEC, "--coordinator", "GPT-6.2",
                "--base-sha", BASE, "--branch", "issue/7-orquestrador", "--timestamp", "2026-11-28T15:37:59Z"]
        code, out = run(*base, "--gates-verified", "7")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("claim_id=de29e29a0399", out)
        self.assertIn("NÃO postado", out)
        code, out = run(*base)  # gate não verificado
        self.assertEqual(code, cli.EXIT_BLOCKED)
        self.assertTrue(out.startswith("RECUSADO"))

    def test_usage_errors(self):
        self.assertEqual(run("list-ready", "--fixture", self.fx, "--now", "ontem")[0], cli.EXIT_USAGE)
        with self.assertRaises(SystemExit):
            run("claim", "7", "--fixture", self.fx, "--now", NOW)  # faltam argumentos
        with self.assertRaises(SystemExit):
            run("list-ready", "--fixture", self.fx, "--now", NOW, "--apply")  # --apply não existe no MVP

    def test_incomplete_listing_exit_code(self):
        scn = base_scenario(issue(7))
        scn["incomplete"] = True
        with open(self.fx, "w", encoding="utf-8") as fh:
            json.dump(scn, fh)
        code, out = run("list-ready", "--fixture", self.fx, "--now", NOW, "--gates-verified", "7")
        self.assertEqual(code, cli.EXIT_ADAPTER)
        self.assertIn("LEITURA INCOMPLETA", out)

    def test_module_entrypoint_runs_offline(self):
        env = dict(os.environ)
        for k in ("GITHUB_TOKEN", "GH_TOKEN"):
            env.pop(k, None)
        proc = subprocess.run([sys.executable, "-m", "harness.orchestrator", "list-ready", "--fixture", self.fx,
                               "--now", NOW, "--format", "json"], cwd=str(ROOT), capture_output=True, text=True,
                              env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["issues"][0]["number"], 7)


if __name__ == "__main__":
    unittest.main()
