"""CLI `python -m harness.compute` (#8): códigos de saída 0 / 1 (recusado) / 3 (bloqueado), sem rede."""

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

from tests.compute.helpers import AUTH, CPU_JOB, GPU_JOB, auth, job  # noqa: E402

from harness.compute import cli  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name, obj):
        p = self.dir / name
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
        return str(p)

    def call(self, *argv):
        out = io.StringIO()
        code = cli.main(list(argv), out=out)
        return code, out.getvalue()


class TestCLI(Base):
    def test_cpu_preflight_pass(self):
        code, out = self.call("preflight", "--job", self.write("j.json", CPU_JOB), "--authorization",
                              self.write("a.json", AUTH), "--workdir", str(self.dir), "--format", "json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["status"], "PASS")

    def test_without_authorization_refused(self):
        code, out = self.call("preflight", "--job", self.write("j.json", CPU_JOB))
        self.assertEqual(code, cli.EXIT_REFUSED)
        self.assertIn("E_NO_AUTHORIZATION", out)

    def test_run_manifest_accepted_as_authorization(self):
        manifest = json.loads((ROOT / "harness/tests/fixtures/valid/run_manifest_planned.json").read_text())
        code, out = self.call("check-budget", "--job", self.write("j.json", job(steps=12, tokens=48)),
                              "--authorization", self.write("m.json", manifest))
        self.assertEqual(code, 0, out)

    def test_over_budget_refused(self):
        code, out = self.call("check-budget", "--job", self.write("j.json", job(steps=31)),
                              "--authorization", self.write("a.json", AUTH))
        self.assertEqual(code, cli.EXIT_REFUSED)
        self.assertIn("E_OVER_BUDGET", out)

    def test_kaggle_without_credential_blocked(self):
        env_keys = ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR", "HOME")
        saved = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ.pop(k, None)
            os.environ["HOME"] = str(self.dir)
            kj = job(GPU_JOB, device="kaggle")
            code, out = self.call("preflight", "--job", self.write("j.json", kj), "--authorization",
                                  self.write("a.json", auth(gpu_authorized=True, max_seconds=1800, max_tokens=10 ** 6)),
                                  "--quota-seconds", "7200")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(code, cli.EXIT_BLOCKED, out)
        self.assertIn("E_CREDENTIAL_MISSING", out)

    def test_invalid_quota_and_bad_json_refused(self):
        for q in ("nan", "-1", "inf"):
            with self.subTest(q=q):
                code, out = self.call("preflight", "--job", self.write("j.json", CPU_JOB), "--authorization",
                                      self.write("a.json", AUTH), "--quota-seconds", q)
                self.assertEqual(code, cli.EXIT_REFUSED)
        code, out = self.call("check-budget", "--job", self.write("dup.json", '{"steps":1,"steps":2}'),
                              "--authorization", self.write("a.json", AUTH))
        self.assertEqual(code, cli.EXIT_REFUSED)
        self.assertIn("E_INPUT", out)
        code, out = self.call("check-budget", "--job", self.write("nan.json", '{"seconds": NaN}'),
                              "--authorization", self.write("a.json", AUTH))
        self.assertEqual(code, cli.EXIT_REFUSED)

    def test_unknown_device_in_preflight_refused(self):
        code, out = self.call("preflight", "--job", self.write("j.json", job(device="tpu")),
                              "--authorization", self.write("a.json", AUTH))
        self.assertEqual(code, cli.EXIT_REFUSED)

    def test_smoke_writes_report(self):
        out_path = self.dir / "smoke.json"
        code, out = self.call("smoke", "--out", str(out_path))
        self.assertEqual(code, 0, out)
        rep = json.loads(out_path.read_text())
        self.assertEqual(rep["status"], "PASS")
        self.assertEqual(rep["schema_version"], "compute_smoke/1")

    def test_verify_hf_checkpoint(self):
        d = self.dir / "checkpoint-5"
        d.mkdir()
        code, _ = self.call("verify-hf-checkpoint", str(d))
        self.assertEqual(code, cli.EXIT_REFUSED)
        for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"):
            (d / f).write_bytes(b"x")
        (d / "trainer_state.json").write_text('{"global_step": 5}')
        code, out = self.call("verify-hf-checkpoint", str(d), "--format", "json")
        self.assertEqual(code, 0, out)

    def test_module_entrypoint_subprocess(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run([sys.executable, "-m", "harness.compute", "smoke"], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("PASS"))


if __name__ == "__main__":
    unittest.main()
