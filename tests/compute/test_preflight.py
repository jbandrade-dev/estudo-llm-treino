"""Preflight (#8): adaptadores CPU/CUDA/Kaggle dry-run, VRAM/disco/quota, credencial ausente => BLOCKED."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.compute.helpers import CPU_JOB, GB, GPU_JOB, FakeTorch, auth, job  # noqa: E402

from harness.compute import adapters, preflight  # noqa: E402
from harness.schemas import validate as run_validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SECRET = "kgat_0123456789abcdef-NAO-DEVE-VAZAR"


def codes(rep, key="errors"):
    return {e["code"] for e in rep[key]}


def gpu_auth(**over):
    base = dict(gpu_authorized=True, max_seconds=1800, max_tokens=10 ** 6)
    base.update(over)
    return auth(**base)


def cuda(env=None, **kw):
    return adapters.CudaAdapter(env={} if env is None else env, torch_module=FakeTorch(**kw), disk_free=50 * GB)


def kaggle_job(**over):
    return job(GPU_JOB, device="kaggle", **over)


class TestCPU(unittest.TestCase):
    def test_cpu_pass_and_fragments_validate_as_run_manifest(self):
        rep = preflight.run_preflight(job(), auth(), adapters.CPUAdapter(disk_free=10 * GB))
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertTrue(rep["dry_run"])
        manifest = json.loads((ROOT / "harness/tests/fixtures/valid/run_manifest_planned.json").read_text())
        manifest.update(rep["run_manifest_fragments"])
        manifest["issue"] = 8
        res = run_validate.validate_document(manifest)
        self.assertEqual(res["status"], run_validate.STATUS_PENDENTE, res["errors"])

    def test_disk_insufficient_refused_and_unknown_blocked(self):
        rep = preflight.run_preflight(job(checkpoint_bytes=GB), auth(), adapters.CPUAdapter(disk_free=2 * GB))
        self.assertIn("E_DISK_INSUFFICIENT", codes(rep))
        self.assertEqual(rep["status"], "REFUSED")
        unknown = adapters.CPUAdapter()
        unknown.probe = lambda: {"device": "cpu", "facts": {"disk_free_bytes": None}, "blockers": [], "warnings": []}
        rep = preflight.run_preflight(job(), auth(), unknown)
        self.assertEqual(rep["status"], "BLOCKED")
        self.assertIn("E_DISK_UNKNOWN", codes(rep))

    def test_device_mismatch_refused(self):
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), adapters.CPUAdapter(disk_free=10 * GB))
        self.assertIn("E_DEVICE_MISMATCH", codes(rep))

    def test_no_fragments_unless_pass(self):
        rep = preflight.run_preflight(job(), None, adapters.CPUAdapter(disk_free=10 * GB))
        self.assertEqual(rep["status"], "REFUSED")
        self.assertNotIn("run_manifest_fragments", rep)

    def test_missing_checkpoint_size_is_warning_not_pass_blocker(self):
        j = job()
        del j["checkpoint_bytes"]
        rep = preflight.run_preflight(j, auth(), adapters.CPUAdapter(disk_free=10 * GB))
        self.assertEqual(rep["status"], "PASS")
        self.assertIn("W_CHECKPOINT_SIZE_UNKNOWN", codes(rep, "warnings"))


class TestCuda(unittest.TestCase):
    def test_measured_gpu_pass_records_cuda_hardware(self):
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), cuda())
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertTrue(rep["facts"]["vram_measured"])
        self.assertEqual(rep["run_manifest_fragments"]["hardware"], {"device": "cuda", "description": "Fake RTX"})
        self.assertTrue(rep["run_manifest_fragments"]["authorization"]["gpu_authorized"])

    def test_vram_insufficient_refused(self):
        rep = preflight.run_preflight(job(GPU_JOB, estimated_vram_bytes=7 * GB), gpu_auth(), cuda(free=6 * GB))
        self.assertEqual(rep["status"], "REFUSED")
        self.assertIn("E_VRAM_INSUFFICIENT", codes(rep))

    def test_vram_estimate_required_for_gpu(self):
        j = job(GPU_JOB)
        del j["estimated_vram_bytes"]
        self.assertIn("E_VRAM_ESTIMATE_MISSING", codes(preflight.run_preflight(j, gpu_auth(), cuda())))

    def test_bf16_not_presumed(self):
        rep = preflight.run_preflight(job(GPU_JOB, dtype="bf16"), gpu_auth(), cuda(bf16=False))
        self.assertIn("E_DTYPE_UNSUPPORTED", codes(rep))
        rep = preflight.run_preflight(job(GPU_JOB, dtype="bf16"), gpu_auth(), cuda(bf16=True))
        self.assertEqual(rep["status"], "PASS")

    def test_cpu_only_environment_blocks_gpu(self):
        for env in ({"ENGMATH_CPU_ONLY": "1"}, {"FORCE_CPU": "1"}, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.subTest(env=env):
                rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), cuda(env=env))
                self.assertEqual(rep["status"], "BLOCKED")
                self.assertIn("E_DEVICE_DISABLED", codes(rep))

    def test_torch_missing_or_cuda_unavailable_blocked(self):
        def no_torch(name):
            raise ImportError(name)
        ad = adapters.CudaAdapter(env={}, importer=no_torch, disk_free=50 * GB)
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), ad)
        self.assertEqual((rep["status"], codes(rep) >= {"E_TORCH_MISSING"}), ("BLOCKED", True))
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), cuda(available=False))
        self.assertIn("E_DEVICE_UNAVAILABLE", codes(rep))
        self.assertEqual(rep["status"], "BLOCKED")

    def test_memory_probe_failure_blocked_not_crash(self):
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), cuda(mem_error=RuntimeError("driver")))
        self.assertEqual(rep["status"], "BLOCKED")
        self.assertIn("E_VRAM_UNKNOWN", codes(rep))

    def test_multi_gpu_warns_and_uses_gpu0(self):
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(), cuda(count=2))
        self.assertIn("W_MULTI_GPU", codes(rep, "warnings"))
        self.assertEqual(rep["facts"]["gpu_index"], 0)

    def test_gpu_job_without_gpu_authorization_refused_even_if_hardware_ok(self):
        rep = preflight.run_preflight(job(GPU_JOB), gpu_auth(gpu_authorized=False), cuda())
        self.assertEqual(rep["status"], "REFUSED")
        self.assertIn("E_GPU_NOT_AUTHORIZED", codes(rep))


class TestKaggle(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def ad(self, env=None, quota=7200):
        return adapters.KaggleAdapter(env={} if env is None else env, home=self.home, quota_remaining_seconds=quota)

    def test_missing_credential_blocked(self):
        rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad())
        self.assertEqual(rep["status"], "BLOCKED")
        self.assertIn("E_CREDENTIAL_MISSING", codes(rep))
        self.assertFalse(rep["facts"]["credential_present"])

    def test_credential_presence_only_never_value(self):
        for env in ({"KAGGLE_API_TOKEN": SECRET}, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": SECRET}):
            with self.subTest(env=sorted(env)):
                rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad(env=env))
                self.assertEqual(rep["status"], "PASS", rep)
                self.assertNotIn(SECRET, json.dumps(rep, default=str))
                self.assertTrue(rep["facts"]["credential_source"].startswith("env:"))
        # par incompleto não conta
        rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad(env={"KAGGLE_KEY": SECRET}))
        self.assertIn("E_CREDENTIAL_MISSING", codes(rep))

    def test_credential_file_detected_without_reading(self):
        cred = self.home / ".kaggle" / "kaggle.json"
        cred.parent.mkdir()
        cred.write_text('{"username":"u","key":"%s"}' % SECRET)
        rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad())
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertEqual(rep["facts"]["credential_source"], "file:kaggle.json")
        self.assertNotIn(SECRET, json.dumps(rep, default=str))
        self.assertNotIn(str(self.home), json.dumps(rep, default=str))

    def test_quota_unknown_blocked_and_exceeded_refused(self):
        env = {"KAGGLE_API_TOKEN": SECRET}
        rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad(env=env, quota=None))
        self.assertEqual(rep["status"], "BLOCKED")
        self.assertIn("E_QUOTA_UNKNOWN", codes(rep))
        rep = preflight.run_preflight(kaggle_job(seconds=1200), gpu_auth(), self.ad(env=env, quota=600))
        self.assertEqual(rep["status"], "REFUSED")
        self.assertIn("E_QUOTA_EXCEEDED", codes(rep))

    def test_refused_prevails_over_blocked_and_lists_both(self):
        rep = preflight.run_preflight(kaggle_job(), None, self.ad(quota=None))
        self.assertEqual(rep["status"], "REFUSED")
        self.assertTrue({"E_NO_AUTHORIZATION", "E_CREDENTIAL_MISSING", "E_QUOTA_UNKNOWN"} <= codes(rep))

    def test_t4_vram_nominal_warning_and_no_bf16(self):
        env = {"KAGGLE_API_TOKEN": SECRET}
        rep = preflight.run_preflight(kaggle_job(), gpu_auth(), self.ad(env=env))
        self.assertIn("W_VRAM_NOMINAL", codes(rep, "warnings"))
        self.assertFalse(rep["facts"]["vram_measured"])
        rep = preflight.run_preflight(kaggle_job(dtype="bf16"), gpu_auth(), self.ad(env=env))
        self.assertIn("E_DTYPE_UNSUPPORTED", codes(rep))
        rep = preflight.run_preflight(kaggle_job(estimated_vram_bytes=17 * GB), gpu_auth(), self.ad(env=env))
        self.assertIn("E_VRAM_INSUFFICIENT", codes(rep))


class TestDryRunOnly(unittest.TestCase):
    def test_no_adapter_executes(self):
        for ad in (adapters.CPUAdapter(), adapters.CudaAdapter(env={}, torch_module=FakeTorch()),
                   adapters.KaggleAdapter(env={}, home="/nonexistent")):
            with self.subTest(ad=type(ad).__name__):
                with self.assertRaises(adapters.DryRunOnly):
                    ad.execute()

    def test_make_adapter(self):
        self.assertIsInstance(adapters.make_adapter("cpu"), adapters.CPUAdapter)
        self.assertIsInstance(adapters.make_adapter("cuda", env={}), adapters.CudaAdapter)
        self.assertIsInstance(adapters.make_adapter("kaggle", env={}), adapters.KaggleAdapter)
        with self.assertRaises(ValueError):
            adapters.make_adapter("tpu")


if __name__ == "__main__":
    unittest.main()
