"""01A (#9): subconjunto fixo, pareamento, sanidade do avaliador e portão de GPU antes do push (CPU, sem rede)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kaggle_ops  # noqa: E402
import smoke_01a  # noqa: E402
from harness.compute import budget  # noqa: E402

REPORTS = ROOT / "reports" / "01A"
TEMPLATE = REPORTS / "dataset_manifest.template.json"
PINS = REPORTS / "expected_splits.json"


class GeneratedData(unittest.TestCase):
    """Regenera os splits com seed 3407 num diretório temporário e lê pelo manifesto versionado (hash conferido)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        subprocess.run([sys.executable, "-m", "engmath.generate", "--out", str(cls.base / "data"), "--seed", "3407"],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        cls.manifest = cls.base / "dataset_manifest.json"
        rep = smoke_01a.materialize(TEMPLATE, PINS, cls.manifest, cls.base)
        assert rep["status"] == "PASS", rep

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_materialized_manifest_matches_pins_and_tamper_fails(self):
        pins = json.loads(PINS.read_text(encoding="utf-8"))["splits"]
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual({s["name"]: s["sha256"] for s in manifest["splits"]},
                         {k: v["sha256"] for k, v in pins.items()})
        with tempfile.TemporaryDirectory() as other:
            other = Path(other)
            (other / "data").mkdir()
            for f in (self.base / "data").glob("*.jsonl"):
                data = f.read_bytes()
                if f.name == "test.jsonl":
                    data = data.replace(b"\n", b"\r\n")  # cópia CRLF (Windows) não é o dado fixado
                (other / "data" / f.name).write_bytes(data)
            rep = smoke_01a.materialize(TEMPLATE, PINS, other / "m.json", other)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any(p.startswith("test.sha256") for p in rep["problems"]), rep["problems"])
            self.assertFalse((other / "m.json").exists())
            (other / "data" / "stress.jsonl").unlink()
            with self.assertRaises(ValueError):
                smoke_01a.materialize(TEMPLATE, PINS, other / "m.json", other)

    def test_fixed_ids_match_fresh_subset(self):
        for name, n in (("ids_test10.json", 10), ("ids_test100.json", 100)):
            fixed = json.loads((REPORTS / name).read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as out:
                fresh = smoke_01a.make_subset(self.manifest, "test", n, out, base_dir=self.base)
            self.assertEqual(fixed["ids"], fresh["ids"], name)
            self.assertEqual(fixed["subset_sha256"], fresh["subset_sha256"], name)
            self.assertEqual(fixed["source_sha256"], fresh["source_sha256"], name)
        small = json.loads((REPORTS / "ids_test10.json").read_text(encoding="utf-8"))["ids"]
        big = json.loads((REPORTS / "ids_test100.json").read_text(encoding="utf-8"))["ids"]
        self.assertEqual(big[:10], small)

    def test_scorer_sanity_negative_cases(self):
        rep = smoke_01a.cmd_sanity(self.manifest, "test", 100, base_dir=self.base)
        self.assertEqual(rep["status"], "PASS", rep["checks"])
        self.assertEqual(len(rep["checks"]), 11)

    def test_subset_refuses_train_purpose_and_oversize(self):
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaises(ValueError):
                smoke_01a.make_subset(self.manifest, "test", 5000, out, base_dir=self.base)
            with self.assertRaises(ValueError):
                smoke_01a.make_subset(self.manifest, "test", 0, out, base_dir=self.base)

    def _preds(self, ids, flag=False):
        return [{"id": i, "response": "{}", "hit_max_new_tokens": flag} for i in ids]

    def test_pair_detects_divergent_ids_order_and_missing_flag(self):
        ids = ["a", "b", "c"]
        self.assertEqual(smoke_01a.check_predictions(self._preds(ids), ids), [])
        self.assertTrue(smoke_01a.check_predictions(self._preds(["a", "b"]), ids))
        self.assertTrue(smoke_01a.check_predictions(self._preds(["a", "b", "c", "c"]), ids))
        self.assertTrue(smoke_01a.check_predictions(self._preds(["b", "a", "c"]), ids))
        self.assertTrue(smoke_01a.check_predictions(self._preds(["a", "b", "x"]), ids))
        noflag = [{"id": i, "response": "{}"} for i in ids]
        self.assertTrue(smoke_01a.check_predictions(noflag, ids))
        self.assertEqual(smoke_01a.truncated_ids(self._preds(ids, flag=True)), ids)

    def test_pair_end_to_end_on_subset(self):
        with tempfile.TemporaryDirectory() as out:
            out = Path(out)
            smoke_01a.make_subset(self.manifest, "test", 10, out, base_dir=self.base)
            golds = [json.loads(x) for x in (out / "test_subset.jsonl").read_text(encoding="utf-8").splitlines()]
            perfect = [{"id": g["id"], "response": json.dumps(g["label"]), "hit_max_new_tokens": False} for g in golds]
            empty = [{"id": g["id"], "response": "", "hit_max_new_tokens": True} for g in golds]
            for name, rows in (("base.jsonl", empty), ("tuned.jsonl", perfect), ("short.jsonl", perfect[:-1])):
                (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rep = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "tuned.jsonl", out / "test_subset.jsonl")
            self.assertEqual(rep["status"], "PASS", rep["problems"])
            self.assertEqual(rep["comparison"]["action_correct"]["difference"], 1.0)
            self.assertEqual(len(rep["truncated_completions"]["baseline"]), 10)
            bad = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "short.jsonl", out / "test_subset.jsonl")
            self.assertEqual(bad["status"], "FAIL")
            self.assertNotIn("comparison", bad)


class GpuGate(unittest.TestCase):
    def auth(self):
        return json.loads((REPORTS / "authorization_smoke.json").read_text(encoding="utf-8"))

    def test_recorded_authorization_is_valid_and_conservative(self):
        auth = self.auth()
        self.assertEqual(budget.validate_authorization(auth), [])
        self.assertIs(auth["gpu_authorized"], True)
        self.assertLessEqual(auth["max_steps"], budget.GPU_SMOKE_MAX_STEPS)
        self.assertLessEqual(auth["max_seconds"], budget.GPU_SMOKE_MAX_SECONDS)
        self.assertEqual(auth["max_cost"], 0)

    def test_smoke_job_allowed_and_over_ceiling_refused(self):
        job = smoke_01a.make_job("kaggle", "smoke", 20, 1800, 1024)
        self.assertEqual(budget.check_budget(job, self.auth())["status"], "ALLOW")
        for steps, seconds in ((31, 1800), (20, 1801)):
            job = smoke_01a.make_job("kaggle", "smoke", steps, seconds, 1024)
            self.assertEqual(budget.check_budget(job, self.auth())["status"], "REFUSED")
        train = smoke_01a.make_job("kaggle", "train", 600, 14400, 1536)
        self.assertEqual(budget.check_budget(train, self.auth())["status"], "REFUSED")

    def cfg(self, **kw):
        cfg = {"mode": "smoke", "steps": 20, "seconds": 1800, "max_length": 1024,
               "authorization": "reports/01A/authorization_smoke.json"}
        cfg.update(kw)
        return cfg

    def test_push_gate_passes_only_with_credential_quota_and_budget(self):
        with mock.patch.dict(os.environ, {"KAGGLE_API_TOKEN": "presente-no-teste"}, clear=True), \
                mock.patch("pathlib.Path.home", return_value=Path(tempfile.gettempdir()) / "sem-home-kaggle"):
            rep = kaggle_ops.gpu_gate(self.cfg(), quota_seconds=30 * 3600)
            self.assertEqual(rep["status"], "PASS")
            self.assertNotIn("presente-no-teste", json.dumps(rep))
            with self.assertRaisesRegex(ValueError, "E_QUOTA_EXCEEDED"):
                kaggle_ops.gpu_gate(self.cfg(), quota_seconds=600)
            with self.assertRaisesRegex(ValueError, "E_SMOKE_CEILING"):
                kaggle_ops.gpu_gate(self.cfg(steps=31), quota_seconds=30 * 3600)
            with self.assertRaises(FileNotFoundError):
                kaggle_ops.gpu_gate(self.cfg(mode="train", steps=600, seconds=14400, max_length=1536,
                                             authorization="reports/01A/authorization_train.json"),
                                    quota_seconds=30 * 3600)
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("pathlib.Path.home", return_value=Path(tempfile.gettempdir()) / "sem-home-kaggle"):
            with self.assertRaisesRegex(ValueError, "E_CREDENTIAL_MISSING"):
                kaggle_ops.gpu_gate(self.cfg(), quota_seconds=30 * 3600)

    def test_notebook_config_points_to_versioned_ids(self):
        nb = json.loads((ROOT / "notebooks" / "engmath_agent_api.ipynb").read_text(encoding="utf-8"))
        cell = [c for c in nb["cells"] if "engmath-run-config" in c.get("metadata", {}).get("tags", [])][0]
        ns = {}
        exec("".join(cell["source"]).replace("print(", "(lambda *a: None)("), ns)
        self.assertEqual(ns["RUN"]["ids_file"], "reports/01A/ids_test10.json")
        self.assertLessEqual(ns["RUN"]["steps"], budget.GPU_SMOKE_MAX_STEPS)
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        for stage in ("data_contract_audit", "compute_preflight_cuda", "truncation_guard", "paired_check"):
            self.assertIn("'%s'" % stage, code)


if __name__ == "__main__":
    unittest.main()
