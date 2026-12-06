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
import predict_kaggle  # noqa: E402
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
        self.assertIn("ids duplicados nas predições", smoke_01a.check_predictions(self._preds(["a", "b", "c", "c"]), ids))
        self.assertTrue(smoke_01a.check_predictions(self._preds(["b", "a", "c"]), ids))
        self.assertTrue(smoke_01a.check_predictions(self._preds(["a", "b", "x"]), ids))
        noflag = [{"id": i, "response": "{}"} for i in ids]
        self.assertTrue(smoke_01a.check_predictions(noflag, ids))
        self.assertEqual(smoke_01a.truncated_ids(self._preds(ids, flag=True)), ids)
        # Sem registro booleano conta como truncada (falha fechada), além de reprovar o pareamento.
        self.assertEqual(smoke_01a.truncated_ids([{"id": "a"}, {"id": "b", "hit_max_new_tokens": None}]), ["a", "b"])

    def test_predict_uses_inner_text_tokenizer_of_processor(self):
        class Tok:
            pass

        class Processor:
            def __init__(self):
                self.tokenizer = Tok()

        proc = Processor()
        self.assertIs(predict_kaggle.text_tokenizer(proc), proc.tokenizer)
        plain = Tok()
        self.assertIs(predict_kaggle.text_tokenizer(plain), plain)
        src = (ROOT / "predict_kaggle.py").read_text(encoding="utf-8")
        self.assertIn('tok(text=formatted', src)
        self.assertNotIn("tokenizer(formatted", src)
        train = (ROOT / "train_kaggle.py").read_text(encoding="utf-8")
        self.assertIn('getattr(tokenizer,"tokenizer",None) or tokenizer', train)
        self.assertNotIn('"bf16":True', train)

    def test_predict_select_rows_uses_fixed_ids_in_order(self):
        rows = [{"id": i} for i in ("x1", "x2", "x3", "x4")]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ids.json"
            for ids, expect in ((["x3", "x1"], ["x3", "x1"]), (["x9"], None), (["x1", "x1"], None)):
                path.write_text(json.dumps({"ids": ids}), encoding="utf-8")
                if expect is None:
                    with self.assertRaises(SystemExit):
                        predict_kaggle.select_rows(rows, str(path))
                else:
                    self.assertEqual([r["id"] for r in predict_kaggle.select_rows(rows, str(path))], expect)
        self.assertEqual(len(predict_kaggle.select_rows(rows, None, 2)), 2)
        self.assertEqual(len(predict_kaggle.select_rows(rows, None, 0)), 4)

    def test_pair_end_to_end_on_subset(self):
        with tempfile.TemporaryDirectory() as out:
            out = Path(out)
            smoke_01a.make_subset(self.manifest, "test", 10, out, base_dir=self.base)
            golds = [json.loads(x) for x in (out / "test_subset.jsonl").read_text(encoding="utf-8").splitlines()]
            perfect = [{"id": g["id"], "response": json.dumps(g["label"]), "hit_max_new_tokens": False} for g in golds]
            empty = [{"id": g["id"], "response": "", "hit_max_new_tokens": False} for g in golds]
            cut = [dict(r, hit_max_new_tokens=True) for r in perfect]
            for name, rows in (("base.jsonl", empty), ("tuned.jsonl", perfect), ("short.jsonl", perfect[:-1]),
                               ("cut.jsonl", cut)):
                (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rep = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "tuned.jsonl", out / "test_subset.jsonl")
            self.assertEqual(rep["status"], "PASS", rep["problems"])
            self.assertEqual(rep["comparison"]["action_correct"]["difference"], 1.0)
            bad = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "short.jsonl", out / "test_subset.jsonl")
            self.assertEqual(bad["status"], "FAIL")
            self.assertNotIn("comparison", bad)
            # Revisão R1/B1: gold perfeito mas cortado em max_new_tokens tem de reprovar, não passar com 100%.
            trunc = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "cut.jsonl", out / "test_subset.jsonl")
            self.assertEqual(trunc["status"], "FAIL")
            self.assertEqual(len(trunc["truncated_completions"]["tuned"]), 10)
            self.assertIn("truncation", trunc["problems"])
            self.assertEqual(smoke_01a.main(["pair", "--ids", str(out / "ids.json"), "--base", str(out / "base.jsonl"),
                                             "--tuned", str(out / "cut.jsonl"), "--subset",
                                             str(out / "test_subset.jsonl"), "--out", str(out / "r.json")]), 1)
            # Subconjunto que não corresponde à lista fixa reprova.
            other = out / "other.jsonl"
            other.write_text("".join(json.dumps(g) + "\n" for g in reversed(golds)), encoding="utf-8")
            mism = smoke_01a.cmd_pair(out / "ids.json", out / "base.jsonl", out / "tuned.jsonl", other)
            self.assertEqual(mism["status"], "FAIL")
            self.assertIn("subset", mism["problems"])

    def test_load_ids_rejects_bad_schema_duplicates_and_n(self):
        good = json.loads((REPORTS / "ids_test10.json").read_text(encoding="utf-8"))
        self.assertEqual(smoke_01a.load_ids(REPORTS / "ids_test10.json")["n"], 10)
        with tempfile.TemporaryDirectory() as d:
            for bad in (dict(good, schema_version="x"), dict(good, ids=good["ids"][:9] + good["ids"][:1]),
                        dict(good, n=11)):
                path = Path(d) / "ids.json"
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    smoke_01a.load_ids(path)

    def test_sanity_fails_with_sabotaged_scorer(self):
        real = smoke_01a.scorer.score

        def always_perfect(golds, preds, **kw):
            perfect = [{"id": g["id"], "response": json.dumps(g["label"])} for g in golds]
            return real(golds, perfect, **kw)

        with mock.patch.object(smoke_01a.scorer, "score", side_effect=always_perfect):
            rep = smoke_01a.cmd_sanity(self.manifest, "test", 20, base_dir=self.base)
        self.assertEqual(rep["status"], "FAIL")
        self.assertFalse(rep["checks"]["truncated_json_scores_zero"])

    def test_materialize_rejects_missing_or_extra_split(self):
        pins = json.loads(PINS.read_text(encoding="utf-8"))
        template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            extra = dict(pins, splits=dict(pins["splits"], holdout=pins["splits"]["stress"]))
            (d / "pins.json").write_text(json.dumps(extra), encoding="utf-8")
            rep = smoke_01a.materialize(TEMPLATE, d / "pins.json", d / "m.json", self.base)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any("splits divergentes" in p for p in rep["problems"]), rep["problems"])
            fewer = dict(template, splits=[sp for sp in template["splits"] if sp["name"] != "stress"])
            (d / "t.json").write_text(json.dumps(fewer), encoding="utf-8")
            rep = smoke_01a.materialize(d / "t.json", PINS, d / "m.json", self.base)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any("splits divergentes" in p for p in rep["problems"]), rep["problems"])
            self.assertFalse((d / "m.json").exists())
            invalid = dict(template, license=dict(template["license"], status="talvez"))
            (d / "t2.json").write_text(json.dumps(invalid), encoding="utf-8")
            rep = smoke_01a.materialize(d / "t2.json", PINS, d / "m.json", self.base)
            self.assertEqual(rep["status"], "FAIL")
            self.assertFalse((d / "m.json").exists())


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

    def test_job_tokens_and_vram_declared(self):
        job = smoke_01a.make_job("kaggle", "smoke", 20, 1800, 1024)
        self.assertEqual(job["tokens"], 20 * 4 * 1024)
        self.assertGreaterEqual(job["estimated_vram_bytes"], 8 * 1024 ** 3)
        self.assertEqual(job["seconds"], 1800)

    def _stage(self, tmp):
        stage = Path(tmp) / "stage"
        kaggle_ops.prepare_files("engmath-agent-test", stage=stage)
        return stage

    def _env(self):
        return mock.patch.dict(os.environ, {"KAGGLE_API_TOKEN": "presente-no-teste"}, clear=True)

    def test_push_sends_exactly_the_gated_timeout_and_config(self):
        auth = str(REPORTS / "authorization_smoke.json")
        with tempfile.TemporaryDirectory() as tmp, self._env():
            stage = self._stage(tmp)
            calls = []
            cfg, gate = kaggle_ops.push_kernel("smoke", 20, None, None, auth, 30 * 3600, stage=stage,
                                               runner=calls.append)
            self.assertEqual(len(calls), 1)
            argv = calls[0]
            self.assertEqual(argv[argv.index("--timeout") + 1], "1800")
            self.assertEqual(gate["job"]["seconds"], 1800)
            nb = json.loads((stage / "kernel" / "engmath_agent_api.ipynb").read_text(encoding="utf-8"))
            cell = [c for c in nb["cells"] if "engmath-run-config" in c.get("metadata", {}).get("tags", [])][0]
            ns = {}
            exec("".join(cell["source"]).replace("print(", "(lambda *a: None)("), ns)
            self.assertEqual(ns["RUN"]["seconds"], 1800)
            self.assertEqual(ns["RUN"]["ids_file"], "reports/01A/ids_test10.json")
            self.assertEqual(ns["RUN"]["baseline_n"], 10)
            self.assertEqual(ns["RUN"]["authorization"], "reports/01A/authorization_smoke.json")
            self.assertIn('RUN["baseline_n"] == RUN["test_n"]', "".join(cell["source"]))
            meta = json.loads((stage / "prepared.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["last_requested_run"]["preflight"]["job"]["seconds"], 1800)

            before = (stage / "kernel" / "engmath_agent_api.ipynb").read_bytes()
            calls.clear()
            with self.assertRaisesRegex(ValueError, "E_SMOKE_CEILING"):
                kaggle_ops.push_kernel("smoke", 20, None, 3600, auth, 30 * 3600, stage=stage, runner=calls.append)
            self.assertEqual(calls, [])
            self.assertEqual((stage / "kernel" / "engmath_agent_api.ipynb").read_bytes(), before)

    def test_gate_rejects_manifest_without_authorization_block(self):
        bad = REPORTS / "_tmp_auth_test.json"
        bad.write_text(json.dumps({"schema_version": "run_manifest/1"}), encoding="utf-8")
        try:
            with self._env(), self.assertRaisesRegex(ValueError, "Autorização inválida"):
                kaggle_ops.gpu_gate(self.cfg(authorization="reports/01A/_tmp_auth_test.json"), quota_seconds=30 * 3600)
        finally:
            bad.unlink()

    def test_train_config_uses_100_ids(self):
        cfg = kaggle_ops.build_run_config("train", None, None, 14400)
        self.assertEqual((cfg["ids_file"], cfg["baseline_n"], cfg["test_n"], cfg["seconds"]),
                         ("reports/01A/ids_test100.json", 100, 100, 14400))
        with self.assertRaises(ValueError):
            kaggle_ops.build_run_config("smoke", 20, None, 59)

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
