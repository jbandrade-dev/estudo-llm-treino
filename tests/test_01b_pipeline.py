"""01B (#10): partes CPU do pipeline de treino/avaliação/GGUF (sem GPU, sem rede externa, sem modelo)."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import export_gguf_kaggle as gg  # noqa: E402
import kaggle_ops  # noqa: E402
import predict_kaggle as pk  # noqa: E402
from harness.compute import budget  # noqa: E402
from harness.schemas.validate import load_json_strict  # noqa: E402


class EqualLengthBatchesTests(unittest.TestCase):
    def test_every_index_once_and_only_equal_lengths(self):
        lengths = [5, 7, 5, 5, 9, 7, 5, 5]
        batches = pk.equal_length_batches(lengths, 3)
        flat = [i for b in batches for i in b]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        for b in batches:
            self.assertLessEqual(len(b), 3)
            self.assertEqual(len({lengths[i] for i in b}), 1, b)
        self.assertEqual(batches, [[0, 2, 3], [6, 7], [1, 5], [4]])

    def test_batch_one_keeps_file_order(self):
        self.assertEqual(pk.equal_length_batches([3, 1, 2], 1), [[0], [1], [2]])

    def test_rejects_zero(self):
        with self.assertRaises(ValueError):
            pk.equal_length_batches([1], 0)


class TrimTests(unittest.TestCase):
    def test_stops_at_first_eos_and_keeps_it(self):
        self.assertEqual(pk.trim_generated([4, 5, 2, 0, 0], {2}, 0), [4, 5, 2])

    def test_strips_trailing_pad_without_eos(self):
        self.assertEqual(pk.trim_generated([4, 5, 0, 0], {2}, 0), [4, 5])

    def test_pad_equal_to_eos_counts_as_eos(self):
        self.assertEqual(pk.trim_generated([4, 2, 2, 2], {2}, 2), [4, 2])

    def test_record_flags_truncation(self):
        self.assertTrue(pk.record("a", "x", 600, 600, 1.0, 4)["hit_max_new_tokens"])
        r = pk.record("a", "x", 599, 600, 1.0, 4)
        self.assertFalse(r["hit_max_new_tokens"])
        self.assertEqual(set(r) >= {"id", "response", "generated_tokens", "max_new_tokens"}, True)


class PickQ4Tests(unittest.TestCase):
    def test_picks_only_text_q4(self):
        got = gg.pick_q4(["/w/m.F16.gguf", "/w/m.Q4_K_M.gguf", "/w/mmproj-m.Q4_K_M.gguf"])
        self.assertEqual(got.name, "m.Q4_K_M.gguf")

    def test_zero_or_two_is_error(self):
        with self.assertRaises(RuntimeError):
            gg.pick_q4(["/w/m.F16.gguf"])
        with self.assertRaises(RuntimeError):
            gg.pick_q4(["/a/m.Q4_K_M.gguf", "/b/n.q4_k_m.gguf"])


class RuntimeHelpersTests(unittest.TestCase):
    def test_completion_record(self):
        r = gg.completion_record("x", {"content": " {} ", "tokens_predicted": 12, "stop_type": "eos"}, 600, 1.23456)
        self.assertEqual((r["response"], r["generated_tokens"], r["hit_max_new_tokens"], r["seconds"]),
                         ("{}", 12, False, 1.235))
        self.assertTrue(gg.completion_record("x", {"content": "{", "tokens_predicted": 3, "stop_type": "limit"},
                                             600, 1)["hit_max_new_tokens"])
        self.assertTrue(gg.completion_record("x", {"content": "{", "tokens_predicted": 600}, 600, 1)["hit_max_new_tokens"])
        with self.assertRaises(RuntimeError):
            gg.completion_record("x", {"content": "{}"}, 600, 1)

    def test_percentile_nearest_rank(self):
        vals = list(range(1, 101))
        self.assertEqual((gg.percentile(vals, 50), gg.percentile(vals, 95)), (50, 95))
        self.assertEqual(gg.percentile([3.0], 95), 3.0)
        self.assertIsNone(gg.percentile([], 50))


class _Stub(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append(payload)
        self._send({"content": '{"action":"reject","code":"GEOMETRY_INVALID"}', "tokens_predicted": 9,
                    "stop_type": "eos"})


class LlamaServerClientTests(unittest.TestCase):
    def test_greedy_requests_with_exact_prompt(self):
        srv = HTTPServer(("127.0.0.1", 0), _Stub)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = "http://127.0.0.1:%d" % srv.server_address[1]
            self.assertTrue(gg.wait_health(base, seconds=5))
            _Stub.seen.clear()
            recs = gg.run_predictions(base, [{"id": "a"}, {"id": "b"}], ["<p1>", "<p2>"], 600)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual([r["id"] for r in recs], ["a", "b"])
        self.assertEqual([s["prompt"] for s in _Stub.seen], ["<p1>", "<p2>"])
        for s in _Stub.seen:
            self.assertEqual((s["temperature"], s["top_k"], s["n_predict"], s["cache_prompt"]), (0, 1, 600, False))
        self.assertFalse(any(r["hit_max_new_tokens"] for r in recs))


class RunConfigTests(unittest.TestCase):
    def test_train_defaults(self):
        cfg = kaggle_ops.build_run_config("train", None, None, 21600)
        self.assertEqual((cfg["steps"], cfg["max_length"], cfg["stress_n"], cfg["test_full_n"], cfg["batch_size"],
                          cfg["authorization"], cfg["export_gguf"]),
                         (600, 1024, 300, 1200, 8, "reports/01B/authorization_train.json", True))

    def test_smoke_unchanged(self):
        cfg = kaggle_ops.build_run_config("smoke", None, None)
        self.assertEqual((cfg["steps"], cfg["stress_n"], cfg["test_full_n"], cfg["batch_size"], cfg["export_gguf"],
                          cfg["authorization"]), (20, 0, 0, 1, False, "reports/01A/authorization_smoke.json"))

    def test_train_gate_passes_with_versioned_authorization_and_refuses_overrun(self):
        with mock.patch.dict(os.environ, {"KAGGLE_API_TOKEN": "presente-no-teste"}, clear=True), \
                mock.patch("pathlib.Path.home", return_value=Path(tempfile.gettempdir()) / "sem-home-kaggle"):
            cfg = kaggle_ops.build_run_config("train", None, None, 21600)
            self.assertEqual(kaggle_ops.gpu_gate(cfg, quota_seconds=29 * 3600)["status"], "PASS")
            with self.assertRaisesRegex(ValueError, "E_OVER_BUDGET"):
                kaggle_ops.gpu_gate(kaggle_ops.build_run_config("train", 601, None, 21600), quota_seconds=29 * 3600)
            with self.assertRaisesRegex(ValueError, "E_OVER_BUDGET"):
                kaggle_ops.gpu_gate(kaggle_ops.build_run_config("train", None, None, 21601), quota_seconds=29 * 3600)
            with self.assertRaisesRegex(ValueError, "E_QUOTA_EXCEEDED"):
                kaggle_ops.gpu_gate(cfg, quota_seconds=3600)

    def test_authorization_is_valid_and_has_no_paid_cost(self):
        auth, errors = budget.extract_authorization(load_json_strict(str(ROOT / "reports/01B/authorization_train.json")))
        self.assertEqual(errors, [])
        self.assertEqual(budget.validate_authorization(auth), [])
        self.assertEqual((auth["max_cost"], auth["max_retries"]), (0, 1))


class NotebookTests(unittest.TestCase):
    def setUp(self):
        nb = json.loads((ROOT / "notebooks" / "engmath_agent_api.ipynb").read_text(encoding="utf-8"))
        self.code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")

    def test_train_stages_present(self):
        for stage in ("baseline_stress_prediction", "tuned_test_full_prediction", "tuned_stress_prediction",
                      "stress_paired_check", "gguf_export", "gguf_prediction", "gguf_paired_check"):
            self.assertIn("'%s'" % stage, self.code)
        self.assertIn("'--history-out'", self.code)

    def test_adapter_archived_before_post_training_evaluation(self):
        self.assertLess(self.code.index("make_archive(str(out/'adapter')"), self.code.index("'tuned_prediction'"))
        self.assertEqual(self.code.count("make_archive(str(out/'adapter')"), 1)

    def test_heavy_gguf_dirs_removed_only_after_q4_copied(self):
        self.assertLess(self.code.index("list(out.glob('*Q4_K_M*.gguf'))"), self.code.index("shutil.rmtree(heavy"))

    def test_post_training_failures_downgrade_status(self):
        self.assertIn("state['status']='TRAINED_EVAL_INCOMPLETE'", self.code)
        self.assertIn("eval_failures=[f for f in state.get('nonfatal_failures',[]) if not f.startswith('gguf')]", self.code)
        self.assertIn("after_train_fatal=RUN['mode']=='smoke'", self.code)


class LlamaVersionAndHealthTests(unittest.TestCase):
    def test_prebuilt_info_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            srv = Path(d) / "llama-server"
            srv.write_text("")
            (Path(d) / "UNSLOTH_PREBUILT_INFO.json").write_text('{"tag": "b9999"}')
            self.assertEqual(gg.llama_cpp_version(srv), {"prebuilt_info": {"tag": "b9999"}})

    def test_dead_server_does_not_wait_full_timeout(self):
        import subprocess
        import time
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        start = time.monotonic()
        self.assertFalse(gg.wait_health("http://127.0.0.1:9", seconds=30, proc=proc))
        self.assertLess(time.monotonic() - start, 5)


if __name__ == "__main__":
    unittest.main()
