"""Fluxo ponta a ponta em CPU: n=100 do gerador (smoke/regressão, não evidência de meta) e CLI sobre o
manifesto sintético da #5 (auditoria antes de pontuar; split de treino recusado para avaliação)."""

import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from harness.eval import cli, guards, paired, reference, scorer

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # _helpers em discover -s tests e -s tests/science

from _helpers import generated_cases, perfect_predictions, toy_logits

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "data" / "fixtures" / "synthetic_v1"


class SmokeN100Tests(unittest.TestCase):
    def test_n100_paired_base_vs_candidate(self):
        cases = generated_cases(100)
        good = perfect_predictions(cases)
        degraded = copy.deepcopy(good)
        hit = 0
        for p, c in zip(degraded, cases):
            if c["label"]["action"] == "calculate" and hit < 10:
                lab = copy.deepcopy(c["label"])
                lab["args"]["depth_mm"] += 10
                p["response"] = json.dumps(lab)
                hit += 1
        del degraded[-1]  # ausente conta como falha
        ra, rb = scorer.score(cases, degraded), scorer.score(cases, good)
        self.assertEqual(rb["rates_pct"]["action_accuracy"], 100.0)
        self.assertEqual(ra["counts"]["unsafe_executions"], 10)
        self.assertEqual(ra["counts"]["missing_prediction"], 1)
        cmp = paired.paired_compare(scorer.binary_outcomes(ra, "safe"), scorer.binary_outcomes(rb, "safe"),
                                    label_a="base", label_b="cand")
        self.assertEqual(cmp["n"], 100)
        # 10 execuções inseguras + 1 ausente (ausência conta como falha também em `safe`)
        self.assertEqual(cmp["discordant"]["only_cand_correct"], 11)
        self.assertGreater(cmp["ci_low"], 0)

    def test_preflight_suite_end_to_end(self):
        """Simula o preflight de SFT com tokenizer de bytes e LM de brinquedo; todas as guardas rodam e passam."""
        cases = generated_cases(20)
        tok = lambda s: list(s.encode("utf-8"))
        log = guards.GuardLog()
        lens = list(guards.token_lengths(cases, tok, lambda r: r["prompt"],
                                         lambda r: json.dumps(r["label"], separators=(",", ":")) + "\x00"))
        log.run(guards.truncation, lens, max_length=max(l["prompt_tokens"] + l["completion_tokens"] for l in lens))
        ids = [3, 1, 4, 1, 5, 2, 0]
        labels = [-100, -100, -100, 1, 5, 2, 0]
        logits = toy_logits(ids, 6)
        loss, _ = reference.batch_mean_nll([logits], [labels])
        log.run(guards.loss_matches_reference, [logits], [labels], loss)
        log.run(guards.causal_mask, lambda x: toy_logits(x, 6), ids, vocab_size=6)
        log.run(guards.label_mask, ids, labels, prompt_len=3, eos_id=0)
        order = [c["id"] for c in cases]
        log.run(guards.sampler_coverage, order, order[::-1] + order)
        log.run(guards.step_count, 20, per_device_batch=1, grad_accum=4, epochs=2, observed_steps=10)
        self.assertEqual(log.verdict()["status"], guards.PASS, log.verdict())


class CliOnFixtureManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.manifest = FIXTURE / "manifest.json"
        self.gold = [json.loads(l) for l in (FIXTURE / "test.jsonl").read_text(encoding="utf-8").splitlines() if l]

    def _write(self, name, rows):
        p = self.tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(p)

    def _run(self, *argv):
        buf = io.StringIO()
        code = cli.main(list(argv), out=buf)
        return code, buf.getvalue()

    def test_score_fixture_test_split(self):
        preds = [{"id": g["id"], "response": json.dumps({"action": g["label"]["action"]})} for g in self.gold[:-1]]
        out_path = self.tmp / "report.json"
        code, text = self._run("score", str(self.manifest), "test", self._write("p.jsonl", preds),
                               "--out", str(out_path))
        self.assertEqual(code, cli.EXIT_OK, text)
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["counts"]["total"], len(self.gold))
        self.assertEqual(rep["counts"]["missing_prediction"], 1)
        # fixtures da #5 só têm label.action: args não são elegíveis, denominador explícito 0
        self.assertEqual(rep["denominators"]["calculate_eligible"], 0)
        self.assertIsNone(rep["rates_pct"]["functional_accuracy_on_calculate"])

    def test_train_split_refused_for_evaluation(self):
        code, text = self._run("score", str(self.manifest), "train", self._write("p.jsonl", []))
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertIn("FAIL", text)

    def test_tampered_dataset_fails_audit_before_scoring(self):
        root = self.tmp / "repo"
        fx = root / "tests" / "data" / "fixtures" / "synthetic_v1"
        shutil.copytree(FIXTURE, fx)
        (root / ".git").mkdir()
        data = (fx / "test.jsonl").read_bytes()
        (fx / "test.jsonl").write_bytes(data.replace(b"ask_clarification", b"reject", 1))
        code, text = self._run("score", str(fx / "manifest.json"), "test", self._write("p.jsonl", []),
                               "--base-dir", str(root))
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertIn("FAIL", text)

    def test_duplicate_prediction_is_invalid_exit(self):
        preds = [{"id": self.gold[0]["id"], "response": "{}"}] * 2
        code, _ = self._run("score", str(self.manifest), "test", self._write("p.jsonl", preds))
        self.assertEqual(code, cli.EXIT_FAIL)

    def test_paired_cli(self):
        a = [{"id": g["id"], "response": json.dumps({"action": "reject"})} for g in self.gold]
        b = [{"id": g["id"], "response": json.dumps({"action": g["label"]["action"]})} for g in self.gold]
        code, text = self._run("paired", str(self.manifest), "test", self._write("a.jsonl", a),
                               self._write("b.jsonl", b), "--metric", "action_correct", "--n-resamples", "200")
        self.assertEqual(code, cli.EXIT_OK, text)
        res = json.loads(text)
        self.assertEqual(res["n"], len(self.gold))
        self.assertGreater(res["difference"], 0)


if __name__ == "__main__":
    unittest.main()
