"""Testes com torch da #19 (06C): resume exato via `harness.compute.runner`, mutações de cada componente do
checkpoint, blobs adulterados, orçamento acumulado e NLL de avaliação. Pulados quando não há torch (CI).

  PYTHONPATH=.:experiments/06-transformer python -m unittest discover -s experiments/06-transformer/train/tests -v
"""
import importlib.util
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
for p in (str(REPO), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _real_torch_available() -> bool:
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return False
    import torch
    return hasattr(torch, "nn")


HAS_TORCH = _real_torch_available()

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    from harness.compute import checkpoint as ckpt_mod
    from harness.compute import runner
    from model.config import PRESETS
    from model.data_utils import ByteTokenizer
    from model.gpt import CausalLM
    from train.batching import build_stream
    from train.evaluate import model_doc_nll
    from train.trainer import COMPONENTS, BlobError, LMTrainer

TEXT = ("A tensão admissível do aço é 250 MPa. Um furo de Ø40 mm remove área de material. "
        "Era conveniente ao romance que o leitor ficasse muito tempo sem saber quem era Miss Dollar. ") * 6


class FixtureTest(unittest.TestCase):
    """Sem torch: a fixture de texto dos testes de resume cabe na configuração usada (roda também no CI)."""

    def test_fixture_fits_resume_config(self):
        from model.config import PRESETS as P
        from model.data_utils import ByteTokenizer as BT
        from train.batching import build_stream as bs
        tok = BT()
        stream = bs([tok.encode(TEXT)], tok.eos_id)
        self.assertGreater(len(stream), 4 * (32 + 2))
        self.assertGreaterEqual(P["tiny"].max_seq_len, 32)
        self.assertEqual(P["tiny"].vocab_size, tok.vocab_size)


@unittest.skipUnless(HAS_TORCH, "torch ausente (CI); rodar localmente")
class ResumeTest(unittest.TestCase):
    STEPS, CUT = 8, 4

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        tok = ByteTokenizer()
        self.stream = build_stream([tok.encode(TEXT)], tok.eos_id)
        # dropout > 0 para o RNG influir na trajetória
        self.cfg = PRESETS["tiny"].replace(dropout=0.1)
        self.limits = runner.Limits(100, 10 ** 6, 600)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, name):
        return LMTrainer(self.cfg, self.stream, self.tmp / name, seed=7, batch_size=4, seq_len=32, lr=3e-3,
                         warmup_steps=2, total_steps=self.STEPS)

    def weights(self, tr):
        return {k: v.clone() for k, v in tr.model.state_dict().items()}

    def continuous(self):
        tr = self.make("cont")
        res = runner.run(tr, self.STEPS, self.limits, self.tmp / "cont")
        self.assertEqual(res["run_state"], "COMPLETED")
        return tr, res

    def interrupted(self, drop=()):
        d = self.tmp / ("int-" + "-".join(drop))
        a = self.make(d.name)
        runner.run(a, self.CUT, self.limits, d)
        b = self.make(d.name)  # treinador novo: só o checkpoint liga as duas sessões
        if drop:
            latest = ckpt_mod.load_latest(d)
            b.load_state_dict(runner.trainer_state(latest[0]), drop=drop)
            for _ in range(self.STEPS - self.CUT):
                b.train_step()
            return b, None
        res = runner.run(b, self.STEPS, self.limits, d)
        return b, res

    def test_resume_is_bitwise_identical(self):
        c, rc = self.continuous()
        r, rr = self.interrupted()
        self.assertEqual(rr["resumed_from"], self.CUT)
        self.assertEqual(rr["cumulative"]["steps"], self.STEPS)
        wc, wr = self.weights(c), self.weights(r)
        for k in wc:
            self.assertTrue(torch.equal(wc[k], wr[k]), k)
        self.assertEqual(c.last_loss, r.last_loss)
        self.assertEqual(rc["state_sha256"] is None, False)

    def test_every_component_matters(self):
        c, _ = self.continuous()
        wc = self.weights(c)
        for comp in COMPONENTS:
            with self.subTest(drop=comp):
                r, _ = self.interrupted(drop=(comp,))
                wr = self.weights(r)
                self.assertFalse(all(torch.equal(wc[k], wr[k]) for k in wc), "%s não influi" % comp)

    def test_tampered_blob_fails_closed(self):
        d = self.tmp / "tamper"
        a = self.make("tamper")
        runner.run(a, 2, self.limits, d)
        state = ckpt_mod.load_latest(d)[0]
        blob = d / "blobs" / (state["model"]["blob"] + ".pt")
        raw = bytearray(blob.read_bytes())
        raw[-10] ^= 0xFF
        blob.write_bytes(bytes(raw))
        with self.assertRaises(BlobError):
            runner.run(self.make("tamper"), 4, self.limits, d)

    def test_checkpoint_of_other_config_is_refused(self):
        d = self.tmp / "cfg"
        runner.run(self.make("cfg"), 2, self.limits, d)
        other = LMTrainer(self.cfg.replace(dropout=0.0), self.stream, d, seed=7, batch_size=4, seq_len=32)
        with self.assertRaises(ValueError):
            runner.run(other, 4, self.limits, d)
        other = LMTrainer(self.cfg, self.stream, d, seed=8, batch_size=4, seq_len=32)
        with self.assertRaises(ValueError):
            runner.run(other, 4, self.limits, d)

    def test_budget_is_cumulative_across_resumes(self):
        d = self.tmp / "budget"
        lim = runner.Limits(5, 10 ** 6, 600)
        r1 = runner.run(self.make("budget"), 3, lim, d)
        self.assertEqual(r1["run_state"], "COMPLETED")
        r2 = runner.run(self.make("budget"), self.STEPS, lim, d)
        self.assertEqual(r2["run_state"], "BLOCKED")
        self.assertEqual(r2["step"], 5)
        self.assertFalse(r2["budget_exceeded"])
        r3 = runner.run(self.make("budget"), self.STEPS, lim, d)
        self.assertEqual(r3["run_state"], "BLOCKED")
        self.assertEqual(r3["step"], 5)
        tok_lim = runner.Limits(100, 3 * 4 * 32, 600)  # cabe 3 passos de 128 tokens
        r4 = runner.run(self.make("tok"), self.STEPS, tok_lim, self.tmp / "tok", tokens_per_step=128)
        self.assertEqual((r4["run_state"], r4["step"]), ("BLOCKED", 3))

    def test_blob_gc_keeps_referenced(self):
        d = self.tmp / "gc"
        tr = self.make("gc")
        runner.run(tr, 6, self.limits, d, checkpoint_every=2, keep_last=2)
        states = [ckpt_mod.load_checkpoint(p)[0] for p in ckpt_mod.list_checkpoints(d)]
        keep = tr.referenced_blobs(states)
        tr.store.gc(keep)
        self.assertEqual({p.stem for p in (d / "blobs").glob("*.pt")}, keep)
        for s in states:
            tr.store.get(s["model"]["blob"])


@unittest.skipUnless(HAS_TORCH, "torch ausente (CI); rodar localmente")
class EvalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tok = ByteTokenizer()
        self.model = CausalLM(PRESETS["tiny"]).eval()
        self.docs = [self.tok.encode(t) for t in ("viga", "a carga distribuída", "x" * 150)]

    def direct(self, ids):
        seq = torch.tensor([[self.tok.bos_id] + ids])
        logits, _ = self.model(seq[:, :-1])
        return F.cross_entropy(logits.double()[0], seq[0, 1:], reduction="sum").item()

    def test_matches_direct_forward_when_doc_fits(self):
        nll = model_doc_nll(self.model, self.docs[:2], bos_id=1, pad_id=0, seq_len=64, batch_size=2)
        for got, ids in zip(nll, self.docs[:2]):
            self.assertAlmostEqual(got, self.direct(ids), places=4)

    def test_long_doc_and_batching_do_not_change_totals(self):
        a = model_doc_nll(self.model, self.docs, bos_id=1, pad_id=0, seq_len=64, batch_size=1)
        b = model_doc_nll(self.model, self.docs, bos_id=1, pad_id=0, seq_len=64, batch_size=5)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=4)
        # doc de 150 tokens em janelas de 64: perde contexto entre janelas, mas o total é finito e positivo
        self.assertTrue(math.isfinite(a[2]) and a[2] > 0)

    def test_multi_window_doc_total_is_sum_of_windows(self):
        # R1 B1 (PR #56): 166 tokens em janelas de 64 -> 64, 64, 38; o total soma todas as janelas
        ids = self.tok.encode("x" * 70 + "viga de aço " * 8)
        seq = [self.tok.bos_id] + ids
        T, expected = 64, 0.0
        with torch.no_grad():
            for s in range(0, len(ids), T):
                tgt = seq[s + 1:s + T + 1]
                inp = seq[s:s + len(tgt)]
                logits, _ = self.model(torch.tensor([inp]))
                expected += F.cross_entropy(logits.double()[0], torch.tensor(tgt), reduction="sum").item()
        for bs in (1, 3):
            got = model_doc_nll(self.model, [ids, self.tok.encode("curto")], bos_id=1, pad_id=0, seq_len=T,
                                batch_size=bs)[0]
            self.assertLess(abs(got - expected), 1e-6 * max(1.0, expected), bs)

if __name__ == "__main__":
    unittest.main()
