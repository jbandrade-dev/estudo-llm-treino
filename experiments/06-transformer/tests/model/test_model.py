"""Tests for the 06B causal transformer (issue #18). stdlib unittest.

Torch-free tests always run (CI has no torch): config validation, exact
parameter counts and preset sizes, the NumPy reference forward (shapes,
causality, GQA/RoPE, loss) and the byte tokenizer fixture. Tests that need
torch are skipped when the real package is absent; run them locally with a
torch install (see model/NOTES.md).

Run (from repo root):
  PYTHONPATH=experiments/06-transformer python -m unittest discover -s experiments/06-transformer/tests/model -v
"""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import numpy as np  # noqa: E402

from model.config import GPTConfig, PRESETS, count_params, get_preset, param_shapes  # noqa: E402
from model.data_utils import IGNORE_INDEX, ByteTokenizer, TokenizerProtocol, shift_targets  # noqa: E402
from model.numpy_ref import cross_entropy_numpy, forward_numpy, init_params_numpy  # noqa: E402


def _real_torch_available() -> bool:
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return False
    import torch
    return hasattr(torch, "nn")


HAS_TORCH = _real_torch_available()

TINY = PRESETS["tiny"]
VARIANTS = {
    "mha-learned": TINY,
    "gqa-rope": TINY.replace(n_kv_head=2, pos="rope"),
    "mqa-untied": TINY.replace(n_kv_head=1, tie_embeddings=False),
}


class TestConfig(unittest.TestCase):
    def test_presets_in_budget(self):
        for name in ("s5m", "m15m", "l30m"):
            n = count_params(PRESETS[name])
            self.assertGreaterEqual(n, 5_000_000, name)
            self.assertLessEqual(n, 30_000_000, name)
        self.assertLess(count_params(TINY), 1_000_000)

    def test_count_matches_shapes_by_hand(self):
        c = GPTConfig(vocab_size=10, d_model=8, n_layer=2, n_head=2, max_seq_len=5, n_kv_head=1, d_ff=12)
        hd = 4
        per_layer = 8 + 8 * 8 + 2 * (hd * 8) + 8 * 8 + 8 + 2 * 12 * 8
        self.assertEqual(count_params(c), 10 * 8 + 5 * 8 + 2 * per_layer + 8)
        self.assertEqual(count_params(c.replace(tie_embeddings=False)), count_params(c) + 10 * 8)
        self.assertEqual(count_params(c.replace(pos="rope")), count_params(c) - 5 * 8)
        self.assertEqual(count_params(c, exclude_embeddings=True), count_params(c) - 10 * 8 - 5 * 8)

    def test_invalid_configs(self):
        bad = [
            dict(d_model=10, n_head=3),
            dict(n_kv_head=3),
            dict(n_kv_head=0),
            dict(pos="alibi"),
            dict(dropout=1.0),
            dict(vocab_size=0),
            dict(n_layer=True),
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                TINY.replace(**change)
        with self.assertRaises(ValueError):
            GPTConfig(vocab_size=10, d_model=6, n_layer=1, n_head=2, max_seq_len=4, pos="rope")  # hd=3 odd

    def test_get_preset(self):
        self.assertEqual(get_preset("s5m", vocab_size=4000).vocab_size, 4000)
        with self.assertRaises(KeyError):
            get_preset("nope")


class TestNumpyReference(unittest.TestCase):
    def test_shapes_and_param_names(self):
        for name, cfg in VARIANTS.items():
            with self.subTest(name):
                p = init_params_numpy(cfg, seed=0)
                self.assertEqual({k: v.shape for k, v in p.items()}, param_shapes(cfg))
                self.assertEqual(sum(v.size for v in p.values()), count_params(cfg))
                idx = np.random.default_rng(1).integers(0, cfg.vocab_size, size=(3, 17))
                logits = forward_numpy(p, cfg, idx)
                self.assertEqual(logits.shape, (3, 17, cfg.vocab_size))
                self.assertTrue(np.all(np.isfinite(logits)))

    def test_causality(self):
        rng = np.random.default_rng(2)
        for name, cfg in VARIANTS.items():
            p = init_params_numpy(cfg, seed=3)
            T = 20
            idx = rng.integers(0, cfg.vocab_size, size=(2, T))
            base = forward_numpy(p, cfg, idx)
            for t in (0, 7, T - 2):
                with self.subTest(name=name, t=t):
                    alt = idx.copy()
                    alt[:, t + 1:] = rng.integers(0, cfg.vocab_size, size=(2, T - t - 1))
                    out = forward_numpy(p, cfg, alt)
                    np.testing.assert_allclose(out[:, : t + 1], base[:, : t + 1], rtol=0, atol=1e-12)
                    self.assertFalse(np.allclose(out[:, t + 1:], base[:, t + 1:]))

    def test_prefix_consistency(self):
        cfg = VARIANTS["gqa-rope"]
        p = init_params_numpy(cfg, seed=4)
        idx = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(1, 16))
        full = forward_numpy(p, cfg, idx)
        np.testing.assert_allclose(forward_numpy(p, cfg, idx[:, :9]), full[:, :9], atol=1e-12)

    def test_batch_independence(self):
        cfg = TINY
        p = init_params_numpy(cfg, seed=6)
        idx = np.random.default_rng(7).integers(0, cfg.vocab_size, size=(3, 10))
        full = forward_numpy(p, cfg, idx)
        np.testing.assert_allclose(forward_numpy(p, cfg, idx[1:2]), full[1:2], atol=1e-12)

    def test_learned_pos_is_position_sensitive(self):
        cfg = TINY
        p = init_params_numpy(cfg, seed=8)
        out = forward_numpy(p, cfg, np.full((1, 5), 42))
        self.assertFalse(np.allclose(out[0, 0], out[0, 4]))

    def test_rejects_bad_input(self):
        p = init_params_numpy(TINY, seed=0)
        with self.assertRaises(ValueError):
            forward_numpy(p, TINY, np.zeros((1, TINY.max_seq_len + 1), dtype=np.int64))
        with self.assertRaises(ValueError):
            forward_numpy(p, TINY, np.array([[TINY.vocab_size]]))
        with self.assertRaises(ValueError):
            forward_numpy(p, TINY, np.array([1, 2, 3]))

    def test_initial_loss_near_uniform(self):
        cfg = TINY
        p = init_params_numpy(cfg, seed=9)
        ids = np.random.default_rng(10).integers(0, cfg.vocab_size, size=(4, 33))
        idx, tgt = shift_targets(ids)
        loss = cross_entropy_numpy(forward_numpy(p, cfg, idx), tgt)
        self.assertLess(abs(loss - math.log(cfg.vocab_size)), 0.5)

    def test_cross_entropy_by_hand_and_ignore(self):
        logits = np.log(np.array([[[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]]]))
        self.assertAlmostEqual(cross_entropy_numpy(logits, [[0, 2]]), -(math.log(0.5) + math.log(0.8)) / 2)
        self.assertAlmostEqual(cross_entropy_numpy(logits, [[IGNORE_INDEX, 2]]), -math.log(0.8))
        with self.assertRaises(ValueError):
            cross_entropy_numpy(logits, [[IGNORE_INDEX, IGNORE_INDEX]])

    def test_loss_at_t_depends_only_on_target_t_plus_1(self):
        """Changing ids[t+1] (target of position t) changes only the loss term of position t."""
        cfg = TINY
        p = init_params_numpy(cfg, seed=11)
        ids = np.random.default_rng(12).integers(3, cfg.vocab_size, size=(1, 12))
        idx, tgt = shift_targets(ids)
        logits = forward_numpy(p, cfg, idx)
        t = 10  # last position: ids[11] is only a target, never an input
        terms = []
        for alt in (ids, np.concatenate([ids[:, :11], (ids[:, 11:] + 1) % cfg.vocab_size], axis=1)):
            _, tg = shift_targets(alt)
            per_pos = [cross_entropy_numpy(logits[:, j:j + 1], tg[:, j:j + 1]) for j in range(tg.shape[1])]
            terms.append(per_pos)
        self.assertEqual(terms[0][:t], terms[1][:t])
        self.assertNotEqual(terms[0][t], terms[1][t])


class TestDataUtils(unittest.TestCase):
    def test_byte_tokenizer_roundtrip_and_layout(self):
        tok = ByteTokenizer()
        self.assertIsInstance(tok, TokenizerProtocol)
        for s in ["", "Tensão σ = F/A ≤ 250 MPa", "ÇÃO çã\n\t", "∫₀¹ x² dx = 1/3 🙂"]:
            ids = tok.encode(s)
            self.assertTrue(all(3 <= i < tok.vocab_size for i in ids))
            self.assertEqual(tok.decode(ids), s)
        self.assertEqual((tok.pad_id, tok.bos_id, tok.eos_id, tok.vocab_size), (0, 1, 2, 259))
        self.assertEqual(tok.vocab_size, TINY.vocab_size)
        self.assertEqual(tok.decode([1] + tok.encode("a") + [2, 0]), "a")
        with self.assertRaises(ValueError):
            tok.decode([259])

    def test_shift_targets(self):
        idx, tgt = shift_targets([[5, 6, 7, 0]], pad_id=0)
        np.testing.assert_array_equal(idx, [[5, 6, 7]])
        np.testing.assert_array_equal(tgt, [[6, 7, IGNORE_INDEX]])
        with self.assertRaises(ValueError):
            shift_targets([4])


@unittest.skipUnless(HAS_TORCH, "torch not installed (CI); run locally")
class TestTorchModel(unittest.TestCase):
    def setUp(self):
        import torch
        from model.bigram import BigramLM
        from model.gpt import CausalLM
        self.torch, self.CausalLM, self.BigramLM = torch, CausalLM, BigramLM
        torch.manual_seed(0)

    def test_param_count_matches_formula(self):
        for name, cfg in list(VARIANTS.items()) + [(k, PRESETS[k]) for k in ("s5m", "m15m", "l30m")]:
            with self.subTest(name):
                m = self.CausalLM(cfg)
                self.assertEqual(m.num_params(), count_params(cfg))
                self.assertEqual(m.num_params(exclude_embeddings=True), count_params(cfg, exclude_embeddings=True))
                self.assertEqual({k: tuple(v.shape) for k, v in m.state_dict().items()}, param_shapes(cfg))

    def test_parity_with_numpy_reference(self):
        torch = self.torch
        for name, cfg in VARIANTS.items():
            with self.subTest(name):
                p = init_params_numpy(cfg, seed=13)
                m = self.CausalLM(cfg).double().eval()
                m.load_numpy_params(p)
                idx = np.random.default_rng(14).integers(0, cfg.vocab_size, size=(2, 19))
                logits, _ = m(torch.as_tensor(idx))
                np.testing.assert_allclose(logits.detach().numpy(), forward_numpy(p, cfg, idx), atol=1e-9)

    def test_loss_matches_numpy_and_ignore_index(self):
        torch = self.torch
        cfg = TINY
        p = init_params_numpy(cfg, seed=15)
        m = self.CausalLM(cfg).double().eval()
        m.load_numpy_params(p)
        ids = np.random.default_rng(16).integers(3, cfg.vocab_size, size=(2, 12))
        ids[1, -3:] = 0
        idx, tgt = shift_targets(ids, pad_id=0)
        logits, loss = m(torch.as_tensor(idx), torch.as_tensor(tgt))
        self.assertAlmostEqual(loss.item(), cross_entropy_numpy(logits.detach().numpy(), tgt), places=6)

    def test_causality_torch(self):
        torch = self.torch
        for name, cfg in VARIANTS.items():
            with self.subTest(name):
                m = self.CausalLM(cfg).double().eval()
                idx = torch.randint(0, cfg.vocab_size, (2, 24))
                base, _ = m(idx)
                alt = idx.clone()
                alt[:, 12:] = torch.randint(0, cfg.vocab_size, (2, 12))
                out, _ = m(alt)
                torch.testing.assert_close(out[:, :12], base[:, :12], rtol=0, atol=1e-12)

    def test_causal_gradient(self):
        """d logits[:, t] / d embeddings[:, s] == 0 for s > t."""
        torch = self.torch
        cfg = VARIANTS["gqa-rope"]
        m = self.CausalLM(cfg).double().eval()
        T, t = 10, 4
        emb = m.tok_emb(torch.randint(0, cfg.vocab_size, (1, T))).detach().requires_grad_(True)
        from model.gpt import rope_cache
        rope = rope_cache(cfg.head_dim, T, cfg.rope_base, "cpu", emb.dtype)
        x = emb
        for b in m.blocks:
            x = b(x, rope)
        x[0, t].sum().backward()
        self.assertEqual(emb.grad[0, t + 1:].abs().max().item(), 0.0)
        self.assertGreater(emb.grad[0, : t + 1].abs().max().item(), 0.0)

    def test_every_param_gets_gradient(self):
        torch = self.torch
        for name, cfg in VARIANTS.items():
            with self.subTest(name):
                m = self.CausalLM(cfg)
                ids = torch.randint(0, cfg.vocab_size, (2, 17))
                _, loss = m(ids[:, :-1], ids[:, 1:])
                loss.backward()
                for pn, prm in m.named_parameters():
                    self.assertIsNotNone(prm.grad, pn)
                    self.assertTrue(torch.isfinite(prm.grad).all(), pn)
                    self.assertGreater(prm.grad.abs().sum().item(), 0.0, pn)

    def test_gradcheck_small(self):
        torch = self.torch
        cfg = GPTConfig(vocab_size=11, d_model=8, n_layer=1, n_head=2, n_kv_head=1, max_seq_len=6, pos="rope")
        m = self.CausalLM(cfg).double()
        ids = torch.randint(0, 11, (1, 6))
        # gradcheck of the loss wrt the input embeddings (attention, RoPE, GQA, MLP, norms)
        emb = m.tok_emb(ids[:, :-1]).detach().requires_grad_(True)

        def loss_of(e):
            x = e
            from model.gpt import rope_cache
            rope = rope_cache(cfg.head_dim, e.shape[1], cfg.rope_base, "cpu", e.dtype)
            for b in m.blocks:
                x = b(x, rope)
            logits = m.norm_f(x) @ m.tok_emb.weight.t()
            return torch.nn.functional.cross_entropy(logits.reshape(-1, 11), ids[:, 1:].reshape(-1))

        self.assertTrue(torch.autograd.gradcheck(loss_of, (emb,), eps=1e-6, atol=1e-5))

    def test_initial_loss_and_micro_overfit(self):
        torch = self.torch
        torch.manual_seed(0)
        tok = ByteTokenizer()
        text = "A tensão admissível do aço é 250 MPa."
        ids = torch.tensor([tok.encode(text)[:33]])
        idx, tgt = ids[:, :-1], ids[:, 1:]
        m = self.CausalLM(TINY)
        _, loss0 = m(idx, tgt)
        self.assertLess(abs(loss0.item() - math.log(TINY.vocab_size)), 0.5)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
        for step in range(300):
            _, loss = m(idx, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if loss.item() < 0.1:
                break
        self.assertLess(loss.item(), 0.1, f"no overfit after {step + 1} steps")
        out = m.generate(ids[:, :1], max_new_tokens=idx.shape[1])
        self.assertEqual(out[0].tolist(), ids[0].tolist())

    def test_bigram_baseline(self):
        torch = self.torch
        bg = self.BigramLM(TINY.vocab_size)
        ids = torch.randint(0, TINY.vocab_size, (2, 9))
        logits, loss = bg(ids[:, :-1], ids[:, 1:])
        self.assertEqual(tuple(logits.shape), (2, 8, TINY.vocab_size))
        self.assertLess(abs(loss.item() - math.log(TINY.vocab_size)), 0.05)
        self.assertEqual(bg.num_params(), TINY.vocab_size ** 2)

    def test_rejects_too_long_and_generate_crops(self):
        torch = self.torch
        m = self.CausalLM(TINY)
        with self.assertRaises(ValueError):
            m(torch.zeros((1, TINY.max_seq_len + 1), dtype=torch.long))
        out = m.generate(torch.zeros((1, TINY.max_seq_len), dtype=torch.long), max_new_tokens=3)
        self.assertEqual(out.shape[1], TINY.max_seq_len + 3)
        m.train()
        g = torch.Generator().manual_seed(0)
        out2 = m.generate(torch.zeros((1, 2), dtype=torch.long), 4, temperature=1.0, top_k=5, generator=g)
        self.assertEqual(out2.shape[1], 6)
        self.assertTrue(m.training)

    def test_loss_dtype_follows_logits(self):
        torch = self.torch
        ids = torch.randint(3, TINY.vocab_size, (2, 9))
        _, l64 = self.CausalLM(TINY).double()(ids[:, :-1], ids[:, 1:])
        self.assertEqual(l64.dtype, torch.float64)
        _, lbf = self.CausalLM(TINY).to(torch.bfloat16)(ids[:, :-1], ids[:, 1:])
        self.assertEqual(lbf.dtype, torch.float32)  # half precision is upcast for the loss

    def test_top_k_1_equals_greedy(self):
        torch = self.torch
        m = self.CausalLM(TINY).eval()
        ctx = torch.tensor([[3, 4]])
        g = torch.Generator().manual_seed(0)
        greedy = m.generate(ctx, 6, temperature=0.0)
        self.assertTrue(torch.equal(greedy, m.generate(ctx, 6, temperature=5.0, top_k=1, generator=g)))

    def test_shift_targets_torch_tensor(self):
        torch = self.torch
        ids = torch.tensor([[5, 6, 7, 0]])
        idx, tgt = shift_targets(ids, pad_id=0)
        self.assertIsInstance(tgt, torch.Tensor)
        self.assertEqual((idx.tolist(), tgt.tolist()), ([[5, 6, 7]], [[6, 7, IGNORE_INDEX]]))
        self.assertEqual(ids.tolist(), [[5, 6, 7, 0]])

    def test_bigram_depends_on_current_token(self):
        torch = self.torch
        bg = self.BigramLM(TINY.vocab_size)
        a, _ = bg(torch.tensor([[5, 6, 7]]))
        b, _ = bg(torch.tensor([[5, 9, 7]]))
        self.assertFalse(torch.equal(a[:, 1], b[:, 1]))
        torch.testing.assert_close(a[:, [0, 2]], b[:, [0, 2]])

    def test_dropout_only_in_training(self):
        torch = self.torch
        cfg = TINY.replace(dropout=0.2)
        m = self.CausalLM(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, 16))
        m.eval()
        a, _ = m(ids)
        b, _ = m(ids)
        torch.testing.assert_close(a, b)
        m.train()
        c, _ = m(ids)
        self.assertFalse(torch.allclose(a, c))


if __name__ == "__main__":
    unittest.main()
