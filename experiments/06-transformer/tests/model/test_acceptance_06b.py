"""Testes de aceitação da issue #18 (06B): transformer causal próprio 5–30M.

Escritos por sessão independente do executor (contrato em
ACCEPTANCE_CONTRACT_06B.md). Caixa-preta sobre a API pública combinada:
model.config, model.numpy_ref, model.data_utils (sem torch, rodam no CI) e
model.gpt / model.bigram (com torch, pulados quando o torch real não existe).
Os oráculos (log-softmax, perda t+1) são próprios deste arquivo.

Rodar (raiz do repositório):
  python -m unittest discover -s experiments/06-transformer/tests/model -v
"""
import dataclasses
import importlib
import importlib.util
import math
import sys
import time
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]  # experiments/06-transformer
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import numpy as np  # noqa: E402


def _real_torch_available():
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return False
    import torch
    return hasattr(torch, "nn")


HAS_TORCH = _real_torch_available()
needs_torch = unittest.skipUnless(HAS_TORCH, "torch real não instalado (CI não tem torch)")


def _mod(name):
    return importlib.import_module(f"model.{name}")


def _tiny(**over):
    cfg_mod = _mod("config")
    base = dict(vocab_size=64, d_model=32, n_layer=2, n_head=4, max_seq_len=16, dropout=0.0)
    base.update(over)
    return dataclasses.replace(cfg_mod.PRESETS["tiny"], **base)


def _oracle_log_softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _oracle_next_token_loss(logits, targets, ignore_index=-100):
    """Média de -log p(alvo) nas posições não ignoradas; targets[b, t] é o token em t+1."""
    lp = _oracle_log_softmax(np.asarray(logits, dtype=np.float64))
    total, n = 0.0, 0
    B, T = targets.shape
    for b in range(B):
        for t in range(T):
            if targets[b, t] == ignore_index:
                continue
            total -= lp[b, t, targets[b, t]]
            n += 1
    return total / n


def _tokens(rng, cfg, B=2, T=None):
    return rng.integers(0, cfg.vocab_size, size=(B, T or cfg.max_seq_len), dtype=np.int64)


class ImportHygiene(unittest.TestCase):
    def test_cpu_modules_do_not_import_torch(self):
        import subprocess
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import model.config, model.numpy_ref, model.data_utils\n"
            "assert 'torch' not in sys.modules, 'módulos de CI importaram torch'\n" % str(EXP)
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class ConfigAndParameterCount(unittest.TestCase):
    def test_presets_are_in_the_5_to_30m_band(self):
        cfg = _mod("config")
        for name in ("s5m", "m15m", "l30m"):
            n = cfg.count_params(cfg.PRESETS[name])
            self.assertIsInstance(n, int)
            self.assertTrue(5_000_000 <= n <= 30_000_000, (name, n))
        sizes = [cfg.count_params(cfg.PRESETS[k]) for k in ("s5m", "m15m", "l30m")]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(len(set(sizes)), 3)
        self.assertLess(cfg.count_params(cfg.PRESETS["tiny"]), 1_000_000)

    def test_count_matches_numpy_parameters(self):
        cfg_mod, ref = _mod("config"), _mod("numpy_ref")
        variants = [_tiny(), _tiny(tie_embeddings=False), _tiny(n_layer=3, d_model=48, n_head=6),
                    _tiny(pos="rope"), _tiny(n_kv_head=2)]
        for cfg in variants:
            with self.subTest(cfg=cfg):
                params = ref.init_params_numpy(cfg, 0)
                unique = {id(v): v for v in params.values()}
                self.assertEqual(cfg_mod.count_params(cfg), sum(int(v.size) for v in unique.values()))
                for k, v in params.items():
                    self.assertEqual(v.dtype, np.float64, k)
                    self.assertTrue(np.isfinite(v).all(), k)

    def test_count_grows_with_depth_and_width(self):
        c = _mod("config")
        base = c.count_params(_tiny())
        self.assertGreater(c.count_params(_tiny(n_layer=3)), base)
        self.assertGreater(c.count_params(_tiny(d_model=64)), base)
        self.assertGreater(c.count_params(_tiny(tie_embeddings=False)), c.count_params(_tiny(tie_embeddings=True)))

    def test_invalid_config_rejected(self):
        ref = _mod("numpy_ref")
        with self.assertRaises((ValueError, AssertionError, TypeError)):
            ref.init_params_numpy(_tiny(d_model=30, n_head=4), 0)  # d_model não divisível por n_head


class NumpyReferenceForward(unittest.TestCase):
    """Roda no CI: causalidade, shapes e perda t+1 na referência NumPy."""

    def _variants(self):
        return {"learned": _tiny(), "rope": _tiny(pos="rope"), "gqa": _tiny(n_kv_head=2),
                "untied": _tiny(tie_embeddings=False)}

    def test_shapes_and_finiteness(self):
        ref = _mod("numpy_ref")
        rng = np.random.default_rng(0)
        for name, cfg in self._variants().items():
            with self.subTest(variant=name):
                p = ref.init_params_numpy(cfg, 1)
                for T in (1, 5, cfg.max_seq_len):
                    logits = ref.forward_numpy(p, cfg, _tokens(rng, cfg, 3, T))
                    self.assertEqual(logits.shape, (3, T, cfg.vocab_size))
                    self.assertTrue(np.isfinite(logits).all())

    def test_sequence_longer_than_context_is_rejected(self):
        ref = _mod("numpy_ref")
        cfg = _tiny()
        p = ref.init_params_numpy(cfg, 1)
        with self.assertRaises(ValueError):
            ref.forward_numpy(p, cfg, np.zeros((1, cfg.max_seq_len + 1), dtype=np.int64))

    def test_no_future_leak(self):
        ref = _mod("numpy_ref")
        for name, cfg in self._variants().items():
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed)
                p = ref.init_params_numpy(cfg, seed)
                idx = _tokens(rng, cfg)
                base = ref.forward_numpy(p, cfg, idx)
                for t in range(cfg.max_seq_len - 1):
                    other = idx.copy()
                    other[:, t + 1:] = (other[:, t + 1:] + 1 + rng.integers(0, cfg.vocab_size - 1)) % cfg.vocab_size
                    out = ref.forward_numpy(p, cfg, other)
                    with self.subTest(variant=name, seed=seed, t=t):
                        np.testing.assert_allclose(out[:, :t + 1], base[:, :t + 1], rtol=0, atol=1e-9)
                        self.assertGreater(np.abs(out[:, t + 1:] - base[:, t + 1:]).max(), 1e-9)

    def test_prefix_consistency(self):
        ref = _mod("numpy_ref")
        cfg = _tiny()
        p = ref.init_params_numpy(cfg, 3)
        idx = _tokens(np.random.default_rng(3), cfg)
        full = ref.forward_numpy(p, cfg, idx)
        for T in (1, 4, 9):
            np.testing.assert_allclose(ref.forward_numpy(p, cfg, idx[:, :T]), full[:, :T], rtol=0, atol=1e-9)

    def test_past_is_actually_used(self):
        """Mata o mutante 'sem atenção': logits em t dependem de tokens anteriores a t."""
        ref = _mod("numpy_ref")
        for name, cfg in self._variants().items():
            rng = np.random.default_rng(7)
            p = ref.init_params_numpy(cfg, 7)
            idx = _tokens(rng, cfg)
            base = ref.forward_numpy(p, cfg, idx)
            for j in (0, 3):
                other = idx.copy()
                other[:, j] = (other[:, j] + 1) % cfg.vocab_size
                out = ref.forward_numpy(p, cfg, other)
                with self.subTest(variant=name, j=j):
                    self.assertGreater(np.abs(out[:, -1] - base[:, -1]).max(), 1e-9)

    def test_batch_rows_are_independent(self):
        ref = _mod("numpy_ref")
        cfg = _tiny()
        p = ref.init_params_numpy(cfg, 5)
        idx = _tokens(np.random.default_rng(5), cfg, 3)
        full = ref.forward_numpy(p, cfg, idx)
        np.testing.assert_allclose(ref.forward_numpy(p, cfg, idx[1:2]), full[1:2], rtol=0, atol=1e-9)

    def test_init_is_seeded(self):
        ref = _mod("numpy_ref")
        cfg = _tiny()
        a, b, c = (ref.init_params_numpy(cfg, s) for s in (0, 0, 1))
        self.assertEqual(sorted(a), sorted(b))
        self.assertTrue(all(np.array_equal(a[k], b[k]) for k in a))
        self.assertTrue(any(not np.array_equal(a[k], c[k]) for k in a))


class LossIsNextToken(unittest.TestCase):
    def test_shift_targets(self):
        du = _mod("data_utils")
        ids = np.arange(10, 20, dtype=np.int64).reshape(1, 10)
        idx, tgt = du.shift_targets(ids)
        np.testing.assert_array_equal(np.asarray(idx), ids[:, :-1])
        np.testing.assert_array_equal(np.asarray(tgt), ids[:, 1:])

    def test_cross_entropy_matches_independent_oracle(self):
        ref = _mod("numpy_ref")
        rng = np.random.default_rng(11)
        logits = rng.normal(size=(3, 7, 13)) * 3
        targets = rng.integers(0, 13, size=(3, 7))
        self.assertAlmostEqual(float(ref.cross_entropy_numpy(logits, targets)),
                               _oracle_next_token_loss(logits, targets), places=10)
        masked = targets.copy()
        masked[0, :3] = -100
        masked[2, 5] = -100
        self.assertAlmostEqual(float(ref.cross_entropy_numpy(logits, masked, ignore_index=-100)),
                               _oracle_next_token_loss(logits, masked), places=10)

    def test_uniform_logits_give_ln_v(self):
        ref = _mod("numpy_ref")
        loss = float(ref.cross_entropy_numpy(np.zeros((2, 5, 64)), np.zeros((2, 5), dtype=np.int64)))
        self.assertAlmostEqual(loss, math.log(64), places=12)

    def test_shifted_label_mutation_is_visible(self):
        """Num modelo que copia a entrada, alvo t (errado) dá perda ~0 e alvo t+1 dá perda alta."""
        ref, du = _mod("numpy_ref"), _mod("data_utils")
        rng = np.random.default_rng(13)
        ids = rng.integers(0, 17, size=(4, 12))
        idx, tgt = (np.asarray(a) for a in du.shift_targets(ids))
        copy_logits = np.full((4, 11, 17), -30.0)
        for b in range(4):
            for t in range(11):
                copy_logits[b, t, idx[b, t]] = 30.0
        wrong = float(ref.cross_entropy_numpy(copy_logits, idx))
        right = float(ref.cross_entropy_numpy(copy_logits, tgt))
        self.assertLess(wrong, 1e-6)
        self.assertGreater(right, 10.0)
        self.assertAlmostEqual(right, _oracle_next_token_loss(copy_logits, tgt), places=8)

    def test_end_to_end_loss_on_reference_forward(self):
        ref, du = _mod("numpy_ref"), _mod("data_utils")
        cfg = _tiny()
        p = ref.init_params_numpy(cfg, 2)
        ids = _tokens(np.random.default_rng(2), cfg, 2, cfg.max_seq_len)
        idx, tgt = (np.asarray(a) for a in du.shift_targets(ids))
        logits = ref.forward_numpy(p, cfg, idx)
        loss = float(ref.cross_entropy_numpy(logits, tgt))
        self.assertAlmostEqual(loss, _oracle_next_token_loss(logits, tgt), places=10)
        self.assertLess(abs(loss - math.log(cfg.vocab_size)), 1.0)


class ByteTokenizerFixture(unittest.TestCase):
    SAMPLES = ["", "Armário de 1200 mm × 600 mm, MDF 18 mm; R$ 150/m².", "ação AÇÃO Ç ç",
               '{"action":"calculate","args":{"width_mm":1200}}', "linha1\r\nlinha2\t fim  ", "Ø35 ± 0,5 µm ≤ 2³ 🙂",
               "café café"]

    def test_roundtrip_and_ranges(self):
        tok = _mod("data_utils").ByteTokenizer()
        specials = {tok.pad_id, tok.bos_id, tok.eos_id}
        self.assertEqual(len(specials), 3)
        self.assertEqual(tok.vocab_size, 259)
        for s in self.SAMPLES + ["<pad><bos><eos>"]:
            ids = list(tok.encode(s))
            self.assertEqual(tok.decode(ids), s)
            self.assertEqual(len(ids), len(s.encode("utf-8")))
            self.assertTrue(all(0 <= i < tok.vocab_size for i in ids))
            self.assertFalse(specials & set(ids), s)


@needs_torch
class TorchModel(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def _model(self, cfg, seed=0):
        self.torch.manual_seed(seed)
        m = _mod("gpt").CausalLM(cfg).double()
        m.eval()
        return m

    def _idx(self, cfg, seed=0, B=2, T=None):
        return self.torch.from_numpy(_tokens(np.random.default_rng(seed), cfg, B, T))

    def test_forward_contract(self):
        cfg = _tiny()
        m = self._model(cfg)
        idx = self._idx(cfg)
        logits, loss = m(idx)
        self.assertEqual(tuple(logits.shape), (2, cfg.max_seq_len, cfg.vocab_size))
        self.assertIsNone(loss)
        logits2, loss2 = m(idx, targets=idx)
        self.assertEqual(loss2.dim(), 0)
        self.assertTrue(self.torch.isfinite(loss2))
        with self.assertRaises(ValueError):
            m(self.torch.zeros((1, cfg.max_seq_len + 1), dtype=self.torch.long))

    def test_no_future_leak(self):
        for name, cfg in {"learned": _tiny(), "rope": _tiny(pos="rope"), "gqa": _tiny(n_kv_head=2)}.items():
            m = self._model(cfg)
            idx = self._idx(cfg)
            with self.torch.no_grad():
                base = m(idx)[0]
                for t in range(cfg.max_seq_len - 1):
                    other = idx.clone()
                    other[:, t + 1:] = (other[:, t + 1:] + 1) % cfg.vocab_size
                    out = m(other)[0]
                    with self.subTest(variant=name, t=t):
                        self.assertLess((out[:, :t + 1] - base[:, :t + 1]).abs().max().item(), 1e-9)
                        self.assertGreater((out[:, t + 1:] - base[:, t + 1:]).abs().max().item(), 1e-9)

    def test_no_future_gradient(self):
        """A perda em posições <= t não tem gradiente em relação a embeddings de posições > t."""
        cfg = _tiny()
        m = self._model(cfg)
        idx = self._idx(cfg, B=1)
        captured = {}
        emb = next(mod for mod in m.modules() if isinstance(mod, self.torch.nn.Embedding)
                   and mod.num_embeddings == cfg.vocab_size)

        def hook(_mod_, _inp, out):
            out.retain_grad()
            captured["e"] = out

        h = emb.register_forward_hook(hook)
        try:
            t = 6
            logits, _ = m(idx)
            logits[0, :t + 1].sum().backward()
        finally:
            h.remove()
        g = captured["e"].grad
        self.assertEqual(float(g[0, t + 1:].abs().max()), 0.0)
        self.assertGreater(float(g[0, :t + 1].abs().max()), 0.0)

    def test_parity_with_numpy_reference(self):
        ref = _mod("numpy_ref")
        for name, cfg in {"learned": _tiny(), "rope": _tiny(pos="rope"), "gqa": _tiny(n_kv_head=2),
                          "untied": _tiny(tie_embeddings=False)}.items():
            with self.subTest(variant=name):
                p = ref.init_params_numpy(cfg, 4)
                m = _mod("gpt").CausalLM(cfg).double()
                m.load_state_dict({k: self.torch.from_numpy(np.array(v)) for k, v in p.items()}, strict=True)
                m.eval()
                idx_np = _tokens(np.random.default_rng(4), cfg)
                with self.torch.no_grad():
                    got = m(self.torch.from_numpy(idx_np))[0].numpy()
                np.testing.assert_allclose(got, ref.forward_numpy(p, cfg, idx_np), rtol=0, atol=1e-5)

    def test_parameter_count_matches_pure_python(self):
        c = _mod("config")
        for cfg in (_tiny(), _tiny(tie_embeddings=False), _tiny(pos="rope"), _tiny(n_kv_head=2), c.PRESETS["tiny"]):
            m = _mod("gpt").CausalLM(cfg)
            unique = {id(p): p.numel() for p in m.parameters()}
            self.assertEqual(sum(unique.values()), c.count_params(cfg))
            self.assertEqual(m.num_params(), c.count_params(cfg))

    def test_loss_is_next_token_cross_entropy(self):
        cfg = _tiny()
        m = self._model(cfg)
        ids = _tokens(np.random.default_rng(9), cfg, 3, cfg.max_seq_len)
        idx, tgt = ids[:, :-1], ids[:, 1:].copy()
        logits, loss = m(self.torch.from_numpy(idx), targets=self.torch.from_numpy(tgt))
        self.assertAlmostEqual(loss.item(), _oracle_next_token_loss(logits.detach().numpy(), tgt), places=8)
        self.assertGreater(abs(loss.item() - _oracle_next_token_loss(logits.detach().numpy(), idx)), 1e-3)
        tgt[0, :4] = -100
        _, masked = m(self.torch.from_numpy(idx), targets=self.torch.from_numpy(tgt))
        self.assertAlmostEqual(masked.item(), _oracle_next_token_loss(logits.detach().numpy(), tgt), places=8)

    def test_initial_loss_near_uniform(self):
        cfg = _tiny()
        m = self._model(cfg)
        ids = _tokens(np.random.default_rng(1), cfg, 8, cfg.max_seq_len)
        _, loss = m(self.torch.from_numpy(ids[:, :-1]), targets=self.torch.from_numpy(ids[:, 1:]))
        self.assertLess(abs(loss.item() - math.log(cfg.vocab_size)), 0.5)

    def test_every_parameter_gets_finite_nonzero_gradient(self):
        for cfg in (_tiny(), _tiny(pos="rope"), _tiny(n_kv_head=2)):
            m = self._model(cfg)
            m.train()
            ids = _tokens(np.random.default_rng(2), cfg, 4, cfg.max_seq_len)
            _, loss = m(self.torch.from_numpy(ids[:, :-1]), targets=self.torch.from_numpy(ids[:, 1:]))
            loss.backward()
            for name, p in m.named_parameters():
                with self.subTest(param=name):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(self.torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.abs().max()), 0.0)

    def test_eval_is_deterministic_and_seeded(self):
        cfg = _tiny(dropout=0.1)
        a, b = self._model(cfg, 5), self._model(cfg, 5)
        idx = self._idx(cfg)
        with self.torch.no_grad():
            self.assertTrue(self.torch.equal(a(idx)[0], a(idx)[0]))
            self.assertTrue(self.torch.equal(a(idx)[0], b(idx)[0]))

    def test_micro_overfit_cpu(self):
        torch = self.torch
        cfg = _tiny(max_seq_len=32)
        torch.manual_seed(3407)
        m = _mod("gpt").CausalLM(cfg)
        m.train()
        ids = torch.from_numpy(_tokens(np.random.default_rng(3407), cfg, 1, 33))
        idx, tgt = ids[:, :-1], ids[:, 1:]
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
        start = time.monotonic()
        first = None
        for _ in range(300):
            _, loss = m(idx, targets=tgt)
            first = loss.item() if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            logits, final = m(idx, targets=tgt)
        self.assertLess(time.monotonic() - start, 120, "micro-overfit tem de caber em smoke de CPU")
        self.assertGreater(first, 3.0)
        self.assertLess(final.item(), 0.1)
        self.assertTrue(torch.equal(logits.argmax(-1), tgt))

    def test_greedy_generate_is_causal_continuation(self):
        cfg = _tiny()
        m = self._model(cfg)
        prompt = self._idx(cfg, B=1, T=4)
        with self.torch.no_grad():
            out = m.generate(prompt, max_new_tokens=5, temperature=0.0)
            self.assertEqual(tuple(out.shape), (1, 9))
            self.assertTrue(self.torch.equal(out[:, :4], prompt))
            for k in range(4, 9):
                self.assertEqual(int(m(out[:, :k])[0][0, -1].argmax()), int(out[0, k]))

    def test_bigram_baseline_sees_only_current_token(self):
        cfg = _tiny()
        self.torch.manual_seed(0)
        bg = _mod("bigram").BigramLM(cfg.vocab_size).double()
        idx = self._idx(cfg)
        with self.torch.no_grad():
            base, none = bg(idx)
            self.assertIsNone(none)
            self.assertEqual(tuple(base.shape), (2, cfg.max_seq_len, cfg.vocab_size))
            other = idx.clone()
            other[:, 3] = (other[:, 3] + 1) % cfg.vocab_size
            out = bg(other)[0]
            keep = [t for t in range(cfg.max_seq_len) if t != 3]
            self.assertTrue(self.torch.equal(out[:, keep], base[:, keep]))
            self.assertFalse(self.torch.equal(out[:, 3], base[:, 3]))
        ids = _tokens(np.random.default_rng(1), cfg, 2, cfg.max_seq_len)
        logits, loss = bg(self.torch.from_numpy(ids[:, :-1]), targets=self.torch.from_numpy(ids[:, 1:]))
        self.assertAlmostEqual(loss.item(), _oracle_next_token_loss(logits.detach().numpy(), ids[:, 1:]), places=8)


if __name__ == "__main__":
    unittest.main()
