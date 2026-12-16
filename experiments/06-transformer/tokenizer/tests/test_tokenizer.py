"""Testes do tokenizer BPE byte-level da trilha 06 (issue #17). CPU, sem rede."""

import hashlib
import json
import random
import sys
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
for p in (str(REPO), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tokenizer import bpe  # noqa: E402
from tokenizer import load_tokenizer, train_bpe  # noqa: E402

REPORT = EXP / "tokenizer" / "reports" / "06a_tokenizer_report.json"
ARTIFACT = EXP / "tokenizer" / "artifacts" / "bpe8k.json"

SAMPLES = [
    "",
    "a",
    "Dom Casmurro, CAPÍTULO PRIMEIRO — Do título.",
    "Ação, coração, pão; AÇÃO, CORAÇÃO, PÃO.",
    "Ação (NFD) e Ação (NFC)",
    "σ = F/A = 12,5 MPa; Ø25 ± 0,1 mm ≤ 3×10⁻⁶ /°C; 1 µm; R$ 1.234,56",
    '{"largura_mm": 600, "altura_mm": 450, "quantidade": 2}',
    "linha1\r\nlinha2\n\ttab  dois  espaços   \n\n",
    "emoji 🚀👍🏽 e CJK 漢字",
    "literal <eos> <pad> <bos> no texto",
    "x_max_mm = 3__4 ___ 12345678901234567890",
    "surrogate isolado: \ud800 fim",
]


class TokenizerContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()

    def test_contract_constants(self):
        t = self.tok
        self.assertEqual(t.vocab_size, 8192)
        self.assertEqual((t.pad_id, t.bos_id, t.eos_id), (0, 1, 2))
        self.assertEqual(bpe.FIRST_MERGE_ID, 259)

    def test_roundtrip_samples(self):
        for s in SAMPLES:
            with self.subTest(s=s):
                ids = self.tok.encode(s)
                self.assertEqual(self.tok.decode(ids), s)
                self.assertTrue(all(isinstance(i, int) and 3 <= i < self.tok.vocab_size for i in ids))
                self.assertLessEqual(len(ids), len(s.encode("utf-8", "surrogatepass")))

    def test_roundtrip_random_seeded(self):
        rng = random.Random(17)
        alphabet = "abcAÇÃõé ,.;:-—\n\t0123456789σΔ±≤×°µ²{}\"'_/\\🚀"
        for _ in range(300):
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s)
        for _ in range(100):
            s = "".join(chr(rng.randint(1, 0x2FFFF)) for _ in range(rng.randint(0, 20)))
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s)

    def test_specials_never_emitted_and_decode_to_empty(self):
        ids = self.tok.encode("<pad><bos><eos>")
        self.assertFalse({0, 1, 2} & set(ids))
        self.assertEqual(self.tok.decode([1, 0, 2]), "")
        self.assertEqual(self.tok.decode([1] + self.tok.encode("oi") + [2]), "oi")

    def test_decode_rejects_bad_ids(self):
        for bad in ([-1], [8192], [10 ** 9]):
            with self.assertRaises(ValueError):
                self.tok.decode(bad)
        with self.assertRaises(TypeError):
            self.tok.decode(["a"])
        with self.assertRaises(TypeError):
            self.tok.decode([True])

    def test_decode_invalid_utf8_does_not_raise(self):
        self.assertEqual(self.tok.decode([3 + 0xFF]), "�")

    def test_encode_rejects_non_str(self):
        with self.assertRaises(TypeError):
            self.tok.encode(b"bytes")

    def test_case_and_symbols_preserved_in_pieces(self):
        for word in ("Dom", "dom", "DOM"):
            ids = self.tok.encode(word)
            self.assertEqual(b"".join(self.tok.token_bytes(i) for i in ids).decode(), word)

    def test_digits_are_isolated(self):
        ids = self.tok.encode("2026")
        self.assertEqual([self.tok.token_bytes(i) for i in ids], [b"2", b"0", b"2", b"6"])

    def test_deterministic(self):
        s = SAMPLES[5] * 3
        self.assertEqual(self.tok.encode(s), load_tokenizer().encode(s))

    def test_pretokenize_covers_text(self):
        rng = random.Random(3)
        for _ in range(200):
            s = "".join(chr(rng.randint(0, 0x10FFFF)) for _ in range(rng.randint(0, 30)))
            self.assertEqual("".join(bpe.pretokenize(s)), s)


class ArtifactTest(unittest.TestCase):
    def test_report_matches_artifact_and_manifests(self):
        rep = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(rep["artifact_path"], "experiments/06-transformer/tokenizer/artifacts/bpe8k.json")
        self.assertEqual(rep["artifact_sha256"], hashlib.sha256(ARTIFACT.read_bytes()).hexdigest())
        self.assertEqual(rep["vocab_size"], 8192)
        ids = set()
        for entry in rep["trained_on"]:
            self.assertEqual((entry["split"], entry["role"]), ("train", "train"))
            ids.add(entry["dataset_id"])
        self.assertEqual(ids, {"ptbr-machado", "technical-synth-ptbr"})
        art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        for src in art["metadata"]["sources"].values():
            man = json.loads((REPO / src["manifest"]).read_text(encoding="utf-8"))
            train = [s for s in man["splits"] if s["name"] == "train"][0]
            self.assertEqual(train["role"], "train")
            self.assertEqual(src["train_split_sha256"], train["sha256"])
            self.assertEqual(src["manifest_sha256"], hashlib.sha256((REPO / src["manifest"]).read_bytes()).hexdigest())

    def test_artifact_validation(self):
        doc = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        for mutate in (
            lambda d: d.__setitem__("format", "x"),
            lambda d: d.__setitem__("pretokenizer", r"\S+"),
            lambda d: d.__setitem__("vocab_size", 8191),
            lambda d: d["merges"].append(list(d["merges"][0])),
            lambda d: d["merges"].append([0, 5]),
            lambda d: d["merges"].append([5, 10 ** 6]),
        ):
            bad = json.loads(json.dumps(doc))
            mutate(bad)
            with self.assertRaises(ValueError):
                bpe.ByteBPETokenizer.from_dict(bad)


class TrainingTest(unittest.TestCase):
    TEXTS = ["a casa amarela e a casa azul", "casas e casos", "σ = F/A; σ = 10 MPa"] * 5

    def test_train_is_deterministic_and_lossless(self):
        a = train_bpe(self.TEXTS, 300)
        b = train_bpe(list(reversed(self.TEXTS)), 300)
        self.assertEqual(a.merges, b.merges)
        self.assertLessEqual(a.vocab_size, 300)
        for t in self.TEXTS + ["texto novo nunca visto ✓"]:
            self.assertEqual(a.decode(a.encode(t)), t)
        self.assertLess(len(a.encode("a casa amarela")), len("a casa amarela".encode()))

    def test_train_tie_break_and_counts(self):
        tok = train_bpe(["abab", "abab"], 260, min_frequency=1)
        self.assertEqual(tok.merges[0], (3 + ord("a"), 3 + ord("b")))

    def test_tie_break_smallest_pair(self):
        # Todos os pares com contagem 1: vence o menor par (" ", "c") = (35, 102).
        self.assertEqual(train_bpe(["ab cd"], 260, min_frequency=1).merges, [(35, 102)])

    def test_from_dict_rejects_special_in_merge(self):
        doc = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        for bad_merge in ([1, 5], [5, 2], [0, 0]):
            bad = json.loads(json.dumps(doc))
            bad["merges"].append(bad_merge)
            bad["vocab_size"] += 1
            with self.assertRaisesRegex(ValueError, "token especial"):
                bpe.ByteBPETokenizer.from_dict(bad)

    def test_min_vocab(self):
        with self.assertRaises(ValueError):
            train_bpe(["x"], 100)

    def test_api_module_standalone(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("tokenizer_api_probe", EXP / "tokenizer" / "tokenizer_api.py")
        sys.path.insert(0, str(EXP / "tokenizer"))
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.path.remove(str(EXP / "tokenizer"))
        self.assertEqual(mod.load_tokenizer().vocab_size, 8192)


if __name__ == "__main__":
    unittest.main()
