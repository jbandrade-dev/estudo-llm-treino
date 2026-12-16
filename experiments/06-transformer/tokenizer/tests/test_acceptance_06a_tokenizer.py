"""Testes de aceitação da issue #17 (06A), parte do tokenizador.

Escritos por sessão independente do executor (contrato em
ACCEPTANCE_CONTRACT_06A.md). Caixa-preta sobre ``tokenizer_api.load_tokenizer``
e sobre o relatório versionado; a contagem de bytes/token é refeita aqui.

Rodar (raiz do repositório):
  python -m unittest discover -s experiments/06-transformer/tokenizer/tests -v
"""
import hashlib
import importlib
import json
import random
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TOK_DIR = ROOT / "experiments" / "06-transformer" / "tokenizer"
for p in (str(ROOT), str(TOK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness.data import contract, hashing  # noqa: E402

DATA = ROOT / "experiments" / "06-transformer" / "data"
MANIFESTS = {"general": DATA / "general" / "manifest.json", "technical": DATA / "technical" / "manifest.json"}
REPORT = TOK_DIR / "reports" / "06a_tokenizer_report.json"

SAMPLES = [
    "",
    " ",
    "a",
    "Preciso da lista de corte de um armário: largura externa 1200 mm; altura 2200 mm.",
    "AÇÃO ação Ação — Ç ç À à Õ õ Ü ü",
    "Ø 35 mm ± 0,5 mm; 2 × 600 ÷ 3 ≤ 400 ≥ 399; 18 µm; 45°; m² m³; ½ ¾",
    "R$ 1.234,56/m² (preço da chapa) + R$ 7/m de fita = ~R$ 150",
    '{"action":"calculate","tool":"cabinet_cutlist_v1","args":{"width_mm":1200,"assembly":"entre_laterais"}}',
    '{"action":"ask_clarification","missing_fields":["gap_mm"]}',
    "linha 1\nlinha 2\r\nlinha 3\rfim\n",
    "tab\taqui  dois espaços   três nbsp",
    "  começa e termina com espaço  ",
    "E*I*w'''' - q = 0; w(x)=q*x*(L^3-2*L*x^2+x^3)/(24*E*I)",
    "emoji 🙂 e CJK 木材 e grego αβγ e cirílico дерево",
    "<pad><bos><eos><unk><s></s>[PAD][BOS][EOS]<|endoftext|>",
    "\u0000\u0001 controle \u007f",
    unicodedata.normalize("NFC", "coração, pão, avó, pêssego"),
    unicodedata.normalize("NFD", "coração, pão, avó, pêssego"),
    "ＦＵＬＬ ｗｉｄｔｈ ﬁ ligature ² ³ ª º",
    "9" * 300,
    "ç" * 257,
]


def _tok():
    return importlib.import_module("tokenizer_api").load_tokenizer()


def _random_strings(n=300):
    rng = random.Random(1706)
    pool = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n\t.,;:!?-_/\\\"'{}[]()<>|"
            "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ²³µ°±×÷≤≥Ø€🙂木́ ")
    return ["".join(rng.choice(pool) for _ in range(rng.randint(0, 120))) for _ in range(n)]


class TokenizerInterface(unittest.TestCase):
    def test_attributes(self):
        tok = _tok()
        self.assertIsInstance(tok.vocab_size, int)
        self.assertTrue(300 <= tok.vocab_size <= 32768, tok.vocab_size)
        specials = [tok.pad_id, tok.bos_id, tok.eos_id]
        self.assertEqual(len(set(specials)), 3)
        self.assertTrue(all(isinstance(i, int) and 0 <= i < tok.vocab_size for i in specials))

    def test_lossless_roundtrip(self):
        tok = _tok()
        for s in SAMPLES + _random_strings():
            ids = tok.encode(s)
            with self.subTest(text=s[:40]):
                self.assertEqual(tok.decode(ids), s)

    def test_nfc_and_nfd_are_not_merged(self):
        tok = _tok()
        nfc, nfd = unicodedata.normalize("NFC", "ação"), unicodedata.normalize("NFD", "ação")
        self.assertNotEqual(nfc, nfd)
        self.assertNotEqual(tok.encode(nfc), tok.encode(nfd))
        self.assertNotEqual(tok.encode("MDF"), tok.encode("mdf"))

    def test_ids_are_valid_and_never_special(self):
        tok = _tok()
        specials = {tok.pad_id, tok.bos_id, tok.eos_id}
        for s in SAMPLES + _random_strings(100):
            ids = tok.encode(s)
            self.assertIsInstance(ids, list)
            self.assertTrue(all(type(i) is int and 0 <= i < tok.vocab_size for i in ids), s[:40])
            self.assertFalse(specials & set(ids), f"texto comum gerou id especial: {s[:40]!r}")
        self.assertEqual(tok.encode(""), [])

    def test_never_expands_beyond_utf8_bytes(self):
        tok = _tok()
        for s in SAMPLES + _random_strings(100):
            self.assertLessEqual(len(tok.encode(s)), len(s.encode("utf-8")), s[:40])

    def test_deterministic_across_loads(self):
        a, b = _tok(), _tok()
        for s in SAMPLES:
            self.assertEqual(a.encode(s), a.encode(s))
            self.assertEqual(a.encode(s), b.encode(s))

    def test_merges_were_learned(self):
        tok = _tok()
        s = "Preciso da lista de corte de um armário com largura externa de 1200 mm e altura de 2200 mm. " * 4
        self.assertLess(len(tok.encode(s)), 0.6 * len(s.encode("utf-8")))

    def test_decode_rejects_out_of_range_ids(self):
        tok = _tok()
        for bad in ([tok.vocab_size], [-1], [10 ** 9]):
            with self.subTest(ids=bad), self.assertRaises(ValueError):
                tok.decode(bad)

    def test_concatenation_of_token_bytes(self):
        """Byte-level: decodificar pedaços e concatenar reconstrói o texto (sem estado oculto)."""
        tok = _tok()
        s = "Divisória de 18 mm — vão útil ≥ 220 mm."
        ids = tok.encode(s)
        self.assertEqual(tok.decode(ids), s)
        self.assertEqual(tok.decode(tok.encode(s[:10]) + tok.encode(s[10:])), s)


class TokenizerReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REPORT.is_file():
            raise AssertionError(f"falta {REPORT.relative_to(ROOT)}")
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))
        cls.manifests = {}
        for kind, path in MANIFESTS.items():
            doc, errors = contract.load_manifest(path)
            if errors:
                raise AssertionError(errors)
            cls.manifests[doc["dataset_id"]] = (path, doc)

    def test_artifact_is_pinned(self):
        r = self.report
        artifact = ROOT / r["artifact_path"]
        self.assertTrue(artifact.is_file())
        self.assertTrue(artifact.resolve().is_relative_to(TOK_DIR.resolve()))
        self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), r["artifact_sha256"])
        self.assertEqual(r["vocab_size"], _tok().vocab_size)

    def test_trained_only_on_train_splits(self):
        entries = self.report["trained_on"]
        self.assertTrue(entries)
        for e in entries:
            with self.subTest(entry=e):
                self.assertEqual(e["role"], "train")
                _, doc = self.manifests[e["dataset_id"]]
                split = next(s for s in doc["splits"] if s["name"] == e["split"])
                self.assertEqual(split["role"], "train")
                self.assertEqual(e["sha256"], split["sha256"])

    def test_bytes_per_token_is_reproducible(self):
        tok = _tok()
        checked = 0
        for dataset_id, (path, doc) in self.manifests.items():
            self.assertIn(dataset_id, self.report["metrics"])
            for split in doc["splits"]:
                reported = self.report["metrics"][dataset_id][split["name"]]
                self.assertGreater(reported["tokens"], 0)
                self.assertAlmostEqual(reported["bytes_per_token"], reported["bytes"] / reported["tokens"], places=9)
                if not (ROOT / split["path"]).is_file():
                    continue
                # A auditoria completa do corpus é da suíte de dados; aqui basta ler os bytes
                # exatos que o manifesto descreve (hash e tamanho) com parse estrito.
                data = (ROOT / split["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), split["sha256"])
                self.assertEqual(len(data), split["bytes"])
                records, problems = hashing.parse_jsonl(data)
                self.assertEqual(problems, [])
                rows = [obj for _, obj in records]
                n_bytes = n_tokens = 0
                for row in rows:
                    text = row
                    for part in doc["text_key"].split("."):
                        text = text[part]
                    n_bytes += len(text.encode("utf-8"))
                    n_tokens += len(tok.encode(text))
                with self.subTest(dataset=dataset_id, split=split["name"]):
                    self.assertEqual((reported["bytes"], reported["tokens"]), (n_bytes, n_tokens))
                    if split["role"] == "validation":
                        self.assertGreaterEqual(n_bytes / n_tokens, 1.5)
                checked += 1
        self.assertGreaterEqual(checked, 3, "ao menos o corpus técnico é recalculado no CI")


if __name__ == "__main__":
    unittest.main()
