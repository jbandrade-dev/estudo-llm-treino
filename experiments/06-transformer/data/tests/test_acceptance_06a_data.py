"""Testes de aceitação da issue #17 (06A), parte de dados: corpus PT-BR e corpus técnico.

Escritos por sessão independente do executor (contrato em
ACCEPTANCE_CONTRACT_06A.md). Usam só o contrato de dados D01 (harness.data)
e os manifestos nos caminhos combinados; nada do código do executor.

Rodar (raiz do repositório):
  python -m unittest discover -s experiments/06-transformer/data/tests -v
"""
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.data import access, audit, contract, hashing  # noqa: E402

DATA = ROOT / "experiments" / "06-transformer" / "data"
MANIFESTS = {"general": DATA / "general" / "manifest.json", "technical": DATA / "technical" / "manifest.json"}
EXPECTED_SPLITS = {"train": "train", "val": "validation", "test": "test"}
MAX_GIT_BYTES = {"general": 10_000_000, "technical": 2_000_000}


def _load(kind):
    doc, errors = contract.load_manifest(MANIFESTS[kind])
    if errors:
        raise AssertionError(errors)
    return doc


def _split_path(split):
    return ROOT / split["path"]


def _files_present(doc):
    return all(_split_path(s).is_file() for s in doc["splits"])


def _tracked(path):
    rel = path.relative_to(ROOT).as_posix()
    out = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True, text=True)
    return out.returncode == 0


def _field(row, dotted):
    for part in dotted.split("."):
        row = row[part]
    return row


_ROWS_CACHE = {}
_AUDIT_CACHE = {}


def _audit(kind):
    """Auditoria completa (hash, parse, vazamento, quase-duplicatas): uma vez por corpus."""
    if kind not in _AUDIT_CACHE:
        _AUDIT_CACHE[kind] = audit.audit(MANIFESTS[kind])
    return _AUDIT_CACHE[kind]


def _rows(kind, name, purpose):
    """Registros de um split, com a mesma guarda de finalidade do contrato D01.

    access.open_split refaz a auditoria inteira a cada chamada; aqui a guarda de papel é
    conferida pela própria regra do contrato, a auditoria roda uma vez por corpus e os bytes
    são conferidos contra o manifesto antes do parse estrito.
    """
    key = (kind, name, purpose)
    if key not in _ROWS_CACHE:
        doc = _load(kind)
        split = next(s for s in doc["splits"] if s["name"] == name)
        allowed = {"train": ("train",), "validate": ("validation",), "evaluate": ("validation", "test")}[purpose]
        assert split["role"] in allowed, (name, purpose)
        assert _audit(kind)["status"] == audit.STATUS_OK, _audit(kind)["errors"][:3]
        data = _split_path(split).read_bytes()
        assert hashlib.sha256(data).hexdigest() == split["sha256"] and len(data) == split["bytes"]
        records, problems = hashing.parse_jsonl(data)
        assert not problems, problems[:3]
        assert len(records) == split["records"]
        _ROWS_CACHE[key] = [obj for _, obj in records]
    return _ROWS_CACHE[key]


class ManifestContract(unittest.TestCase):
    def test_both_manifests_exist_and_validate(self):
        for kind, path in MANIFESTS.items():
            with self.subTest(corpus=kind):
                self.assertTrue(path.is_file(), f"falta {path.relative_to(ROOT)}")
                self.assertEqual(contract.validate_manifest(_load(kind)), [])

    def test_corpora_are_separate_datasets(self):
        g, t = _load("general"), _load("technical")
        self.assertNotEqual(g["dataset_id"], t["dataset_id"])
        paths_g = {s["path"] for s in g["splits"]}
        paths_t = {s["path"] for s in t["splits"]}
        self.assertFalse(paths_g & paths_t)
        self.assertFalse({s["sha256"] for s in g["splits"]} & {s["sha256"] for s in t["splits"]})
        for kind, doc in (("general", g), ("technical", t)):
            for s in doc["splits"]:
                self.assertTrue(s["path"].startswith(f"experiments/06-transformer/data/{kind}/"), s["path"])

    def test_splits_by_document_before_training(self):
        for kind in MANIFESTS:
            doc = _load(kind)
            with self.subTest(corpus=kind):
                self.assertEqual({s["name"]: s["role"] for s in doc["splits"]}, EXPECTED_SPLITS)
                self.assertEqual(doc["split_unit"], "group", "documento é a unidade de split")
                self.assertTrue(doc.get("group_key"))
                for s in doc["splits"]:
                    self.assertGreater(s["records"], 0, s["name"])
                    self.assertGreater(s["bytes"], 0, s["name"])
                by = {s["name"]: s for s in doc["splits"]}
                self.assertGreater(by["train"]["bytes"], by["val"]["bytes"])
                self.assertGreater(by["train"]["bytes"], by["test"]["bytes"])
                self.assertEqual(doc["serialization"]["line_ending"], "lf")
                self.assertIn("dedup", doc, "relatório de dedup é obrigatório")
                self.assertIn("excluded", doc, "contagem e motivos de exclusão são obrigatórios")

    def test_license_and_provenance(self):
        g, t = _load("general"), _load("technical")
        self.assertEqual(g["provenance"]["kind"], "external")
        self.assertEqual(g["license"]["status"], "verified")
        self.assertTrue(g["license"].get("spdx"))
        self.assertRegex(g["license"].get("terms_url", ""), r"^https://")
        self.assertRegex(g["provenance"]["origin"], r"https?://")
        self.assertEqual(t["provenance"]["kind"], "synthetic")
        self.assertEqual(t["license"]["status"], "not_applicable_synthetic")
        for doc in (g, t):
            self.assertIs(doc["authorization"]["training_on_holdout"], False)
            self.assertIs(doc["authorization"]["contains_personal_data"], False)

    def test_corpus_is_small(self):
        for kind in MANIFESTS:
            total = sum(s["bytes"] for s in _load(kind)["splits"])
            self.assertLessEqual(total, 50_000_000, f"{kind}: corpus massivo não é permitido")


class CommittedData(unittest.TestCase):
    def test_technical_corpus_is_in_git_and_audits_clean(self):
        doc = _load("technical")
        self.assertTrue(_files_present(doc), "o corpus técnico tem de estar no Git")
        total = 0
        for s in doc["splits"]:
            self.assertTrue(_tracked(_split_path(s)), s["path"])
            total += _split_path(s).stat().st_size
        self.assertLessEqual(total, MAX_GIT_BYTES["technical"])
        report = _audit("technical")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["status"], audit.STATUS_OK)

    def test_general_corpus_audits_clean_when_present(self):
        doc = _load("general")
        if not _files_present(doc):
            self.skipTest("corpus geral fora do Git: só o manifesto é verificado")
        total = sum(_split_path(s).stat().st_size for s in doc["splits"])
        self.assertLessEqual(total, MAX_GIT_BYTES["general"])
        report = _audit("general")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["status"], audit.STATUS_OK)

    def test_raw_bytes_match_manifest(self):
        for kind in MANIFESTS:
            doc = _load(kind)
            if not _files_present(doc):
                continue
            for s in doc["splits"]:
                data = _split_path(s).read_bytes()
                with self.subTest(corpus=kind, split=s["name"]):
                    self.assertEqual(hashlib.sha256(data).hexdigest(), s["sha256"])
                    self.assertEqual(len(data), s["bytes"])
                    self.assertNotIn(b"\r", data)
                    self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
                    self.assertTrue(data.endswith(b"\n"))

    def test_holdout_cannot_be_opened_for_training(self):
        for kind in MANIFESTS:
            if not _files_present(_load(kind)):
                continue
            with self.subTest(corpus=kind):
                with self.assertRaises(access.HoldoutAccessError):
                    access.open_split(MANIFESTS[kind], "test", purpose="train")
                with self.assertRaises(access.DataContractError):
                    access.open_split(MANIFESTS[kind], "val", purpose="train")
                with self.assertRaises(access.HoldoutAccessError):
                    access.open_split(MANIFESTS[kind], "test", purpose="validate")
                self.assertGreater(len(_rows(kind, "train", "train")), 0)

    def test_documents_do_not_cross_splits_and_text_is_deduplicated(self):
        for kind in MANIFESTS:
            doc = _load(kind)
            if not _files_present(doc):
                continue
            groups, texts = {}, {}
            for name, purpose in (("train", "train"), ("val", "validate"), ("test", "evaluate")):
                rows = _rows(kind, name, purpose)
                groups[name] = {str(_field(r, doc["group_key"])) for r in rows}
                texts[name] = [_field(r, doc["text_key"]) for r in rows]
            with self.subTest(corpus=kind):
                self.assertFalse(groups["train"] & groups["val"])
                self.assertFalse(groups["train"] & groups["test"])
                self.assertFalse(groups["val"] & groups["test"])
                self.assertGreaterEqual(len(groups["train"]), 2, "treino precisa de mais de um documento")
                flat = [t for name in texts for t in texts[name]]
                self.assertTrue(all(isinstance(t, str) and t.strip() for t in flat))
                self.assertEqual(len(flat), len(set(flat)), "duplicata exata de texto")

    def test_no_text_shared_between_corpora(self):
        seen = {}
        for kind in MANIFESTS:
            doc = _load(kind)
            if not _files_present(doc):
                self.skipTest("corpus geral fora do Git")
            seen[kind] = set()
            for name, purpose in (("train", "train"), ("val", "validate"), ("test", "evaluate")):
                seen[kind].update(_field(r, doc["text_key"]) for r in _rows(kind, name, purpose))
        self.assertFalse(seen["general"] & seen["technical"])

    def test_text_preserves_case_and_symbols(self):
        """Normalização documentada não pode achatar caixa, acentos nem símbolos técnicos."""
        doc = _load("technical")
        text = "\n".join(_field(r, doc["text_key"]) for r in _rows("technical", "train", "train"))
        self.assertTrue(any(c.isupper() for c in text) and any(c.islower() for c in text))
        self.assertTrue(any(c in text for c in "áéíóúâêôãõç"), "acentos PT-BR ausentes")
        self.assertRegex(text, r"\d")
        self.assertIn("mm", text)
        g = _load("general")
        if _files_present(g):
            gt = "\n".join(_field(r, g["text_key"]) for r in _rows("general", "train", "train"))
            self.assertTrue(any(c.isupper() for c in gt) and any(c in gt for c in "ãõçé"))

    def test_run_manifest_block_is_derivable(self):
        for kind in MANIFESTS:
            block = contract.to_run_manifest_dataset(MANIFESTS[kind])
            json.dumps(block)
            self.assertRegex(block["manifest_sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
