"""Testes dos corpora da trilha 06 (issue #17): contrato dataset_manifest/1 da #5,
holdout protegido, reprodutibilidade e funções do construtor. CPU, sem rede."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]
REPO = DATA.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.data import access, audit, build, contract  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location("_06a_" + name, DATA / ("%s.py" % name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORPORA = {"general": "ptbr-machado", "technical": "technical-synth-ptbr"}


class ManifestTest(unittest.TestCase):
    def test_manifests_valid_and_reproducible_from_template(self):
        for corpus, dataset_id in CORPORA.items():
            with self.subTest(corpus=corpus):
                path = DATA / corpus / "manifest.json"
                doc, errors = contract.load_manifest(path)
                self.assertEqual(errors or contract.validate_manifest(doc), [])
                self.assertEqual(doc["dataset_id"], dataset_id)
                self.assertEqual(doc["split_unit"], "group")
                self.assertFalse(doc["authorization"]["training_on_holdout"])
                self.assertEqual({s["name"]: s["role"] for s in doc["splits"]},
                                 {"train": "train", "val": "validation", "test": "test"})
                template = json.loads((DATA / corpus / "manifest.template.json").read_text(encoding="utf-8"))
                filled = build.dumps_manifest(build.fill_manifest(template, REPO))
                self.assertEqual(filled.encode("utf-8") if isinstance(filled, str) else filled, path.read_bytes())

    def test_licenses(self):
        gen = json.loads((DATA / "general" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(gen["provenance"]["kind"], "external")
        self.assertEqual(gen["license"]["status"], "verified")
        self.assertTrue(gen["license"]["spdx"] and gen["license"]["terms_url"].startswith("https://"))
        tech = json.loads((DATA / "technical" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(tech["provenance"]["kind"], "synthetic")
        self.assertEqual(tech["license"]["status"], "not_applicable_synthetic")

    def test_full_audit_ok(self):
        for corpus in CORPORA:
            with self.subTest(corpus=corpus):
                rep = audit.audit(DATA / corpus / "manifest.json", REPO)
                self.assertEqual(rep["errors"], [])
                self.assertEqual(rep["status"], audit.STATUS_OK)
                self.assertTrue(rep["near_duplicate_search"]["complete"])
                self.assertEqual(sum(rep["leakage"].values()), 0)

    def test_holdout_guard(self):
        with self.assertRaises(access.HoldoutAccessError):
            access.open_split(DATA / "technical" / "manifest.json", "test", purpose="train")
        rows = access.open_split(DATA / "technical" / "manifest.json", "train", purpose="train")
        self.assertTrue(rows and all(set(r) == {"id", "family", "text"} for r in rows))

    def test_no_text_shared_between_corpora(self):
        def texts(corpus):
            out = set()
            for s in ("train", "val", "test"):
                for line in (DATA / corpus / ("%s.jsonl" % s)).read_text(encoding="utf-8").splitlines():
                    out.add(json.loads(line)["text"])
            return out
        self.assertEqual(texts("general") & texts("technical"), set())

    def test_sizes_are_small(self):
        for corpus, limit in (("general", 10_000_000), ("technical", 2_000_000)):
            total = sum((DATA / corpus / ("%s.jsonl" % s)).stat().st_size for s in ("train", "val", "test"))
            self.assertLessEqual(total, limit)


class TechnicalBuilderTest(unittest.TestCase):
    def test_rebuild_is_byte_identical(self):
        mod = _load("build_technical")
        with tempfile.TemporaryDirectory() as tmp:
            mod.build(Path(tmp))
            for s in ("train", "val", "test"):
                self.assertEqual(hashlib.sha256((Path(tmp) / ("%s.jsonl" % s)).read_bytes()).hexdigest(),
                                 hashlib.sha256((DATA / "technical" / ("%s.jsonl" % s)).read_bytes()).hexdigest())

    def test_families_disjoint_and_each_split_nonempty(self):
        mod = _load("build_technical")
        a = mod.split_of(list(mod.FAMILIES))
        self.assertEqual(set(a.values()), {"train", "val", "test"})
        self.assertGreaterEqual(len(mod.FAMILIES), 20)

    def test_numbers_are_computed(self):
        import random
        mod = _load("build_technical")
        text = mod.f_conversao(random.Random(0))
        self.assertIn("mm", text)
        self.assertEqual(mod.br(1234.5, 1), "1234,5")


class GeneralBuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load("build_corpus")

    def test_clean_text(self):
        raw = "Ação\xa0x\r\nlinha".encode("cp1252")
        self.assertEqual(self.mod.clean_text(raw), "Ação x\nlinha")

    def test_paragraphs_unwrap_and_header(self):
        text = "Conto, X, 1870\n\nX\n\nTexto-fonte:\n\nObra Completa\n\nPublicado originalmente\nem 1870.\n\nEra uma\nvez  um   conto.\n\nFim."
        paras = self.mod.paragraphs(text)
        body, ok = self.mod.strip_header(paras)
        self.assertTrue(ok)
        self.assertEqual(body, ["Era uma vez um conto.", "Fim."])

    def test_chunk_limit(self):
        paras = ["x" * 900, "y" * 900, "z" * 900]
        chunks = self.mod.chunk(paras, 2000)
        self.assertEqual(chunks, ["x" * 900 + "\n" + "y" * 900, "z" * 900])

    def test_split_deterministic_by_document(self):
        docs = ["contos/macn%03d" % i for i in range(1, 50)]
        a = self.mod.split_of(docs)
        self.assertEqual(a, self.mod.split_of(list(reversed(docs))))
        self.assertEqual(set(a.values()), {"train", "val", "test"})

    def test_records_grouped_by_document(self):
        build_report = json.loads((DATA / "general" / "build_report.json").read_text(encoding="utf-8"))
        self.assertEqual(build_report["source"]["sha256"], self.mod.ZIP_SHA256)
        self.assertEqual(build_report["header_end_not_found"], [])
        by_doc = {d["doc"]: d["split"] for d in build_report["doc_table"]}
        for s in ("train", "val", "test"):
            for line in (DATA / "general" / ("%s.jsonl" % s)).read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.assertEqual(by_doc[rec["doc"]], s)
                self.assertTrue(rec["id"].startswith(rec["doc"] + "#"))


if __name__ == "__main__":
    unittest.main()
