"""Testes de aceitação da issue #41: reprodutibilidade binária do gerador JSONL.

Escritos antes da implementação, por sessão independente do executor
(contrato em ACCEPTANCE_CONTRACT_41.md). Caixa-preta sobre
``engmath.generate.generate`` e sobre os arquivos de evidência.

Rodar (raiz do repositório):
  python -m unittest discover -s tests/generator -v
"""
import builtins
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engmath import generate as gen  # noqa: E402
from harness.data import hashing  # noqa: E402

SPLITS = ("train", "val", "test", "stress")
COUNTS = {"train": 4500, "val": 500, "test": 1200, "stress": 300}

# SHA-256 dos bytes brutos LF com seed 3407 (iguais a reports/01A/expected_splits.json
# na base 798924f). Fixados aqui para que a evidência histórica não possa ser
# reescrita junto com o gerador.
GOLDEN = {
    "train": ("920a8e36e7829c51cc0ad4eda88f5dc039485d4506932643cc3c1a1fcf45c23a", 3462702),
    "val": ("f8f38c614559330246173f372d42986bb0bb15ad77fdd6fafc6f9aa1c8ea0009", 387954),
    "test": ("e66c8889d9244ebed8c4b6c5535262e5aa559d306ef649690bb145b9f40accf2", 970177),
    "stress": ("8c56f39862985ac9681c5ee1ab25c1ad42538c6d527758aea48b8a04f346630a", 249049),
}

# Arquivos históricos que a #41 não pode alterar (hash do conteúdo com CRLF de
# checkout normalizado para LF).
HISTORICAL = {
    "reports/01A/expected_splits.json": "51d493dac1e2910e52f0e0ea11a6e58192d4c2ba3140ea3e71b02624be248563",
    "reports/01A/harness_data_audit.json": "114ee069b22e1bbd4f33f1dbbe7e9397802cdafe5e4fb98ed9a13c0704ccf34e",
    "docs/data_audit_local.json": "04c0f1b429ada7b19c4a7202e266e8bfc14fa5f861190dc5d33dfe62e373a18f",
    "data/manifest.json": "bc150081e4f6637a2c6679b1cef3c28d64d1523d05352f0096a01954b2d14cd4",
}

SERIALIZATION = {"format": "jsonl", "encoding": "utf-8", "line_ending": "lf", "bom": False}
LEGACY_MANIFEST = {"generator_seed": 3407, "counts": COUNTS, "policy": "PANEL_MDF_V1",
                   "template_split": "train!=test/stress"}

_REAL_OPEN = io.open


def _windows_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
    """Emula o modo texto do Windows: newline=None grava CRLF; encoding=None é cp1252."""
    if "b" not in mode:
        if encoding is None:
            encoding = "cp1252"
        if newline is None and any(c in mode for c in "wax+"):
            newline = "\r\n"
    return _REAL_OPEN(file, mode, buffering, encoding, errors, newline, closefd, opener)


def _run(out, simulated_windows=False, **kw):
    with mock.patch("builtins.print"):
        if simulated_windows:
            with mock.patch.object(builtins, "open", _windows_open), mock.patch.object(io, "open", _windows_open):
                gen.generate(Path(out), **kw)
        else:
            gen.generate(Path(out), **kw)
    return {p.name: p.read_bytes() for p in sorted(Path(out).iterdir()) if p.is_file()}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


class WindowsSimulatorSelfCheck(unittest.TestCase):
    """O instrumento tem de detectar o defeito que a issue descreve."""

    def test_simulator_reproduces_crlf_translation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.jsonl"
            with mock.patch.object(builtins, "open", _windows_open), mock.patch.object(io, "open", _windows_open):
                with p.open("w", encoding="utf-8") as f:
                    f.write('{"a":1}\n')
                (Path(tmp) / "b.json").write_text("x\ny", encoding="utf-8")
                with open(Path(tmp) / "c.jsonl", "w", encoding="utf-8", newline="\n") as f:
                    f.write('{"a":1}\n')
            self.assertEqual(p.read_bytes(), b'{"a":1}\r\n')
            self.assertEqual((Path(tmp) / "b.json").read_bytes(), b"x\r\ny")
            self.assertEqual((Path(tmp) / "c.jsonl").read_bytes(), b'{"a":1}\n')


class FullSeed3407(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.linux = _run(Path(cls._tmp.name) / "linux", seed=3407)
        cls.win = _run(Path(cls._tmp.name) / "win", simulated_windows=True, seed=3407)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_only_expected_files_are_written(self):
        expected = {f"{s}.jsonl" for s in SPLITS} | {"manifest.json"}
        self.assertEqual(set(self.linux), expected)
        self.assertEqual(set(self.win), expected)

    def test_raw_hashes_match_historical_lf_evidence(self):
        for s in SPLITS:
            with self.subTest(split=s):
                data = self.linux[f"{s}.jsonl"]
                self.assertEqual((_sha(data), len(data)), GOLDEN[s])

    def test_simulated_windows_is_byte_identical(self):
        for name in sorted(self.linux):
            with self.subTest(file=name):
                self.assertEqual(_sha(self.win[name]), _sha(self.linux[name]))
                self.assertNotIn(b"\r", self.win[name])

    def test_declared_format_is_the_effective_format(self):
        for out in (self.linux, self.win):
            for s in SPLITS:
                data = out[f"{s}.jsonl"]
                le = hashing.line_endings(data)
                self.assertEqual((le["kind"], le["crlf"], le["cr"], le["bom"], le["final_newline"]),
                                 ("lf", 0, 0, False, True), s)
                self.assertEqual(le["lf"], COUNTS[s])
                text = data.decode("utf-8")  # UTF-8 estrito
                self.assertIn("²", gen.SYSTEM + text)
                rows, errors = _parse(data)
                self.assertEqual(errors, [])
                self.assertEqual(len(rows), COUNTS[s])

    def test_manifest_keeps_legacy_fields_and_declares_serialization(self):
        for out in (self.linux, self.win):
            raw = out["manifest.json"]
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r", raw)
            doc = json.loads(raw.decode("utf-8"))
            for k, v in LEGACY_MANIFEST.items():
                self.assertEqual(doc[k], v, k)
            self.assertEqual(doc["serialization"], SERIALIZATION)

    def test_record_content_and_key_order_unchanged(self):
        first = json.loads(self.linux["train.jsonl"].split(b"\n", 1)[0].decode("utf-8"))
        self.assertEqual(list(first), ["id", "case", "prompt", "label", "policy_version"])
        self.assertEqual(first["id"], "ex_000000")
        self.assertEqual(first["policy_version"], "PANEL_MDF_V1")


def _parse(data):
    out = hashing.parse_jsonl(data)
    if isinstance(out, tuple):
        return out[0], list(out[1])
    return list(out), []


class SmallRuns(unittest.TestCase):
    KW = dict(train_n=40, val_n=10, test_n=10, stress_n=10)

    def test_same_seed_same_bytes_other_seed_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = _run(Path(tmp) / "a", seed=11, **self.KW)
            b = _run(Path(tmp) / "b", seed=11, **self.KW)
            c = _run(Path(tmp) / "c", seed=12, **self.KW)
            w = _run(Path(tmp) / "w", simulated_windows=True, seed=11, **self.KW)
        self.assertEqual(a, b)
        self.assertEqual(a, w)
        self.assertNotEqual(a["train.jsonl"], c["train.jsonl"])
        self.assertEqual(json.loads(a["manifest.json"])["generator_seed"], 11)
        self.assertEqual(json.loads(a["manifest.json"])["counts"],
                         {"train": 40, "val": 10, "test": 10, "stress": 10})

    def test_overwrite_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = _run(Path(tmp) / "a", seed=11, **self.KW)
            again = _run(Path(tmp) / "a", seed=11, **self.KW)
        self.assertEqual(a, again)

    def test_raw_hash_versus_normalized_equivalence(self):
        """LF, CRLF, misto e sem quebra final: hash bruto distingue, normalizado só iguala CRLF puro."""
        with tempfile.TemporaryDirectory() as tmp:
            lf = _run(Path(tmp) / "a", seed=11, **self.KW)["train.jsonl"]
        crlf = lf.replace(b"\n", b"\r\n")
        head, tail = lf.split(b"\n", 1)
        mixed = head + b"\r\n" + tail
        no_final = lf[:-1]
        kinds = {name: hashing.line_endings(b)["kind"] for name, b in
                 (("lf", lf), ("crlf", crlf), ("mixed", mixed), ("no_final", no_final))}
        self.assertEqual(kinds, {"lf": "lf", "crlf": "crlf", "mixed": "mixed", "no_final": "lf"})
        self.assertFalse(hashing.line_endings(no_final)["final_newline"])
        self.assertEqual(len({_sha(lf), _sha(crlf), _sha(mixed), _sha(no_final)}), 4)
        norm = hashing.lf_normalized_sha256
        self.assertEqual(norm(crlf), _sha(lf))
        self.assertEqual(norm(mixed), _sha(lf))
        self.assertNotEqual(norm(no_final), _sha(lf))
        self.assertEqual(norm(lf), _sha(lf))


class HistoricalEvidencePreserved(unittest.TestCase):
    def test_historical_files_untouched(self):
        for rel, digest in HISTORICAL.items():
            with self.subTest(file=rel):
                data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(_sha(data), digest)

    def test_expected_splits_agree_with_golden(self):
        doc = json.loads((ROOT / "reports/01A/expected_splits.json").read_text(encoding="utf-8"))
        for s in SPLITS:
            self.assertEqual((doc["splits"][s]["sha256"], doc["splits"][s]["bytes"]), GOLDEN[s])
            self.assertEqual(doc["splits"][s]["records"], COUNTS[s])


class ReproducibilityEvidence(unittest.TestCase):
    PATH = ROOT / "reports" / "41" / "reproducibility.json"

    def test_report_records_real_linux_and_windows_runs(self):
        self.assertTrue(self.PATH.is_file(), "falta reports/41/reproducibility.json")
        raw = self.PATH.read_bytes()
        self.assertNotIn(b"\r", raw)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["schema_version"], "engmath_41_reproducibility/1")
        self.assertEqual(doc["seed"], 3407)
        self.assertIsInstance(doc["command"], str)
        envs = doc["environments"]
        platforms = {e["platform"] for e in envs}
        self.assertIn("linux", platforms)
        self.assertIn("win32", platforms, "exige rodada real em Windows, não só a simulação")
        manifests = set()
        for e in envs:
            with self.subTest(platform=e["platform"]):
                self.assertRegex(e["python"], r"^3\.\d+\.\d+")
                for s in SPLITS:
                    got = e["splits"][s]
                    self.assertEqual((got["sha256"], got["bytes"]), GOLDEN[s], s)
                    self.assertEqual(got["records"], COUNTS[s])
                self.assertRegex(e["manifest_sha256"], r"^[0-9a-f]{64}$")
                manifests.add(e["manifest_sha256"])
        self.assertEqual(len(manifests), 1, "manifest.json tem de ser idêntico entre plataformas")
        with tempfile.TemporaryDirectory() as tmp:
            here = _run(Path(tmp) / "x", seed=3407)
        self.assertEqual(manifests, {_sha(here["manifest.json"])})


if __name__ == "__main__":
    unittest.main()
