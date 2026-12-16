"""#41: hash bruto versus equivalência normalizada sobre bytes do gerador.

Usa harness.data.hashing (autoridade de hash do repo) sem alterá-lo.
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from engmath.generate import generate
from engmath.serialization import dumps_record, write_text_lf
from harness.data.hashing import lf_normalized_sha256, line_endings, parse_jsonl, sha256_bytes


def _val_bytes():
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            generate(Path(d), train_n=1, val_n=20, test_n=1, stress_n=1)
        return (Path(d) / "val.jsonl").read_bytes()


class RawVersusNormalizedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lf = _val_bytes()
        lines = lf.split(b"\n")[:-1]
        cls.cases = {
            "lf": lf,
            "crlf": lf.replace(b"\n", b"\r\n"),
            "mixed": b"\r\n".join(lines[:10]) + b"\r\n" + b"\n".join(lines[10:]) + b"\n",
            "no_final_newline": lf[:-1],
        }

    def test_generator_output_is_lf(self):
        le = line_endings(self.cases["lf"])
        self.assertEqual((le["kind"], le["lf"], le["crlf"], le["cr"], le["final_newline"], le["bom"]),
                         ("lf", 20, 0, 0, True, False))
        records, problems = parse_jsonl(self.cases["lf"])
        self.assertEqual((len(records), problems), (20, []))

    def test_profiles(self):
        exp = {"lf": ("lf", True), "crlf": ("crlf", True), "mixed": ("mixed", True), "no_final_newline": ("lf", False)}
        for k, v in exp.items():
            le = line_endings(self.cases[k])
            self.assertEqual((le["kind"], le["final_newline"]), v, k)

    def test_raw_hashes_all_distinct(self):
        raws = {sha256_bytes(v) for v in self.cases.values()}
        self.assertEqual(len(raws), len(self.cases))

    def test_normalized_equivalence_only_for_line_ending_translation(self):
        ref = sha256_bytes(self.cases["lf"])
        self.assertEqual(lf_normalized_sha256(self.cases["lf"]), ref)
        self.assertEqual(lf_normalized_sha256(self.cases["crlf"]), ref)
        self.assertEqual(lf_normalized_sha256(self.cases["mixed"]), ref)
        # Sem quebra final o conteúdo difere de fato: normalizar CRLF não iguala.
        self.assertNotEqual(lf_normalized_sha256(self.cases["no_final_newline"]), ref)
        # Normalizado nunca coincide com o bruto de um arquivo CRLF.
        self.assertNotEqual(lf_normalized_sha256(self.cases["crlf"]), sha256_bytes(self.cases["crlf"]))

    def test_all_variants_parse_to_same_records(self):
        ref = [r for _, r in parse_jsonl(self.cases["lf"])[0]]
        for k, v in self.cases.items():
            records, problems = parse_jsonl(v)
            self.assertEqual(problems, [], k)
            self.assertEqual([r for _, r in records], ref, k)


class WriterTests(unittest.TestCase):
    def test_write_text_lf_keeps_newlines(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            write_text_lf(p, "{\n  \"a\": \"ç\"\n}\n")
            self.assertEqual(p.read_bytes(), '{\n  "a": "ç"\n}\n'.encode("utf-8"))

    def test_dumps_record_escapes_newlines(self):
        line = dumps_record({"t": "a\nb\r\nc", "z": 1, "a": 2})
        self.assertNotIn("\n", line)
        self.assertNotIn("\r", line)
        self.assertEqual(line, '{"t":"a\\nb\\r\\nc","z":1,"a":2}')  # sem sort_keys


if __name__ == "__main__":
    unittest.main()
