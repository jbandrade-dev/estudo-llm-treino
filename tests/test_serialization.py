"""#41: hash bruto versus equivalência após normalização de finais de linha."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from engmath.serialization import (
    describe_file, dumps_record, is_canonical, line_ending_profile, normalize_lf,
    sha256_lf_normalized, sha256_raw, write_jsonl, write_text_lf,
)

LF = b'{"a":1}\n{"b":"\xc3\xa7"}\n'
CASES = {
    "lf": LF,
    "crlf": b'{"a":1}\r\n{"b":"\xc3\xa7"}\r\n',
    "mixed": b'{"a":1}\r\n{"b":"\xc3\xa7"}\n',
    "no_final_newline": b'{"a":1}\n{"b":"\xc3\xa7"}',
    "crlf_no_final_newline": b'{"a":1}\r\n{"b":"\xc3\xa7"}',
    "cr_only": b'{"a":1}\r{"b":"\xc3\xa7"}\r',
}


class RawVersusNormalizedTests(unittest.TestCase):
    def test_raw_hashes_all_distinct(self):
        raws = {k: sha256_raw(v) for k, v in CASES.items()}
        self.assertEqual(len(set(raws.values())), len(CASES))
        self.assertEqual(raws["lf"], hashlib.sha256(LF).hexdigest())

    def test_normalized_hashes_all_equal_to_lf_raw(self):
        target = sha256_raw(LF)
        for k, v in CASES.items():
            self.assertEqual(normalize_lf(v), LF, k)
            self.assertEqual(sha256_lf_normalized(v), target, k)

    def test_profiles(self):
        exp = {
            "lf": ("lf", True), "crlf": ("crlf", True), "mixed": ("mixed", True),
            "no_final_newline": ("lf", False), "crlf_no_final_newline": ("crlf", False),
            "cr_only": ("cr", True),
        }
        for k, (style, final) in exp.items():
            p = line_ending_profile(CASES[k])
            self.assertEqual((p["style"], p["final_newline"]), exp[k], k)
        self.assertEqual(line_ending_profile(b"")["style"], "none")
        self.assertEqual(line_ending_profile(b"{}")["style"], "none")
        p = line_ending_profile(CASES["mixed"])
        self.assertEqual((p["lf"], p["crlf"], p["cr"]), (1, 1, 0))

    def test_only_lf_is_canonical(self):
        self.assertTrue(is_canonical(LF))
        self.assertTrue(is_canonical(b""))
        for k in CASES:
            if k != "lf":
                self.assertFalse(is_canonical(CASES[k]), k)
        self.assertFalse(is_canonical(b"\xef\xbb\xbf" + LF))  # BOM
        self.assertFalse(is_canonical(b'{"a":"\xff"}\n'))  # UTF-8 inválido

    def test_normalize_empty_and_idempotent(self):
        self.assertEqual(normalize_lf(b""), b"")
        for v in CASES.values():
            self.assertEqual(normalize_lf(normalize_lf(v)), normalize_lf(v))


class WriterTests(unittest.TestCase):
    def test_write_jsonl_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            n = write_jsonl(p, [{"a": 1}, {"b": "ç"}])
            self.assertEqual(n, 2)
            self.assertEqual(p.read_bytes(), LF)
            info = describe_file(p)
            self.assertTrue(info["canonical"])
            self.assertEqual(info["sha256"], info["sha256_lf_normalized"])
            self.assertEqual(info["bytes"], len(LF))

    def test_write_text_lf_keeps_newlines(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            write_text_lf(p, "{\n  \"a\": 1\n}")
            self.assertEqual(p.read_bytes(), b'{\n  "a": 1\n}')

    def test_dumps_record_escapes_newlines(self):
        line = dumps_record({"t": "a\nb\r\nc"})
        self.assertNotIn("\n", line)
        self.assertNotIn("\r", line)
        self.assertEqual(line, '{"t":"a\\nb\\r\\nc"}')

    def test_describe_crlf_file_flags_difference(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.jsonl"
            p.write_bytes(CASES["crlf"])
            info = describe_file(p)
            self.assertFalse(info["canonical"])
            self.assertNotEqual(info["sha256"], info["sha256_lf_normalized"])
            self.assertEqual(info["sha256_lf_normalized"], sha256_raw(LF))


if __name__ == "__main__":
    unittest.main()
