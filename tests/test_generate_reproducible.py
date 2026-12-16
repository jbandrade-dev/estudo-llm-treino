"""#41: o gerador JSONL produz os mesmos bytes em qualquer SO.

Os hashes fixados em reports/01A/expected_splits.json são dos bytes LF gerados
em Linux. O teste de emulação força a tradução de ``\\n`` que o Windows aplica
quando ``open("w")`` não recebe ``newline`` e exige que os bytes não mudem.
"""
import builtins
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engmath.generate import generate
from engmath.serialization import is_canonical, line_ending_profile

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "reports" / "01A" / "expected_splits.json").read_text(encoding="utf-8"))
# Manifesto histórico versionado em data/ (gerado em Linux, sem LF final).
MANIFEST_SHA256 = "bc150081e4f6637a2c6679b1cef3c28d64d1523d05352f0096a01954b2d14cd4"


@contextlib.contextmanager
def windows_text_mode():
    """Emula o modo texto do Windows: newline=None em escrita vira CRLF."""
    real_open = io.open

    def fake_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
        if "b" not in mode and any(c in mode for c in "wax+") and newline is None:
            newline = "\r\n"
        return real_open(file, mode, buffering, encoding, errors, newline, closefd, opener)

    with mock.patch.object(builtins, "open", fake_open), mock.patch.object(io, "open", fake_open):
        yield


def _generate(out: Path):
    with contextlib.redirect_stdout(io.StringIO()):
        generate(out)


class GeneratorBytesTests(unittest.TestCase):
    def _assert_pinned(self, out: Path):
        for split, pin in PINS["splits"].items():
            data = (out / f"{split}.jsonl").read_bytes()
            self.assertEqual(len(data), pin["bytes"], split)
            self.assertEqual(hashlib.sha256(data).hexdigest(), pin["sha256"], split)
            self.assertEqual(data.count(b"\n"), pin["records"], split)
            self.assertTrue(is_canonical(data), split)
        manifest = (out / "manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), MANIFEST_SHA256)
        self.assertEqual(line_ending_profile(manifest)["crlf"], 0)

    def test_native_matches_pinned_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            _generate(Path(d))
            self._assert_pinned(Path(d))

    def test_windows_text_mode_emulation_matches_pinned_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            with windows_text_mode():
                _generate(Path(d))
            self._assert_pinned(Path(d))

    def test_emulation_really_translates(self):
        # Controle: sem newline explícito a emulação produz CRLF; se isto falhar,
        # o teste acima deixaria de provar algo.
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.txt"
            with windows_text_mode():
                with p.open("w", encoding="utf-8") as f:
                    f.write("a\nb\n")
                with open(Path(d) / "y.txt", "w", encoding="utf-8") as f:
                    f.write("a\n")
            self.assertEqual(p.read_bytes(), b"a\r\nb\r\n")
            self.assertEqual((Path(d) / "y.txt").read_bytes(), b"a\r\n")

    def test_two_runs_identical(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _generate(Path(a))
            _generate(Path(b))
            for name in sorted(p.name for p in Path(a).iterdir()):
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes(), name)

    def test_historical_pins_untouched(self):
        self.assertEqual(PINS["splits"]["train"]["sha256"],
                         "920a8e36e7829c51cc0ad4eda88f5dc039485d4506932643cc3c1a1fcf45c23a")
        self.assertEqual(PINS["splits"]["test"]["sha256"],
                         "e66c8889d9244ebed8c4b6c5535262e5aa559d306ef649690bb145b9f40accf2")


if __name__ == "__main__":
    unittest.main()
