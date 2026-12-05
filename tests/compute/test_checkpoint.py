"""Checkpoint (#8): componentes obrigatórios, hash, escrita atômica, imutabilidade e falha fechada."""

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.compute import checkpoint as ck  # noqa: E402
from harness.compute.synthetic import SyntheticTrainer  # noqa: E402


def state(step=3):
    t = SyntheticTrainer(seed=1)
    for _ in range(step):
        t.train_step()
    return t.state_dict()


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "ckpt"


class TestSaveLoad(Base):
    def test_roundtrip_exact_with_blobs(self):
        s = state()
        path, manifest = ck.save_checkpoint(self.root, s, blobs={"optimizer.pt": b"\x00\x01"})
        self.assertEqual(path.name, "step-000000003")
        loaded, blobs, m2 = ck.load_checkpoint(path)
        self.assertEqual(loaded, s)
        self.assertEqual(blobs, {"optimizer.pt": b"\x00\x01"})
        self.assertEqual(manifest, m2)
        self.assertEqual(manifest["state_sha256"], ck.state_digest(s))

    def test_float_bits_preserved(self):
        s = state()
        s["model"]["w"] = 0.1 + 0.2
        s["model"]["b"] = 5e-324
        path, _ = ck.save_checkpoint(self.root, s)
        self.assertEqual(ck.load_checkpoint(path)[0]["model"], {"w": 0.1 + 0.2, "b": 5e-324})

    def test_python_rng_roundtrip_continues_sequence(self):
        r = random.Random(42)
        r.random()
        saved = ck.capture_python_rng(r)
        expected = [r.random() for _ in range(3)]
        r2 = random.Random(0)
        ck.restore_python_rng(r2, json.loads(json.dumps(saved)))
        self.assertEqual([r2.random() for _ in range(3)], expected)
        with self.assertRaises(ck.CheckpointError):
            ck.restore_python_rng(r2, {"kind": "numpy"})

    def test_each_required_component_mandatory(self):
        for key in ck.REQUIRED_KEYS:
            s = state()
            del s[key]
            with self.subTest(key=key):
                with self.assertRaises(ck.CheckpointError) as cm:
                    ck.save_checkpoint(self.root, s)
                self.assertEqual(cm.exception.code, "E_CKPT_MISSING_KEY")
        s = state()
        s["optimizer"] = None
        with self.assertRaises(ck.CheckpointError):
            ck.save_checkpoint(self.root, s)

    def test_non_finite_or_non_json_refused(self):
        for bad in (float("nan"), float("inf"), object()):
            s = state()
            s["model"]["w"] = bad
            with self.subTest(bad=bad):
                with self.assertRaises(ck.CheckpointError) as cm:
                    ck.save_checkpoint(self.root, s)
                self.assertEqual(cm.exception.code, "E_CKPT_STATE")

    def test_invalid_step_and_blob_names(self):
        for step in (-1, True, 1.0, 10 ** 9):
            s = state()
            s["step"] = step
            with self.subTest(step=step):
                with self.assertRaises(ck.CheckpointError):
                    ck.save_checkpoint(self.root, s)
        for name in ("../x", "state.json", "MANIFEST.json", "A", ""):
            with self.subTest(name=name):
                with self.assertRaises(ck.CheckpointError):
                    ck.save_checkpoint(self.root, state(), blobs={name: b""})
        with self.assertRaises(ck.CheckpointError):
            ck.save_checkpoint(self.root, state(), blobs={"x.bin": "texto"})

    def test_immutable_step(self):
        ck.save_checkpoint(self.root, state())
        with self.assertRaises(ck.CheckpointError) as cm:
            ck.save_checkpoint(self.root, state())
        self.assertEqual(cm.exception.code, "E_CKPT_EXISTS")


class TestIntegrity(Base):
    def test_flipped_byte_detected(self):
        path, _ = ck.save_checkpoint(self.root, state())
        f = path / "state.json"
        data = bytearray(f.read_bytes())
        data[10] ^= 1
        f.write_bytes(bytes(data))
        with self.assertRaises(ck.CheckpointError) as cm:
            ck.load_checkpoint(path)
        self.assertEqual(cm.exception.code, "E_CKPT_CORRUPT")

    def test_valid_json_same_size_tamper_caught_only_by_hash(self):
        """R3: adulteração que mantém JSON válido e o mesmo tamanho; só o sha256 pode pegar."""
        s = state()
        s["model"]["w"] = 0.25
        path, _ = ck.save_checkpoint(self.root, s)
        f = path / "state.json"
        raw = f.read_bytes()
        tampered = raw.replace(b'"w":0.25', b'"w":0.75')
        self.assertNotEqual(raw, tampered)
        self.assertEqual(len(raw), len(tampered))
        json.loads(tampered)  # continua JSON válido
        f.write_bytes(tampered)
        with self.assertRaises(ck.CheckpointError) as cm:
            ck.load_checkpoint(path)
        self.assertEqual(cm.exception.code, "E_CKPT_CORRUPT")
        self.assertIn("hash", str(cm.exception))

    def test_extra_or_missing_file_detected(self):
        path, _ = ck.save_checkpoint(self.root, state(), blobs={"a.bin": b"1"})
        (path / "intruso.bin").write_bytes(b"x")
        with self.assertRaises(ck.CheckpointError):
            ck.load_checkpoint(path)
        (path / "intruso.bin").unlink()
        (path / "a.bin").unlink()
        with self.assertRaises(ck.CheckpointError):
            ck.load_checkpoint(path)

    def test_renamed_directory_detected(self):
        path, _ = ck.save_checkpoint(self.root, state(3))
        moved = path.with_name("step-000000004")
        path.rename(moved)
        with self.assertRaises(ck.CheckpointError):
            ck.load_checkpoint(moved)

    def test_unknown_format_refused(self):
        path, _ = ck.save_checkpoint(self.root, state())
        m = json.loads((path / "MANIFEST.json").read_text())
        m["format"] = "engmath-checkpoint/9"
        (path / "MANIFEST.json").write_text(json.dumps(m))
        with self.assertRaises(ck.CheckpointError) as cm:
            ck.load_checkpoint(path)
        self.assertEqual(cm.exception.code, "E_CKPT_FORMAT")

    def test_corrupt_latest_fails_closed_no_silent_fallback(self):
        ck.save_checkpoint(self.root, state(2))
        p3, _ = ck.save_checkpoint(self.root, state(3))
        (p3 / "state.json").write_bytes(b"{}")
        with self.assertRaises(ck.CheckpointError):
            ck.load_latest(self.root)

    def test_crash_during_write_leaves_no_checkpoint(self):
        ck.save_checkpoint(self.root, state(2))
        with mock.patch.object(ck.os, "replace", side_effect=OSError("disco cheio")):
            with self.assertRaises(OSError):
                ck.save_checkpoint(self.root, state(3))
        self.assertEqual([p.name for p in self.root.iterdir()], ["step-000000002"])
        self.assertEqual(ck.load_latest(self.root)[0]["step"], 2)

    def test_leftover_tmp_dir_ignored(self):
        ck.save_checkpoint(self.root, state(2))
        (self.root / ".tmp-abc").mkdir()
        (self.root / ".tmp-abc" / "state.json").write_text("lixo")
        (self.root / "step-000000009").mkdir()  # sem MANIFEST: incompleto
        self.assertEqual(ck.load_latest(self.root)[0]["step"], 2)

    def test_prune_keeps_last_n(self):
        for step in (1, 2, 3, 4):
            ck.save_checkpoint(self.root, state(step), keep_last=2)
        self.assertEqual([p.name for p in ck.list_checkpoints(self.root)], ["step-000000003", "step-000000004"])
        self.assertIsNone(ck.load_latest(self.root / "vazio"))
        self.assertGreater(ck.checkpoint_bytes(ck.list_checkpoints(self.root)[-1]), 0)


class TestHFBridge(Base):
    def make(self, name="checkpoint-20", files=("optimizer.pt", "scheduler.pt", "rng_state.pth",
                                                "adapter_model.safetensors"), step=20):
        d = self.root / name
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_bytes(f.encode())
        (d / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        return d

    def test_complete_hf_checkpoint_passes_with_hashes(self):
        rep = ck.verify_hf_checkpoint(self.make())
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertEqual(rep["step"], 20)
        self.assertEqual(len(rep["files"]["optimizer.pt"]["sha256"]), 64)

    def test_each_missing_component_fails(self):
        full = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
        expected = {"optimizer.pt": "optimizer", "scheduler.pt": "scheduler", "rng_state.pth": "rng",
                    "adapter_model.safetensors": "model"}
        for i, f in enumerate(full):
            files = tuple(x for x in full if x != f)
            with self.subTest(missing=f):
                rep = ck.verify_hf_checkpoint(self.make(name="checkpoint-%d" % i, files=files, step=i))
                self.assertEqual(rep["status"], "FAIL")
                self.assertIn(expected[f], rep["missing"])

    def test_step_mismatch_and_multi_gpu_rng(self):
        rep = ck.verify_hf_checkpoint(self.make(step=19))
        self.assertEqual(rep["status"], "FAIL")
        d = self.make(name="checkpoint-30", files=("optimizer.pt", "scheduler.pt", "rng_state_0.pth",
                                                   "rng_state_1.pth", "adapter_model.bin"), step=30)
        self.assertEqual(ck.verify_hf_checkpoint(d)["status"], "PASS")
        self.assertEqual(ck.verify_hf_checkpoint(self.root / "nada")["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
