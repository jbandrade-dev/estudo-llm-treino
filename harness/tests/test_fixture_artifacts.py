import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "harness/tests/fixtures"
ARTIFACTS = FIXTURES / "artifacts"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SyntheticArtifactTests(unittest.TestCase):
    def test_fixture_references_match_real_synthetic_bytes(self):
        def verify(node):
            if isinstance(node, dict):
                if "path" in node and "sha256" in node:
                    path = ROOT / node["path"]
                    self.assertEqual(path.parent, ARTIFACTS)
                    self.assertEqual(sha(path), node["sha256"])
                if "manifest_sha256" in node:
                    self.assertEqual(sha(ARTIFACTS / "dataset-index.json"), node["manifest_sha256"])
                if "config_hash" in node:
                    self.assertEqual(sha(ARTIFACTS / "config.json"), node["config_hash"])
                for value in node.values():
                    verify(value)
            elif isinstance(node, list):
                for value in node:
                    verify(value)
        for p in sorted(FIXTURES.glob("valid/*.json")):
            with self.subTest(fixture=p.name):
                verify(json.loads(p.read_text(encoding="utf-8")))
        verify(json.loads((ARTIFACTS / "dataset-index.json").read_text(encoding="ascii")))
        self.assertNotEqual(sha(ARTIFACTS / "train.jsonl"), sha(ARTIFACTS / "holdout.jsonl"))

    def test_synthetic_payloads_are_checkout_stable(self):
        self.assertEqual({p.name for p in ARTIFACTS.iterdir()},
                         {"config.json", "dataset-index.json", "holdout.jsonl",
                          "log.txt", "metrics.json", "train.jsonl"})
        for p in ARTIFACTS.iterdir():
            data = p.read_bytes()
            self.assertTrue(data.isascii())
            self.assertNotIn(b"\r", data)
            self.assertNotIn(b"\n", data)


if __name__ == "__main__":
    unittest.main()
