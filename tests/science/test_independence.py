"""O avaliador não importa o trainer nem o scorer legado (scorer não reutiliza a loss do trainer)."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "harness" / "eval"
FORBIDDEN = ("train_kaggle", "predict_kaggle", "trl", "transformers", "unsloth", "torch", "datasets",
             "engmath.evaluate", "engmath.generate")


def forbidden_imports(source):
    found = []
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # Import relativo (`from .. import train_kaggle`, `from ..engmath import evaluate`): sem o prefixo do
            # pacote, os nomes importados são comparados do mesmo jeito.
            if node.module:
                names = [node.module] + ["%s.%s" % (node.module, a.name) for a in node.names]
            else:
                names = [a.name for a in node.names]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
            names = [a.value for a in node.args[:1] if isinstance(a, ast.Constant)]
        for n in names:
            if any(n == f or n.startswith(f + ".") for f in FORBIDDEN):
                found.append(n)
    return found


class IndependenceTests(unittest.TestCase):
    def test_eval_sources_exist(self):
        self.assertTrue((EVAL / "scorer.py").is_file())
        self.assertTrue((EVAL / "reference.py").is_file())

    def test_no_trainer_or_legacy_scorer_imports(self):
        for path in sorted(EVAL.rglob("*.py")):
            self.assertEqual(forbidden_imports(path.read_text(encoding="utf-8")), [], path.name)

    def test_mutation_detector_catches_injected_imports(self):
        for src in ("import train_kaggle", "from engmath import evaluate", "from engmath.evaluate import evaluate",
                    "import torch.nn", "__import__('trl')", "from transformers import AutoModel",
                    "from .. import train_kaggle", "from ...engmath import evaluate", "from ..trl import SFTTrainer"):
            self.assertNotEqual(forbidden_imports(src), [], src)
        self.assertEqual(forbidden_imports("from engmath.engine import calculate_cabinet"), [])
        self.assertEqual(forbidden_imports("from . import IGNORE_INDEX\nfrom .reference import bits_per_byte"), [])


if __name__ == "__main__":
    unittest.main()
