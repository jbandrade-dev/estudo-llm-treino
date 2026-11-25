"""Unit tests for CPU-compatible dependency resolver (dry-run only, no installs)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from ci_install_deps import PYTORCH_CPU_INDEX_URL, discover_cpu_dependency_plan


class TestCIInstallDeps(unittest.TestCase):
    def test_empty_repo_returns_stdlib_only_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = discover_cpu_dependency_plan(Path(tmp))
            self.assertEqual(plan["specs_to_install"], [])
            self.assertEqual(plan["pip_command"], [])
            self.assertIsNone(plan["cpu_wheel_index_used"])

    def test_filters_gpu_and_kaggle_packages_and_uses_cpu_torch_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text(
                "\n".join(
                    [
                        "# mixed dependencies",
                        "--extra-index-url https://download.pytorch.org/whl/cu121",
                        "numpy==1.26.4",
                        "torch==2.3.1",
                        "bitsandbytes==0.43.1",
                        "unsloth>=2024.8",
                        "nvidia-cudnn-cu12==8.9.2.26",
                        "kaggle==1.6.17",
                        "xformers==0.0.27",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            plan = discover_cpu_dependency_plan(root)
            self.assertEqual(plan["specs_to_install"], ["numpy==1.26.4", "torch==2.3.1"])
            self.assertEqual(plan["cpu_wheel_index_used"], PYTORCH_CPU_INDEX_URL)
            self.assertIn(PYTORCH_CPU_INDEX_URL, plan["pip_command"])
            skipped_specs = {item["spec"] for item in plan["skipped"]}
            self.assertIn("bitsandbytes==0.43.1", skipped_specs)
            self.assertIn("kaggle==1.6.17", skipped_specs)
            self.assertIn("unsloth>=2024.8", skipped_specs)
            self.assertIn("nvidia-cudnn-cu12==8.9.2.26", skipped_specs)

    def test_prefers_requirements_cpu_and_includes_slice_cpu_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text("vllm==0.5.0\n", encoding="utf-8")
            (root / "requirements-cpu.txt").write_text("numpy==1.26.4\n", encoding="utf-8")
            slice_req = root / "experiments" / "02-mlp" / "requirements-cpu.txt"
            slice_req.parent.mkdir(parents=True)
            slice_req.write_text("scipy==1.13.1\nnumpy==1.26.4\n", encoding="utf-8")

            plan = discover_cpu_dependency_plan(root)
            self.assertEqual(plan["specs_to_install"], ["numpy==1.26.4", "scipy==1.13.1"])
            self.assertIn("requirements-cpu.txt", plan["sources"])
            self.assertIn("experiments/02-mlp/requirements-cpu.txt", plan["sources"])
            self.assertNotIn("requirements.txt", plan["sources"])


if __name__ == "__main__":
    unittest.main()
