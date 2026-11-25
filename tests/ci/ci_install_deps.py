"""CPU-compatible dependency resolver and installer for CI (stdlib-only).

Selects CPU-compatible dependency declarations when present in the repository
and filters out GPU/CUDA-only or remote-job packages so CPU CI never pulls
CUDA wheels or remote notebook clients.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None  # type: ignore

PYTORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"

GPU_OR_REMOTE_ONLY_PACKAGES = frozenset(
    {
        "apex",
        "auto-gptq",
        "autoawq",
        "bitsandbytes",
        "cupy",
        "cupy-cuda11x",
        "cupy-cuda12x",
        "deepspeed",
        "flash-attn",
        "kaggle",
        "kagglehub",
        "peft-cuda",
        "tensorrt",
        "torchao",
        "triton",
        "unsloth",
        "unsloth-zoo",
        "vllm",
        "xformers",
    }
)

GPU_PACKAGE_PREFIXES = ("nvidia-", "cuda-", "cupy-cuda")
TORCH_FAMILY = frozenset({"torch", "torchvision", "torchaudio"})

REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def extract_package_name(spec: str) -> str | None:
    stripped = spec.strip()
    if not stripped or stripped.startswith("#") or stripped.startswith("-"):
        return None
    m = REQ_NAME_RE.match(stripped)
    if not m:
        return None
    return normalize_package_name(m.group(1))


def is_gpu_or_remote_package(pkg_name: str) -> bool:
    norm = normalize_package_name(pkg_name)
    if norm in GPU_OR_REMOTE_ONLY_PACKAGES:
        return True
    return any(norm.startswith(prefix) for prefix in GPU_PACKAGE_PREFIXES)


def _strip_inline_comment(line: str) -> str:
    # Only treat '#' preceded by whitespace (or at line start) as a comment.
    out: list[str] = []
    for idx, ch in enumerate(line):
        if ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            break
        out.append(ch)
    return "".join(out).strip()


def _parse_requirements_file(
    req_path: Path,
    repo_root: Path,
    visited: set[Path],
) -> tuple[list[str], list[dict[str, str]]]:
    specs: list[str] = []
    skipped: list[dict[str, str]] = []
    resolved = req_path.resolve()
    if resolved in visited or not resolved.is_file():
        return specs, skipped
    visited.add(resolved)

    root = repo_root.resolve()
    rel = resolved.relative_to(root).as_posix()

    for raw_line in resolved.read_text(encoding="utf-8").splitlines():
        line = _strip_inline_comment(raw_line)
        if not line:
            continue

        m_ref = re.match(r"^(?:-r|--requirement)\s+(.+)$", line)
        if m_ref:
            nested_raw = m_ref.group(1).strip().strip("\"'")
            nested = (resolved.parent / nested_raw).resolve()
            try:
                nested.relative_to(root)
            except ValueError:
                skipped.append(
                    {"source": rel, "spec": line, "reason": "escapes_repo_root"}
                )
                continue
            sub_specs, sub_skipped = _parse_requirements_file(nested, root, visited)
            specs.extend(sub_specs)
            skipped.extend(sub_skipped)
            continue

        if line.startswith("-"):
            lower = line.lower()
            if "cu11" in lower or "cu12" in lower or "cuda" in lower:
                skipped.append(
                    {"source": rel, "spec": line, "reason": "cuda_index_option"}
                )
            else:
                skipped.append(
                    {"source": rel, "spec": line, "reason": "pip_option_not_applied"}
                )
            continue

        pkg = extract_package_name(line)
        if pkg is None:
            skipped.append({"source": rel, "spec": line, "reason": "unrecognized_spec"})
            continue

        if is_gpu_or_remote_package(pkg):
            skipped.append(
                {"source": rel, "spec": line, "reason": "gpu_or_remote_only_package"}
            )
            continue

        specs.append(line)

    return specs, skipped


def _parse_pyproject_dependencies(
    pyproject_path: Path, repo_root: Path
) -> tuple[list[str], list[dict[str, str]]]:
    specs: list[str] = []
    skipped: list[dict[str, str]] = []
    if tomllib is None or not pyproject_path.is_file():
        return specs, skipped

    rel = pyproject_path.resolve().relative_to(repo_root.resolve()).as_posix()
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except Exception as exc:
        skipped.append(
            {"source": rel, "spec": "pyproject.toml", "reason": f"parse_error:{exc}"}
        )
        return specs, skipped

    deps = data.get("project", {}).get("dependencies", [])
    if not isinstance(deps, list):
        return specs, skipped

    for item in deps:
        if not isinstance(item, str) or not item.strip():
            continue
        pkg = extract_package_name(item)
        if pkg is None:
            continue
        if is_gpu_or_remote_package(pkg):
            skipped.append(
                {"source": rel, "spec": item, "reason": "gpu_or_remote_only_package"}
            )
            continue
        specs.append(item.strip())

    return specs, skipped


def discover_cpu_dependency_plan(repo_root: Path) -> dict[str, Any]:
    """Build a deterministic CPU-only dependency installation plan."""
    root = repo_root.resolve()
    candidate_files: list[Path] = []

    preferred_root = [
        root / "requirements-ci.txt",
        root / "requirements-cpu.txt",
    ]
    found_preferred = [p for p in preferred_root if p.is_file()]
    if found_preferred:
        candidate_files.extend(found_preferred)
    elif (root / "requirements.txt").is_file():
        candidate_files.append(root / "requirements.txt")

    # Slice-level CPU requirements when present (never pull arbitrary GPU requirements.txt).
    for pattern in (
        "experiments/*/requirements-ci.txt",
        "experiments/*/requirements-cpu.txt",
        "harness/requirements-ci.txt",
        "harness/requirements-cpu.txt",
        "infrastructure/**/requirements-ci.txt",
        "infrastructure/**/requirements-cpu.txt",
    ):
        for match in sorted(root.glob(pattern)):
            if match.is_file() and match not in candidate_files:
                candidate_files.append(match)

    visited: set[Path] = set()
    raw_specs: list[str] = []
    skipped: list[dict[str, str]] = []
    sources: list[str] = []

    for req_file in candidate_files:
        sources.append(req_file.relative_to(root).as_posix())
        file_specs, file_skipped = _parse_requirements_file(req_file, root, visited)
        raw_specs.extend(file_specs)
        skipped.extend(file_skipped)

    if not found_preferred and (root / "pyproject.toml").is_file():
        py_specs, py_skipped = _parse_pyproject_dependencies(
            root / "pyproject.toml", root
        )
        if py_specs or py_skipped:
            sources.append("pyproject.toml")
        raw_specs.extend(py_specs)
        skipped.extend(py_skipped)

    # Deduplicate while preserving order.
    deduped_specs: list[str] = []
    seen_specs: set[str] = set()
    for spec in raw_specs:
        if spec not in seen_specs:
            seen_specs.add(spec)
            deduped_specs.append(spec)

    uses_torch = any(
        (extract_package_name(spec) or "") in TORCH_FAMILY for spec in deduped_specs
    )

    pip_command: list[str] = []
    if deduped_specs:
        pip_command = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
        if uses_torch:
            pip_command.extend(["--extra-index-url", PYTORCH_CPU_INDEX_URL])
        pip_command.extend(deduped_specs)

    return {
        "schema_version": "engmath-ci-deps-plan/0.1-provisional",
        "provisional": True,
        "sources": sources,
        "specs_to_install": deduped_specs,
        "skipped": skipped,
        "cpu_wheel_index_used": PYTORCH_CPU_INDEX_URL if uses_torch else None,
        "pip_command": pip_command,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resolve (and optionally install) CPU-compatible CI dependencies."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan without installing anything (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Execute pip install for resolved CPU-compatible packages.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to write JSON dependency report.",
    )
    args = parser.parse_args(argv)

    plan = discover_cpu_dependency_plan(args.repo_root)
    plan["applied"] = False
    plan["exit_code"] = 0

    if args.apply and plan["pip_command"]:
        print(
            f"[ci_install_deps] Installing {len(plan['specs_to_install'])} CPU-compatible package(s)..."
        )
        proc = subprocess.run(plan["pip_command"], check=False)
        plan["applied"] = True
        plan["exit_code"] = proc.returncode
    elif args.apply:
        print(
            "[ci_install_deps] No CPU requirements to install; running stdlib-only environment."
        )
    else:
        print(json.dumps(plan, indent=2, sort_keys=True))

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return int(plan["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
