"""Gera os splits num diretório temporário e registra a ficha de bytes (#41).

Uso (da raiz do repo): python reports/D01/collect_evidence.py --out reports/D01/<so>_evidence.json
Sai com código 1 se algum split divergir de reports/01A/expected_splits.json.
"""
import argparse
import contextlib
import io
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engmath.generate import generate  # noqa: E402
from engmath.serialization import describe_file, write_text_lf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    pins = json.loads((ROOT / "reports/01A/expected_splits.json").read_text(encoding="utf-8"))["splits"]
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            generate(Path(d), seed=a.seed)
        files = {p.name: describe_file(p) for p in sorted(Path(d).iterdir())}
    match = {s: files[f"{s}.jsonl"]["sha256"] == p["sha256"] and files[f"{s}.jsonl"]["bytes"] == p["bytes"]
             for s, p in pins.items()}
    report = {
        "schema_version": "engmath_d01_reproducibility/1",
        "issue": 41,
        "command": f"python -m engmath.generate --out <dir> --seed {a.seed}",
        "platform": {"system": platform.system(), "release": platform.release(),
                     "python": platform.python_version(), "machine": platform.machine()},
        "matches_expected_splits": match,
        "files": files,
    }
    write_text_lf(a.out, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(match))
    return 0 if all(match.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
