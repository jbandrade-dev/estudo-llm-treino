"""Gera os splits num diretório temporário e registra o ambiente em
reports/41/reproducibility.json (#41).

Uso (da raiz do repo): python reports/41/collect_evidence.py
Substitui a entrada do mesmo sys.platform se já existir. Sai com código 1 se
algum split divergir de reports/01A/expected_splits.json.
"""
import argparse
import contextlib
import hashlib
import io
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engmath.generate import generate  # noqa: E402
from engmath.serialization import write_text_lf  # noqa: E402

SCHEMA = "engmath_41_reproducibility/1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/41/reproducibility.json"))
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    pins = json.loads((ROOT / "reports/01A/expected_splits.json").read_text(encoding="utf-8"))["splits"]
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            generate(Path(d), seed=a.seed)
        splits = {}
        for s in ("train", "val", "test", "stress"):
            b = (Path(d) / f"{s}.jsonl").read_bytes()
            splits[s] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "records": b.count(b"\n")}
        manifest_sha = hashlib.sha256((Path(d) / "manifest.json").read_bytes()).hexdigest()
    env = {
        "platform": sys.platform,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "splits": splits,
        "manifest_sha256": manifest_sha,
    }
    out = Path(a.out)
    doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    doc.update({"schema_version": SCHEMA, "seed": a.seed,
                "command": f"python -m engmath.generate --out <dir> --seed {a.seed}"})
    doc["environments"] = [e for e in doc.get("environments", []) if e.get("platform") != sys.platform] + [env]
    doc["environments"].sort(key=lambda e: e["platform"])
    write_text_lf(out, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    ok = all(splits[s]["sha256"] == p["sha256"] and splits[s]["bytes"] == p["bytes"]
             and splits[s]["records"] == p["records"] for s, p in pins.items())
    print(json.dumps({"platform": sys.platform, "matches_expected_splits": ok, "manifest_sha256": manifest_sha}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
