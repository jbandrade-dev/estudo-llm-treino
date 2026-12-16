"""01B (#10) C5: exporta o adapter LoRA treinado para GGUF Q4_K_M e reavalia o GGUF com llama.cpp.

  python export_gguf_kaggle.py export  --adapter /kaggle/working/engmath_adapter --out /kaggle/working/engmath_q4 \
         --report OUT/gguf_export.json
  python export_gguf_kaggle.py predict --gguf M.gguf --split S.jsonl --ids IDS.json --out OUT/gguf100.jsonl \
         --summary OUT/gguf_runtime.json

`export` usa o fluxo suportado pelo Unsloth (`save_pretrained_gguf`, que funde o LoRA, converte com o
`convert_hf_to_gguf.py` do llama.cpp e quantiza). `predict` sobe o `llama-server` do mesmo llama.cpp em CPU e manda
o prompt já formatado pelo MESMO chat template do treino (tokenizer HF, `enable_thinking=False`), com decode guloso.
Cada predição tem o mesmo formato das de predict_kaggle.py, então `smoke_01a.py score/pair` valem para as duas.
Os tempos medidos aqui são da CPU do Kaggle: diagnóstico, não benchmark de VPS/Android (#24).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SEARCH_ROOTS = (Path.cwd(), Path.home(), Path("/kaggle/working"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_q4(paths):
    """O único .gguf Q4_K_M de texto entre os gerados (projetor de visão `mmproj` fica de fora). Zero ou mais de
    um é erro: não escolher às cegas."""
    cands = [Path(p) for p in paths if "q4_k_m" in Path(p).name.lower() and "mmproj" not in Path(p).name.lower()]
    if len(cands) != 1:
        raise RuntimeError("esperava 1 GGUF Q4_K_M, achei %d: %s" % (len(cands), [str(p) for p in paths]))
    return cands[0]


def find_llama_cpp_dirs(roots=SEARCH_ROOTS):
    seen, out = set(), []
    for root in roots:
        for cand in (root / "llama.cpp", root / ".unsloth" / "llama.cpp"):
            if cand.is_dir() and cand.resolve() not in seen:
                seen.add(cand.resolve())
                out.append(cand)
    return out


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def llama_cpp_version(server):
    """Commit do checkout git do llama.cpp ou, no binário pré-compilado do Unsloth (que não é checkout),
    o conteúdo de UNSLOTH_PREBUILT_INFO.json ao lado dele."""
    server = Path(server)
    for d in (server.parent, server.parent.parent, server.parent.parent.parent):
        info = d / "UNSLOTH_PREBUILT_INFO.json"
        if info.is_file():
            try:
                return {"prebuilt_info": json.loads(info.read_text(encoding="utf-8"))}
            except ValueError:
                return {"prebuilt_info_raw": info.read_text(encoding="utf-8", errors="replace")[:2000]}
        if (d / ".git").exists():
            return {"commit": git_rev(d)}
    return {}


def cmd_export(a):
    import importlib.metadata
    import torch
    from unsloth import FastLanguageModel
    start = time.time()
    model, tok = FastLanguageModel.from_pretrained(model_name=a.adapter, max_seq_length=2048, load_in_16bit=True,
                                                   load_in_4bit=False, dtype=torch.float16)
    model.save_pretrained_gguf(a.out, tok, quantization_method="q4_k_m")
    out = Path(a.out)
    # Só os .gguf desta exportação: o checkout do llama.cpp traz vocabulários de teste .gguf (models/ggml-vocab-*).
    made = sorted(p for p in out.parent.rglob("*.gguf")
                  if p.stat().st_mtime >= start - 1 and "llama.cpp" not in p.parts)
    q4 = pick_q4(made)
    llama = [{"path": str(d), "commit": git_rev(d)} for d in find_llama_cpp_dirs()]
    server = find_server()
    if server:
        llama.append({"server": str(server), **llama_cpp_version(server)})
    report = {"schema_version": "engmath_01b_gguf_export/1", "adapter": a.adapter, "quantization": "Q4_K_M",
              "q4_k_m": {"path": str(q4), "name": q4.name, "size_bytes": q4.stat().st_size, "sha256": sha256(q4)},
              "all_gguf": [{"name": p.name, "size_bytes": p.stat().st_size} for p in made],
              "llama_cpp": llama, "unsloth": importlib.metadata.version("unsloth"),
              "seconds": round(time.time() - start, 1)}
    if a.copy_to:
        Path(a.copy_to).mkdir(parents=True, exist_ok=True)
        shutil.copy2(q4, Path(a.copy_to) / q4.name)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def find_server(explicit=None):
    if explicit:
        return Path(explicit)
    for d in find_llama_cpp_dirs():
        for c in (d / "build" / "bin" / "llama-server", d / "llama-server"):
            if c.is_file() and os.access(c, os.X_OK):
                return c
    found = shutil.which("llama-server")
    return Path(found) if found else None


def build_server(log):
    """llama-server em CPU, do mesmo checkout que o Unsloth usou para converter (ou um clone novo, registrado)."""
    dirs = find_llama_cpp_dirs()
    src = dirs[0] if dirs else Path("/kaggle/working/llama.cpp")
    if not dirs:
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(src)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    bdir = src / "build-server"
    subprocess.run(["cmake", "-S", str(src), "-B", str(bdir), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF",
                    "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=log, stderr=subprocess.STDOUT)
    subprocess.run(["cmake", "--build", str(bdir), "--target", "llama-server", "-j", str(os.cpu_count() or 2)],
                   check=True, stdout=log, stderr=subprocess.STDOUT)
    return bdir / "bin" / "llama-server", src


def http_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(base, seconds=600, proc=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False  # servidor morreu: não esperar o prazo inteiro
        try:
            if http_json(base + "/health", timeout=10).get("status") == "ok":
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(2)
    return False


def completion_record(row_id, resp, max_new_tokens, seconds):
    """Mesmo formato de predict_kaggle.py. Truncada = n_predict esgotado ou parada por limite."""
    if "tokens_predicted" not in resp:
        raise RuntimeError("resposta do llama-server sem tokens_predicted: %s" % sorted(resp))
    n = int(resp["tokens_predicted"])
    hit = n >= max_new_tokens or resp.get("stop_type") == "limit"
    return {"id": row_id, "response": str(resp.get("content", "")).strip(), "generated_tokens": n,
            "max_new_tokens": max_new_tokens, "hit_max_new_tokens": bool(hit), "seconds": round(seconds, 3),
            "stop_type": resp.get("stop_type")}


def percentile(values, q):
    """Percentil por posição mais próxima (nearest-rank), sem interpolar."""
    if not values:
        return None
    s = sorted(values)
    k = max(1, -(-len(s) * q // 100))
    return s[int(k) - 1]


def peak_rss_bytes(pid):
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def format_prompts(rows, model_name):
    from transformers import AutoTokenizer
    from engmath.generate import SYSTEM
    tok = AutoTokenizer.from_pretrained(model_name)
    out = []
    for r in rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return out


def run_predictions(base, rows, prompts, max_new_tokens, seed=3407):
    recs = []
    for r, prompt in zip(rows, prompts):
        start = time.monotonic()
        resp = http_json(base + "/completion", {"prompt": prompt, "n_predict": max_new_tokens, "temperature": 0,
                                                "top_k": 1, "seed": seed, "cache_prompt": False, "stream": False})
        recs.append(completion_record(r["id"], resp, max_new_tokens, time.monotonic() - start))
    return recs


def cmd_predict(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from predict_kaggle import select_rows
    rows = [json.loads(x) for x in Path(a.split).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = select_rows(rows, a.ids, 0)
    prompts = format_prompts(rows, a.tokenizer)
    log_path = Path(a.summary).with_suffix(".server.log")
    with open(log_path, "w", encoding="utf-8") as log:
        server, built_from = find_server(a.server), None
        if server is None:
            server, built_from = build_server(log)
        threads = a.threads or os.cpu_count() or 2
        base = "http://127.0.0.1:%d" % a.port
        proc = subprocess.Popen([str(server), "-m", a.gguf, "--host", "127.0.0.1", "--port", str(a.port),
                                 "-c", str(a.context), "-np", "1", "-t", str(threads), "-ngl", "0"],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            if not wait_health(base, proc=proc):
                raise RuntimeError("llama-server não ficou pronto (veja %s)" % log_path)
            load_s = time.monotonic() - t0
            recs = run_predictions(base, rows, prompts, a.max_new_tokens)
            rss = peak_rss_bytes(proc.pid)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    secs = [r["seconds"] for r in recs]
    toks = sum(r["generated_tokens"] for r in recs)
    llama_dir = built_from or (server.parent.parent.parent if server.parent.name == "bin" else server.parent)
    summary = {"schema_version": "engmath_01b_gguf_runtime/1", "gguf": a.gguf, "gguf_sha256": sha256(a.gguf),
               "n": len(recs), "threads": threads, "context": a.context, "device": "Kaggle CPU (diagnóstico, não VPS)",
               "server": str(server), "llama_cpp_commit": git_rev(llama_dir),
               "llama_cpp_version": llama_cpp_version(server), "startup_seconds": round(load_s, 2),
               "latency_seconds": {"p50": percentile(secs, 50), "p95": percentile(secs, 95), "max": max(secs) if secs else None},
               "generated_tokens_total": toks, "decode_tokens_per_second_overall": round(toks / sum(secs), 2) if secs and sum(secs) else None,
               "server_peak_rss_bytes": rss, "truncated": [r["id"] for r in recs if r["hit_max_new_tokens"]]}
    Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--adapter", default="/kaggle/working/engmath_adapter")
    e.add_argument("--out", default="/kaggle/working/engmath_q4")
    e.add_argument("--report", required=True)
    e.add_argument("--copy-to", help="pasta de saída que recebe só o Q4_K_M")
    q = sub.add_parser("predict")
    q.add_argument("--gguf", required=True)
    q.add_argument("--split", required=True)
    q.add_argument("--ids", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--summary", required=True)
    q.add_argument("--tokenizer", default="unsloth/Qwen3.5-2B")
    q.add_argument("--server")
    q.add_argument("--port", type=int, default=8089)
    q.add_argument("--context", type=int, default=2048)
    q.add_argument("--threads", type=int)
    q.add_argument("--max-new-tokens", type=int, default=600)
    a = p.parse_args(argv)
    return cmd_export(a) if a.cmd == "export" else cmd_predict(a)


if __name__ == "__main__":
    raise SystemExit(main())
