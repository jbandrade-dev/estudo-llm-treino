"""CLI do pré-treino 06C (#19): orçamento -> treino com checkpoint/resume -> BPB pareado com baselines.

Exemplo (CPU, a partir da raiz do repo):
  python experiments/06-transformer/train/pretrain.py --preset s5m --seq-len 256 --batch-size 16 \
      --total-steps 600 --stop-at 300 --seconds 3600 \
      --authorization experiments/06-transformer/reports/authorization_cpu.json \
      --ckpt-dir /tmp/06c-ckpt --run-id cpu-s5m
Rodar de novo com o mesmo --ckpt-dir retoma do último checkpoint (o consumo acumulado continua contando).
Nada aqui usa GPU sem `--device cuda` e uma autorização com gpu_authorized=true.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
EXP = HERE.parents[1]
REPO = EXP.parents[1]
for p in (str(REPO), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from harness.compute import checkpoint as ckpt_mod  # noqa: E402
from harness.compute import runner  # noqa: E402
from model.config import count_params, get_preset  # noqa: E402
from tokenizer import load_tokenizer  # noqa: E402
from train import baselines, bpb  # noqa: E402
from train.batching import build_stream  # noqa: E402
from train.budget import load_authorization, make_job, require_allow  # noqa: E402
from train.data import load_split, training_docs  # noqa: E402
from train.evaluate import mean_loss, model_doc_nll  # noqa: E402
from train.memory import static_train_bytes  # noqa: E402
from train.trainer import LMTrainer  # noqa: E402

CORPORA = ("general", "technical")
BIGRAM_K_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)


def _git_head():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="s5m")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--total-steps", type=int, required=True, help="passos da corrida inteira (schedule e pedido)")
    ap.add_argument("--stop-at", type=int, default=None, help="parar nesta invocação ao atingir este passo")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, required=True, help="tempo de treino pedido (acumulado)")
    ap.add_argument("--device", default="cpu", choices=("cpu",),
                    help="só CPU nesta versão; GPU exige autorização própria e outra rodada")
    ap.add_argument("--authorization", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=0, help="0 = só no fim")
    ap.add_argument("--eval-docs", type=int, default=40, help="docs de val por corpus na avaliação intermediária")
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0, help="0 = padrão do torch")
    ap.add_argument("--with-test", action="store_true", help="avaliar também o holdout (purpose=evaluate)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", default=str(EXP / "reports"))
    return ap.parse_args(argv)


def evaluate_all(model, tok, splits, seq_len, eval_batch, bigram_k):
    """BPB do modelo e dos baselines nos mesmos documentos, por corpus/split, com comparações pareadas."""
    train_stream, uni, bi_by_k = splits["_baselines"]
    out = {}
    for key, s in splits.items():
        if key.startswith("_"):
            continue
        nbytes = [len(t.encode("utf-8")) for t in s.texts]
        t0 = time.perf_counter()
        m_nll = model_doc_nll(model, s.tokens, bos_id=tok.bos_id, pad_id=tok.pad_id, seq_len=seq_len,
                              batch_size=eval_batch)
        dt = time.perf_counter() - t0
        systems = {
            "model": m_nll,
            "uniform": [baselines.UniformLM(tok.vocab_size).doc_nll(d) for d in s.tokens],
            "unigram": [uni.doc_nll(d) for d in s.tokens],
            "bigram": [bi_by_k[bigram_k].doc_nll(d, bos_id=tok.bos_id) for d in s.tokens],
        }
        res = {"documents": len(s.texts), "tokens": s.n_tokens, "bytes": s.n_bytes, "text_sha256": s.sha256,
               "bytes_per_token": s.n_bytes / s.n_tokens, "model_eval_seconds": round(dt, 2),
               "model_mean_loss_nats": mean_loss(m_nll, s.tokens), "bpb": {}, "paired_vs_model": {}}
        for name, nll in systems.items():
            res["bpb"][name] = bpb.corpus_bpb(nll, nbytes)
        for name in ("uniform", "unigram", "bigram"):
            res["paired_vs_model"][name] = bpb.paired_bpb(systems[name], m_nll, nbytes, label_a=name,
                                                          label_b="model")
        out[key] = res
    return out


def main(argv=None):
    a = parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ("06c_%s_log.jsonl" % a.run_id)
    report_path = out_dir / ("06c_%s.json" % a.run_id)
    t_start = time.time()

    cfg = get_preset(a.preset, dropout=a.dropout)
    tok = load_tokenizer()
    if tok.vocab_size != cfg.vocab_size:
        raise SystemExit("vocab do tokenizer (%d) != modelo (%d)" % (tok.vocab_size, cfg.vocab_size))

    # --- orçamento antes de qualquer trabalho caro ---
    auth = load_authorization(a.authorization)
    job = make_job(device=a.device, mode="train", steps=a.total_steps, tokens_per_step=a.batch_size * a.seq_len,
                   seconds=a.seconds, run_id=a.run_id)
    limits = require_allow(job, auth)

    # --- dados ---
    t0 = time.perf_counter()
    train_splits = [load_split(c, "train", tok) for c in CORPORA]
    stream = build_stream(training_docs(train_splits), tok.eos_id)
    val = {"%s/val" % c: load_split(c, "val", tok) for c in CORPORA}
    data_seconds = time.perf_counter() - t0
    train_ids = np.unique(stream)
    data_info = {
        "train": {s.corpus: {"documents": len(s.texts), "tokens": s.n_tokens, "bytes": s.n_bytes,
                             "text_sha256": s.sha256} for s in train_splits},
        "stream_tokens": int(len(stream)),
        "vocab_ids_seen_in_train": int(len(train_ids)),
        "vocab_coverage_train": len(train_ids) / tok.vocab_size,
        "val_tokens_unseen_in_train": {k: float(np.mean(~np.isin(np.concatenate([np.asarray(t) for t in s.tokens]),
                                                                  train_ids))) for k, s in val.items()},
        "load_and_tokenize_seconds": round(data_seconds, 2),
        "planned_tokens": a.total_steps * a.batch_size * a.seq_len,
        "planned_epochs": a.total_steps * a.batch_size * a.seq_len / len(stream),
    }

    trainer = LMTrainer(cfg, stream, a.ckpt_dir, seed=a.seed, batch_size=a.batch_size, seq_len=a.seq_len,
                        lr=a.lr, warmup_steps=a.warmup, total_steps=a.total_steps, min_lr_ratio=a.min_lr_ratio,
                        weight_decay=a.weight_decay)
    history = []
    orig_step = trainer.train_step

    def logged_step():
        out = orig_step()
        history.append({"step": trainer.step_count, "loss": out["loss"], "lr": out["lr"],
                        "grad_norm": out["grad_norm"], "t": round(time.time() - t_start, 3)})
        return out

    trainer.train_step = logged_step

    target = min(a.stop_at or a.total_steps, a.total_steps)
    chunk = a.eval_every or target
    runs = []
    mid_evals = []
    small_val = {k: v for k, v in val.items()}
    while True:
        latest = ckpt_mod.load_latest(a.ckpt_dir)
        cur = latest[0]["step"] if latest else 0
        if cur >= target:
            if latest and trainer.step_count != cur:
                trainer.load_state_dict(runner.trainer_state(latest[0]))
            break
        nxt = min(target, (cur // chunk + 1) * chunk)
        res = runner.run(trainer, nxt, limits, a.ckpt_dir, checkpoint_every=a.checkpoint_every, keep_last=2,
                         tokens_per_step=a.batch_size * a.seq_len)
        res["peak_rss_bytes_so_far"] = _peak_rss_bytes()
        runs.append(res)
        with open(log_path, "a", encoding="utf-8") as fh:
            for h in history:
                fh.write(json.dumps(h) + "\n")
            fh.write(json.dumps({"event": "run", "run_state": res["run_state"], "step": res["step"],
                                 "cumulative": res["cumulative"], "resumed_from": res["resumed_from"]}) + "\n")
        history.clear()
        print(json.dumps({"step": res["step"], "state": res["run_state"], "loss": trainer.last_loss,
                          "cumulative": res["cumulative"]}), flush=True)
        if res["run_state"] != "COMPLETED":
            break
        if a.eval_every and res["step"] < target:
            ev = {}
            for k, s in small_val.items():
                docs = s.tokens[:a.eval_docs]
                nll = model_doc_nll(trainer.model, docs, bos_id=tok.bos_id, pad_id=tok.pad_id, seq_len=a.seq_len,
                                    batch_size=a.eval_batch)
                ev[k] = {"docs": len(docs), "mean_loss_nats": mean_loss(nll, docs),
                         "bpb": bpb.bits_per_byte(math.fsum(nll), sum(len(t.encode("utf-8"))
                                                                       for t in s.texts[:a.eval_docs]))}
            mid_evals.append({"step": res["step"], "val_subset": ev})
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "eval", "step": res["step"], "val_subset": ev}) + "\n")
            print(json.dumps({"eval_step": res["step"], "val_subset": ev}), flush=True)

    # --- avaliação final: modelo e baselines no mesmo texto ---
    final_state = runs[-1]["run_state"] if runs else "COMPLETED"
    uni = baselines.UnigramLM(stream, tok.vocab_size)
    bi_by_k = {k: baselines.BigramLM(stream, tok.vocab_size, k=k, unigram=uni) for k in BIGRAM_K_GRID}
    # k do bigrama escolhido em val (os dois corpora juntos); test não participa da escolha
    k_scores = {}
    for k, bi in bi_by_k.items():
        nll = sum(bi.doc_nll(d, bos_id=tok.bos_id) for s in val.values() for d in s.tokens)
        k_scores[k] = nll / (math.log(2) * sum(s.n_bytes for s in val.values()))
    best_k = min(k_scores, key=k_scores.get)
    eval_splits = dict(val)
    if a.with_test:
        for c in CORPORA:
            eval_splits["%s/test" % c] = load_split(c, "test", tok, purpose="evaluate")
    eval_splits["_baselines"] = (stream, uni, bi_by_k)
    evaluation = evaluate_all(trainer.model, tok, eval_splits, a.seq_len, a.eval_batch, best_k)

    ckpts = ckpt_mod.list_checkpoints(a.ckpt_dir)
    ckpt_info = []
    keep = set()
    for p in ckpts:
        state, _, manifest = ckpt_mod.load_checkpoint(p)
        keep |= trainer.referenced_blobs([state])
        ckpt_info.append({"dir": p.name, "step": state["step"], "state_sha256": manifest["state_sha256"],
                          "model_blob_sha256": state["model"]["blob"], "x-runner": state.get(runner.RUNNER_KEY)})
    removed = trainer.store.gc(keep)

    report = {
        "schema_version": "06c_pretrain_report/1",
        "issue": 19,
        "run_id": a.run_id,
        "git_head": _git_head(),
        "command": "python " + " ".join([os.path.relpath(HERE, REPO)] + (argv if argv is not None else sys.argv[1:])),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "platform": platform.platform(), "cpu": _cpu_model(), "cpu_count": os.cpu_count(),
                        "torch_threads": torch.get_num_threads(), "device": a.device, "cuda_available": False},
        "model": {"preset": a.preset, "config": cfg.to_dict(), "params": count_params(cfg),
                  "params_non_embedding": count_params(cfg, exclude_embeddings=True),
                  "static_train_memory": static_train_bytes(cfg)},
        "training": {"seq_len": a.seq_len, "batch_size": a.batch_size, "tokens_per_step": a.batch_size * a.seq_len,
                     "total_steps": a.total_steps, "stop_at": target, "lr": a.lr, "warmup": a.warmup,
                     "min_lr_ratio": a.min_lr_ratio, "weight_decay": a.weight_decay, "seed": a.seed,
                     "optimizer": "AdamW(0.9, 0.95), clip 1.0, sem decay em normas",
                     "final_step": trainer.step_count, "run_state": final_state},
        "budget": {"job": job, "authorization_source": auth.get("source"), "gpu_authorized": auth.get("gpu_authorized"),
                   "limits": {"max_steps": limits.max_steps, "max_tokens": limits.max_tokens,
                              "max_seconds": limits.max_seconds, "max_retries": limits.max_retries}, "cost": 0},
        "runs_this_invocation": runs,
        "throughput": _throughput(runs),
        "peak_rss_bytes": _peak_rss_bytes(),
        "data": data_info,
        "intermediate_evals": mid_evals,
        "bigram_k_selection_on_val": {"grid_bpb": {str(k): v for k, v in k_scores.items()}, "chosen_k": best_k},
        "evaluation": evaluation,
        "checkpoints": ckpt_info,
        "blobs_garbage_collected": removed,
        "wall_seconds_this_invocation": round(time.time() - t_start, 1),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "state": final_state,
                      "bpb": {k: {s: round(v["bpb"][s]["bpb"], 4) for s in v["bpb"]} for k, v in evaluation.items()}},
                     ensure_ascii=False), flush=True)
    return 0 if final_state == "COMPLETED" else 1


def _throughput(runs):
    steps = sum(r["observed"]["steps"] for r in runs)
    tokens = sum(r["observed"]["tokens"] for r in runs)
    secs = sum(r["observed"]["seconds"] for r in runs)
    return {"steps": steps, "tokens": tokens, "seconds": round(secs, 3),
            "tokens_per_second": round(tokens / secs, 1) if secs else None,
            "note": "inclui gravação de checkpoint; avaliação fica fora"}


if __name__ == "__main__":
    sys.exit(main())
