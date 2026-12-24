"""Perfil de treino (throughput) por preset (#19): tokens/s de um passo completo (forward+backward+AdamW) e memória.

Cada preset roda num subprocesso próprio para o pico de RSS não misturar presets. Em CPU a memória medida é
RSS do processo; VRAM (`torch.cuda.max_memory_allocated`) só é medida quando houver GPU autorizada.
  python experiments/06-transformer/train/throughput.py --presets s5m m15m l30m --batch-size 8 --seq-len 256 \
      --out experiments/06-transformer/reports/06c_profile_cpu.json
"""
from __future__ import annotations

import argparse
import json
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


def one(preset, batch_size, seq_len, warmup, steps, threads):
    import torch

    from model.config import count_params, get_preset
    from model.gpt import CausalLM
    from train.memory import static_train_bytes

    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    cfg = get_preset(preset)
    m = CausalLM(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(3, cfg.vocab_size, (batch_size, seq_len + 1), generator=g)
    x, y = idx[:, :-1], idx[:, 1:]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    times = []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
    times.sort()
    med = times[len(times) // 2]
    return {"preset": preset, "params": count_params(cfg), "batch_size": batch_size, "seq_len": seq_len,
            "tokens_per_step": batch_size * seq_len, "timed_steps": steps, "warmup_steps": warmup,
            "step_seconds_median": round(med, 4), "step_seconds_min": round(times[0], 4),
            "tokens_per_second_median": round(batch_size * seq_len / med, 1),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "rss_before_training_bytes": rss0, "static_train_memory": static_train_bytes(cfg),
            "torch_threads": torch.get_num_threads(), "vram_peak_bytes": None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["s5m", "m15m", "l30m"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a._one:
        print(json.dumps(one(a._one, a.batch_size, a.seq_len, a.warmup, a.steps, a.threads)))
        return 0
    import torch
    rows = []
    for p in a.presets:
        cmd = [sys.executable, str(HERE), "--_one", p, "--batch-size", str(a.batch_size), "--seq-len", str(a.seq_len),
               "--warmup", str(a.warmup), "--steps", str(a.steps), "--threads", str(a.threads)]
        res = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])
        print(json.dumps(res), flush=True)
        rows.append(res)
    report = {"schema_version": "06c_profile/1", "issue": 19, "device": "cpu",
              "command": "python " + " ".join([os.path.relpath(HERE, REPO)] + (argv if argv is not None else sys.argv[1:])),
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "platform": platform.platform(), "cpu_count": os.cpu_count()},
              "note": "Entrada aleatória; mede só custo de computação do passo (sem dados, sem checkpoint). "
                      "VRAM não medida: sem GPU nesta rodada.",
              "presets": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
