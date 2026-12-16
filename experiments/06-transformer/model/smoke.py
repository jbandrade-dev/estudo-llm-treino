"""CPU smoke for #18: parameter table, forward timing per preset, micro-overfit.

No long training, no GPU, no data download. Prints one JSON object to stdout.
  PYTHONPATH=experiments/06-transformer python -m model.smoke
"""
from __future__ import annotations

import json
import math
import platform
import time

import torch

from .bigram import BigramLM
from .config import PRESETS, count_params
from .data_utils import ByteTokenizer
from .gpt import CausalLM

TEXT = "A tensão admissível do aço é 250 MPa."


def main() -> dict:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    out: dict = {"torch": torch.__version__, "python": platform.python_version(), "threads": 1, "presets": {}}
    for name, cfg in PRESETS.items():
        m = CausalLM(cfg).eval()
        assert m.num_params() == count_params(cfg)
        T = min(128, cfg.max_seq_len)
        idx = torch.randint(0, cfg.vocab_size, (1, T))
        with torch.no_grad():
            m(idx)
            t0 = time.perf_counter()
            m(idx)
            dt = time.perf_counter() - t0
        out["presets"][name] = {
            "config": cfg.to_dict(),
            "params": count_params(cfg),
            "params_non_embedding": count_params(cfg, exclude_embeddings=True),
            "cpu_forward_ms_1x%d" % T: round(dt * 1000, 1),
        }
    tok = ByteTokenizer()
    ids = torch.tensor([tok.encode(TEXT)[:33]])
    idx, tgt = ids[:, :-1], ids[:, 1:]
    m = CausalLM(PRESETS["tiny"])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    log = []
    for step in range(300):
        _, loss = m(idx, tgt)
        if step % 25 == 0 or loss.item() < 0.1:
            log.append([step, round(loss.item(), 4)])
        if loss.item() < 0.1:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    gen = m.generate(ids[:, :1], max_new_tokens=idx.shape[1])
    bg = BigramLM(tok.vocab_size)
    _, bl = bg(idx, tgt)
    out["micro_overfit"] = {
        "text": TEXT, "tokens": int(ids.shape[1]), "ln_vocab": round(math.log(tok.vocab_size), 4),
        "loss_log": log, "steps": step, "final_loss": round(loss.item(), 4),
        "greedy_reproduces_text": tok.decode(gen[0].tolist()) == tok.decode(ids[0].tolist()),
        "bigram_init_loss": round(bl.item(), 4),
    }
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, ensure_ascii=False))
