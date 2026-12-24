"""Treinador torch do pré-treino 06C, no protocolo do `harness.compute.runner` (#8).

Estado do checkpoint (`engmath-checkpoint/1`): `model`, `optimizer` e `rng` são referências a blobs
`torch.save` endereçados por conteúdo em `<ckpt_dir>/blobs/<sha256>.pt` (o runner grava só JSON); o sha256
fica no `state.json`, que o MANIFEST do checkpoint protege, e é conferido ao carregar. `scheduler` guarda o
passo do schedule e os hiperparâmetros; `cursor` é o próximo lote do amostrador determinístico
(`batching.make_batch(seed, step)`).
"""
from __future__ import annotations

import hashlib
import io
import os
import uuid
from pathlib import Path

import numpy as np
import torch

from model.config import GPTConfig
from model.gpt import CausalLM

from .batching import make_batch
from .schedule import lr_at

COMPONENTS = ("model", "optimizer", "scheduler", "rng", "cursor")


class BlobError(RuntimeError):
    pass


def _torch_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


class BlobStore:
    def __init__(self, root):
        self.root = Path(root) / "blobs"

    def put(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        path = self.root / (sha + ".pt")
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / (".tmp-%s" % uuid.uuid4().hex)
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        return sha

    def get(self, sha: str):
        path = self.root / (sha + ".pt")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise BlobError("blob %s ausente: %s" % (sha[:12], exc)) from exc
        if hashlib.sha256(data).hexdigest() != sha:
            raise BlobError("blob %s com hash divergente" % sha[:12])
        return torch.load(io.BytesIO(data), weights_only=True)

    def gc(self, keep: set) -> int:
        removed = 0
        if self.root.is_dir():
            for p in self.root.iterdir():
                if p.suffix == ".pt" and p.stem not in keep:
                    p.unlink()
                    removed += 1
        return removed


class LMTrainer:
    """train_step / state_dict / load_state_dict / reset / step_count, como o runner espera."""

    def __init__(self, cfg: GPTConfig, stream: np.ndarray, ckpt_dir, *, seed: int = 0, batch_size: int = 16,
                 seq_len: int = 256, lr: float = 3e-4, warmup_steps: int = 100, total_steps: int = 1000,
                 min_lr_ratio: float = 0.1, weight_decay: float = 0.1, betas=(0.9, 0.95), grad_clip: float = 1.0):
        if seq_len > cfg.max_seq_len:
            raise ValueError("seq_len > max_seq_len do modelo")
        self.cfg = cfg
        self.stream = stream
        self.store = BlobStore(ckpt_dir)
        self.seed = seed
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.hp = {"kind": "warmup-cosine", "base_lr": lr, "warmup_steps": warmup_steps,
                   "total_steps": total_steps, "min_ratio": min_lr_ratio}
        self.opt_hp = {"kind": "adamw", "weight_decay": weight_decay, "betas": list(betas), "grad_clip": grad_clip}
        self.last_loss = None
        self.reset()

    # --- estado inicial de cada componente ---
    def _init_model(self):
        torch.manual_seed(self.seed)
        return CausalLM(self.cfg)

    def _init_optimizer(self):
        decay = [p for n, p in self.model.named_parameters() if p.dim() >= 2]
        no_decay = [p for n, p in self.model.named_parameters() if p.dim() < 2]
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.opt_hp["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
            lr=self.hp["base_lr"], betas=tuple(self.opt_hp["betas"]))

    def _init_rng(self):
        g = torch.Generator()
        g.manual_seed(self.seed + 1)
        return g

    def reset(self):
        self.step_count = 0
        self.model = self._init_model()
        self.optimizer = self._init_optimizer()
        self.sched_step = 0
        self.cursor = 0
        self.rng = self._init_rng()
        self.model.train()

    def lr(self) -> float:
        h = self.hp
        return lr_at(self.sched_step, h["base_lr"], h["warmup_steps"], h["total_steps"], h["min_ratio"])

    # --- treino ---
    def train_step(self):
        idx, tgt = make_batch(self.stream, self.seed, self.cursor, self.seq_len, self.batch_size)
        idx, tgt = torch.from_numpy(idx), torch.from_numpy(tgt)
        lr = self.lr()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        # dropout usa o RNG global do torch; trocamos pelo gerador do treinador durante o passo
        saved = torch.get_rng_state()
        torch.set_rng_state(self.rng.get_state())
        try:
            _, loss = self.model(idx, tgt)
            if not torch.isfinite(loss):
                raise FloatingPointError("loss não finita no passo %d" % self.step_count)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.opt_hp["grad_clip"])
            self.optimizer.step()
            self.rng.set_state(torch.get_rng_state())
        finally:
            torch.set_rng_state(saved)
        self.cursor += 1
        self.sched_step += 1
        self.step_count += 1
        self.last_loss = float(loss.detach())
        return {"loss": self.last_loss, "tokens": int(idx.numel()), "lr": lr, "grad_norm": float(gnorm)}

    # --- checkpoint ---
    def _ref(self, kind, obj):
        sha = self.store.put(_torch_bytes(obj))
        return {"blob": sha, "kind": kind}

    def state_dict(self):
        model = self._ref("torch-state-dict", self.model.state_dict())
        model["config"] = self.cfg.to_dict()
        opt = self._ref("torch-adamw", self.optimizer.state_dict())
        opt.update({k: v for k, v in self.opt_hp.items() if k != "kind"})
        rng = self._ref("torch-generator", self.rng.get_state())
        return {"step": self.step_count, "model": model, "optimizer": opt,
                "scheduler": dict(self.hp, last_step=self.sched_step), "rng": rng,
                "cursor": {"kind": "seeded-offsets", "seed": self.seed, "next_batch": self.cursor,
                           "batch_size": self.batch_size, "seq_len": self.seq_len,
                           "stream_tokens": int(len(self.stream))}}

    def load_state_dict(self, state, drop=()):
        """Restaura. `drop` (só testes de mutação) reinicia os componentes listados em vez de restaurá-los."""
        unknown = set(drop) - set(COMPONENTS)
        if unknown:
            raise ValueError("componentes desconhecidos: %s" % sorted(unknown))
        if state["model"]["config"] != self.cfg.to_dict():
            raise ValueError("checkpoint de outra configuração de modelo")
        c = state["cursor"]
        if (c["seed"], c["batch_size"], c["seq_len"], c["stream_tokens"]) != (
                self.seed, self.batch_size, self.seq_len, int(len(self.stream))):
            raise ValueError("checkpoint de outro fluxo de dados/lote")
        self.step_count = state["step"]
        self.model = self._init_model()
        if "model" not in drop:
            self.model.load_state_dict(self.store.get(state["model"]["blob"]))
        self.model.train()
        self.optimizer = self._init_optimizer()
        if "optimizer" not in drop:
            self.optimizer.load_state_dict(self.store.get(state["optimizer"]["blob"]))
        self.sched_step = 0 if "scheduler" in drop else state["scheduler"]["last_step"]
        self.rng = self._init_rng()
        if "rng" not in drop:
            self.rng.set_state(self.store.get(state["rng"]["blob"]))
        self.cursor = 0 if "cursor" in drop else c["next_batch"]

    def referenced_blobs(self, states) -> set:
        return {s[k]["blob"] for s in states for k in ("model", "optimizer", "rng")}
