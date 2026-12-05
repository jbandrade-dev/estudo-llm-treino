"""Treinador sintético determinístico (stdlib) para smoke CPU de checkpoint/resume.

Regressão linear com SGD + momentum, scheduler warmup+cosseno, embaralhamento por época e ruído de
gradiente sorteados pelo mesmo RNG, cursor (época, posição, permutação). Cada componente afeta a
trajetória: perder qualquer um deles no resume muda o resultado, e é isso que os testes de mutação provam.
Não é modelo do projeto e não produz métrica científica.
"""

import math
import random

from .checkpoint import capture_python_rng, restore_python_rng

COMPONENTS = ("model", "optimizer", "scheduler", "rng", "cursor")


class SyntheticTrainer:
    def __init__(self, seed=0, n_points=32, batch_size=4, total_steps=12, base_lr=0.1, momentum=0.9,
                 warmup_steps=2, noise=0.05):
        data_rng = random.Random(seed * 7919 + 1)
        self.xs = [data_rng.uniform(-1.0, 1.0) for _ in range(n_points)]
        self.ys = [3.0 * x - 0.5 + data_rng.gauss(0.0, 0.1) for x in self.xs]
        self.batch_size = batch_size
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.momentum = momentum
        self.warmup_steps = warmup_steps
        self.noise = noise
        self.seed = seed
        self.reset()

    # --- estado inicial de cada componente (usado também pelas mutações dos testes) ---
    def _init_model(self):
        return {"w": 0.0, "b": 0.0}

    def _init_optimizer(self):
        return {"kind": "sgd-momentum", "momentum": self.momentum, "velocity": {"w": 0.0, "b": 0.0}}

    def _init_scheduler(self):
        return {"kind": "warmup-cosine", "base_lr": self.base_lr, "warmup_steps": self.warmup_steps,
                "total_steps": self.total_steps, "last_step": 0}

    def _init_cursor(self):
        return {"epoch": 0, "position": 0, "order": None}

    def reset(self):
        self.step_count = 0
        self.model = self._init_model()
        self.optimizer = self._init_optimizer()
        self.scheduler = self._init_scheduler()
        self.cursor = self._init_cursor()
        self.rng = random.Random(self.seed)

    # --- treino ---
    def lr(self):
        s = self.scheduler
        t = s["last_step"]
        if t < s["warmup_steps"]:
            return s["base_lr"] * (t + 1) / s["warmup_steps"]
        span = max(1, s["total_steps"] - s["warmup_steps"])
        progress = min(1.0, (t - s["warmup_steps"]) / span)
        return s["base_lr"] * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _next_batch(self):
        c = self.cursor
        if c["order"] is None or c["position"] >= len(c["order"]):
            if c["order"] is not None:
                c["epoch"] += 1
            order = list(range(len(self.xs)))
            self.rng.shuffle(order)
            c["order"], c["position"] = order, 0
        idx = c["order"][c["position"]:c["position"] + self.batch_size]
        c["position"] += len(idx)
        return idx

    def train_step(self):
        idx = self._next_batch()
        w, b = self.model["w"], self.model["b"]
        gw = gb = loss = 0.0
        for i in idx:
            err = w * self.xs[i] + b - self.ys[i]
            loss += err * err / len(idx)
            gw += 2.0 * err * self.xs[i] / len(idx)
            gb += 2.0 * err / len(idx)
        gw += self.rng.gauss(0.0, self.noise)
        gb += self.rng.gauss(0.0, self.noise)
        lr = self.lr()
        v = self.optimizer["velocity"]
        v["w"] = self.momentum * v["w"] + gw
        v["b"] = self.momentum * v["b"] + gb
        self.model["w"] = w - lr * v["w"]
        self.model["b"] = b - lr * v["b"]
        self.scheduler["last_step"] += 1
        self.step_count += 1
        return {"loss": loss, "tokens": len(idx)}

    # --- checkpoint ---
    def state_dict(self):
        return {"step": self.step_count, "model": dict(self.model),
                "optimizer": {"kind": self.optimizer["kind"], "momentum": self.optimizer["momentum"],
                              "velocity": dict(self.optimizer["velocity"])},
                "scheduler": dict(self.scheduler), "rng": capture_python_rng(self.rng),
                "cursor": {"epoch": self.cursor["epoch"], "position": self.cursor["position"],
                           "order": None if self.cursor["order"] is None else list(self.cursor["order"])}}

    def load_state_dict(self, state, drop=()):
        """Restaura. `drop` (somente testes de mutação) reinicia componentes listados em vez de restaurá-los."""
        unknown = set(drop) - set(COMPONENTS)
        if unknown:
            raise ValueError("componentes desconhecidos: %s" % sorted(unknown))
        self.step_count = state["step"]
        self.model = self._init_model() if "model" in drop else dict(state["model"])
        if "optimizer" in drop:
            self.optimizer = self._init_optimizer()
        else:
            self.optimizer = {"kind": state["optimizer"]["kind"], "momentum": state["optimizer"]["momentum"],
                              "velocity": dict(state["optimizer"]["velocity"])}
        self.scheduler = self._init_scheduler() if "scheduler" in drop else dict(state["scheduler"])
        self.rng = random.Random(self.seed)
        if "rng" not in drop:
            restore_python_rng(self.rng, state["rng"])
        if "cursor" in drop:
            self.cursor = self._init_cursor()
        else:
            c = state["cursor"]
            self.cursor = {"epoch": c["epoch"], "position": c["position"],
                           "order": None if c["order"] is None else list(c["order"])}
