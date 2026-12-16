"""PyTorch training of the 03B PINN variants and the supervised baseline (#14).

CPU only, float64, single thread, deterministic seeds. Derivatives for the
physics loss come from nested torch.autograd (independent of the NumPy
Taylor-mode code in taylor_mlp.py, which recomputes every reported number).

Variants (see problem.VARIANTS):
    pinn_penalty    loss = mean(r^2) + LAMBDA_BC * mean(bc^2), r = (5/384) v'''' - 1
    pinn_hard_bc    v = N - p(N) with the cubic lift; loss = mean(r^2)
    supervised_mlp  loss = mean((v - v_ref)^2) on the collocation points only
All three use the same collocation points, architecture and optimiser budget.
No evaluation-grid point is ever used for training or selection.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from .problem import HARD_BC_VARIANTS, V_CURVATURE_PEAK, W_HAT_PEAK, target_v
from .taylor_mlp import INPUT_SCALE, INPUT_SHIFT

torch.set_default_dtype(torch.float64)

LAMBDA_BC = 1.0


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple[int, ...] = (32, 32)
    adam_steps: int = 3000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 500
    lbfgs_lr: float = 1.0
    lbfgs_history: int = 50
    lambda_bc: float = LAMBDA_BC

    def as_dict(self) -> dict:
        return {
            "hidden": list(self.hidden),
            "adam_steps": self.adam_steps,
            "adam_lr": self.adam_lr,
            "lbfgs_steps": self.lbfgs_steps,
            "lbfgs_lr": self.lbfgs_lr,
            "lbfgs_history": self.lbfgs_history,
            "lbfgs_line_search": "strong_wolfe",
            "lambda_bc": self.lambda_bc,
            "init": "torch.nn.Linear default (Kaiming-uniform), float64",
        }


class TanhMLP(torch.nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        sizes = (1, *hidden, 1)
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])
        )

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        h = INPUT_SCALE * xi + INPUT_SHIFT
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        return self.layers[-1](h)

    def export(self) -> list[list]:
        return [
            [layer.weight.detach().cpu().numpy().tolist(), layer.bias.detach().cpu().numpy().tolist()]
            for layer in self.layers
        ]


def _derivs(fn, xi: torch.Tensor, order: int) -> list[torch.Tensor]:
    """[f, f', ..., f^(order)] via nested autograd (create_graph for training)."""
    out = [fn(xi)]
    for _ in range(order):
        (g,) = torch.autograd.grad(out[-1].sum(), xi, create_graph=True)
        out.append(g)
    return out


def model_outputs(net: TanhMLP, xi: torch.Tensor, *, hard_bc: bool, order: int) -> list[torch.Tensor]:
    xi = xi.detach().clone().requires_grad_(True)
    d = _derivs(net, xi, order)
    if not hard_bc:
        return d
    ends = torch.tensor([[0.0], [1.0]]).requires_grad_(True)
    e = _derivs(net, ends, 2)
    n0, n1, m0, m1 = e[0][0, 0], e[0][1, 0], e[2][0, 0], e[2][1, 0]
    a = n0
    c = 0.5 * m0
    dd = (m1 - m0) / 6.0
    b = n1 - a - c - dd
    x = xi
    p = [a + x * (b + x * (c + x * dd)), b + x * (2 * c + 3 * dd * x), 2 * c + 6 * dd * x]
    p += [6 * dd * torch.ones_like(x), torch.zeros_like(x)]
    return [dk - pk for dk, pk in zip(d, p[: order + 1])]


def loss_terms(net: TanhMLP, variant: str, xi_col: torch.Tensor, v_ref: torch.Tensor, cfg: TrainConfig):
    hard = variant in HARD_BC_VARIANTS
    if variant == "supervised_mlp":
        v = net(xi_col)
        data = torch.mean((v - v_ref) ** 2)
        return data, {"data": data}
    d = model_outputs(net, xi_col, hard_bc=hard, order=4)
    r = W_HAT_PEAK * d[4] - 1.0
    res = torch.mean(r**2)
    if hard:
        return res, {"residual": res}
    ends = model_outputs(net, torch.tensor([[0.0], [1.0]]), hard_bc=False, order=2)
    bc_vec = torch.cat([ends[0][:, 0], ends[2][:, 0] / V_CURVATURE_PEAK])
    bc = torch.mean(bc_vec**2)
    return res + cfg.lambda_bc * bc, {"residual": res, "bc": bc}


@dataclass
class TrainResult:
    variant: str
    seed: int
    params: list
    train_seconds: float
    final_loss: float
    history: list = field(default_factory=list)
    lbfgs_iterations: int = 0


def train(variant: str, seed: int, xi_col: np.ndarray, cfg: TrainConfig) -> TrainResult:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = TanhMLP(cfg.hidden)
    xi_t = torch.tensor(xi_col.reshape(-1, 1))
    v_ref = torch.tensor(target_v(xi_col).reshape(-1, 1))
    history: list[dict] = []

    def log(stage: str, step: int, total: torch.Tensor, parts: dict) -> None:
        history.append(
            {"stage": stage, "step": step, "loss": float(total.detach())}
            | {k: float(v.detach()) for k, v in parts.items()}
        )

    t0 = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.adam_lr)
    for step in range(cfg.adam_steps):
        opt.zero_grad()
        total, parts = loss_terms(net, variant, xi_t, v_ref, cfg)
        total.backward()
        opt.step()
        if step % 500 == 0:
            log("adam", step, total, parts)

    if cfg.lbfgs_steps < 1:
        total, parts = loss_terms(net, variant, xi_t, v_ref, cfg)
        log("final", cfg.adam_steps, total, parts)
        return TrainResult(variant=variant, seed=seed, params=net.export(),
                           train_seconds=time.perf_counter() - t0, final_loss=float(total.detach()),
                           history=history, lbfgs_iterations=0)

    lbfgs = torch.optim.LBFGS(
        net.parameters(),
        lr=cfg.lbfgs_lr,
        max_iter=cfg.lbfgs_steps,
        history_size=cfg.lbfgs_history,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-14,
        tolerance_change=1e-16,
    )

    def closure():
        lbfgs.zero_grad()
        total, _ = loss_terms(net, variant, xi_t, v_ref, cfg)
        total.backward()
        return total

    lbfgs.step(closure)
    iters = int(lbfgs.state[lbfgs._params[0]].get("n_iter", 0))
    total, parts = loss_terms(net, variant, xi_t, v_ref, cfg)
    log("final", cfg.adam_steps + iters, total, parts)
    seconds = time.perf_counter() - t0
    return TrainResult(
        variant=variant,
        seed=seed,
        params=net.export(),
        train_seconds=seconds,
        final_loss=float(total.detach()),
        history=history,
        lbfgs_iterations=iters,
    )


def _latency_us(fn, n_points: int, repeats: int = 200) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / (repeats * n_points) * 1e6


def train_variant(variant: str, *, seed: int, max_steps: int | None = None,
                  cfg: TrainConfig | None = None) -> dict:
    """Train one variant on the #13 default collocation grid and return its
    report run dict (report_check contract). max_steps caps the Adam steps and
    the L-BFGS iterations (for smoke tests); None uses the full TrainConfig."""
    from .report_check import primary_grid_config, run_entry, _grid_bundle
    from .taylor_mlp import as_params, model_derivatives

    cfg = cfg or TrainConfig()
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        # Total budget: Adam steps + L-BFGS iterations <= max_steps.
        lbfgs = min(cfg.lbfgs_steps, max_steps // 2)
        adam = min(cfg.adam_steps, max_steps - lbfgs)
        cfg = TrainConfig(**{**cfg.__dict__, "adam_steps": adam, "lbfgs_steps": lbfgs})
    g = _grid_bundle(primary_grid_config())
    xi_col = np.asarray(g.collocation_xi, dtype=np.float64)
    res = train(variant, seed, xi_col, cfg)
    final = res.history[-1]
    losses = {k: final[k] for k in ("residual", "bc", "data") if k in final}
    params = as_params(res.params)
    hard = variant in HARD_BC_VARIANTS
    eval_xi = list(g.evaluation_xi)
    extra = {
        "torch_history": res.history,
        "torch_final_loss": res.final_loss,
        "lbfgs_iterations": res.lbfgs_iterations,
        "inference_us_per_point": _latency_us(
            lambda: model_derivatives(params, eval_xi, hard_bc=hard), len(eval_xi)
        ),
        "config": cfg.as_dict(),
    }
    return run_entry(variant, seed, res.params, losses=losses,
                     steps=cfg.adam_steps + res.lbfgs_iterations,
                     elapsed_s=res.train_seconds, extra=extra)
