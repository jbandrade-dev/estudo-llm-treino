"""PyTorch MLP for the span-width task (issue #12, 02B). CPU only, float64.

Architecture as in the roadmap: `depth` hidden layers of `hidden` units with
ReLU and a linear output (default 2 x 64; the grid compares 16/32/64).
Training: full-batch Adam on the MSE of the (optionally normalised) target,
cosine learning-rate decay, fixed number of steps, wall-clock ceiling.
No GPU is ever requested.
"""
from __future__ import annotations

import os

# CPU-first (docs/COMPUTE_BUDGET.md): hide accelerators before torch loads.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

if not hasattr(torch, "nn"):  # a bare namespace package (e.g. this directory) is not torch
    raise ImportError("the real torch package is not installed")

from mlp_common import FEATURES, Normalizer  # noqa: E402

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def set_determinism(seed: int, threads: int = 1) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def build_mlp(hidden: int, depth: int = 2, n_in: int = len(FEATURES), seed: int = 3407) -> torch.nn.Sequential:
    if not (isinstance(hidden, int) and hidden >= 1 and isinstance(depth, int) and depth >= 1):
        raise ValueError("hidden and depth must be positive integers")
    torch.manual_seed(seed)
    layers: list[torch.nn.Module] = []
    width = n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(width, hidden, dtype=DTYPE, device=DEVICE), torch.nn.ReLU()]
        width = hidden
    layers.append(torch.nn.Linear(width, 1, dtype=DTYPE, device=DEVICE))
    return torch.nn.Sequential(*layers)


def linear_layers(model: torch.nn.Sequential) -> list[torch.nn.Linear]:
    return [m for m in model if isinstance(m, torch.nn.Linear)]


def export_layers(model: torch.nn.Sequential) -> list[dict]:
    """Weights as plain lists, torch.nn.Linear layout (out, in); exact float64 repr."""
    return [{"weight": m.weight.detach().cpu().numpy().tolist(),
             "bias": m.bias.detach().cpu().numpy().tolist()} for m in linear_layers(model)]


def load_numpy_mlp_weights(model: torch.nn.Sequential, weights, biases) -> None:
    """Copy weights from the #11 NumPy MLP (layout (in, out)) for parity checks."""
    lins = linear_layers(model)
    if len(lins) != len(weights):
        raise ValueError("layer count mismatch")
    with torch.no_grad():
        for lin, w, b in zip(lins, weights, biases):
            lin.weight.copy_(torch.as_tensor(np.asarray(w).T, dtype=DTYPE))
            lin.bias.copy_(torch.as_tensor(np.asarray(b), dtype=DTYPE))


def predict_mm(model, normalizer: Normalizer, x) -> np.ndarray:
    xt = torch.as_tensor(normalizer.x(x), dtype=DTYPE, device=DEVICE)
    with torch.inference_mode():
        out = model(xt).cpu().numpy()
    return normalizer.y_inv(out)


def train(model, normalizer: Normalizer, x_train, y_train, *, steps: int, lr: float,
          max_seconds: float) -> dict:
    """Full-batch Adam with cosine decay to lr*1e-3. Only train data enters here."""
    if steps < 1 or not (lr > 0) or not (max_seconds > 0):
        raise ValueError("steps >= 1, lr > 0 and max_seconds > 0 are required")
    x = torch.as_tensor(normalizer.x(x_train), dtype=DTYPE, device=DEVICE)
    y = torch.as_tensor(normalizer.y(y_train), dtype=DTYPE, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)
    t0 = time.perf_counter()
    loss_v = float("nan")
    first = None
    done = 0
    stopped = "steps"
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        loss_v = float(loss.detach())
        if first is None:
            first = loss_v
        if not np.isfinite(loss_v):
            stopped = "non_finite_loss"
            break
        loss.backward()
        opt.step()
        sched.step()
        done = step + 1
        if done % 250 == 0 and time.perf_counter() - t0 > max_seconds:
            stopped = "max_seconds"
            break
    model.eval()
    with torch.no_grad():
        final = float(torch.mean((model(x) - y) ** 2))
    return {"steps_done": done, "stopped_by": stopped, "seconds": time.perf_counter() - t0,
            "first_loss": first, "final_loss": final if np.isfinite(final) else None}


def latency(fn, reps: int = 2000, warmup: int = 200) -> dict:
    """Wall-clock per call in microseconds (median and p95). Machine-dependent diagnostic."""
    for _ in range(warmup):
        fn()
    ts = np.empty(reps)
    for i in range(reps):
        t = time.perf_counter_ns()
        fn()
        ts[i] = time.perf_counter_ns() - t
    ts /= 1000.0
    return {"reps": reps, "median_us": float(np.median(ts)), "p95_us": float(np.percentile(ts, 95))}


def model_latency(model, normalizer: Normalizer, x_one) -> dict:
    xt = torch.as_tensor(normalizer.x(x_one), dtype=DTYPE, device=DEVICE)

    def call():
        with torch.inference_mode():
            return float(model(xt)[0, 0]) * normalizer.y_std + normalizer.y_mean

    return latency(call)


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
