"""MLP from scratch in NumPy: forward, ReLU, MSE, backward and SGD.

Didactic reference (issue #11). Not a production model; see NOTES.md.
Conventions: float64, batch-first arrays (N, features), loss = mean over all
N*out elements, ReLU'(0) = 0, hidden layers ReLU, output layer linear.
"""
from __future__ import annotations

import numpy as np

DEFAULT_SEED = 3407
_TINY = float(np.finfo(np.float64).tiny)  # smallest positive normal float64


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def relu_grad(z: np.ndarray) -> np.ndarray:
    """Subgradient mask; defined as 0 at z == 0."""
    return (z > 0.0).astype(z.dtype)


def mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    y_pred, y_true = np.asarray(y_pred), np.asarray(y_true)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"shape mismatch: {y_pred.shape} vs {y_true.shape}")
    if y_pred.size == 0:
        raise ValueError("empty batch")
    # Independent of the ambient np.errstate: finiteness is checked explicitly.
    with np.errstate(all="ignore"):
        diff = y_pred - y_true
        if not np.all(np.isfinite(diff)):
            raise ValueError("loss undefined: prediction/target difference is not finite")
        direct = float(np.mean(diff ** 2))
        if np.isfinite(direct) and direct >= _TINY:
            return direct  # nominal path, bit-identical to the plain formula
        # Either the plain sum overflowed although the mean may be representable,
        # or the result is in the subnormal/zero range where squaring each term
        # rounds prematurely (false zero). Rescale by the largest |diff| so every
        # summand is <= 1. A result that still rounds to 0 is legitimate IEEE.
        scale = float(np.max(np.abs(diff)))
        if scale == 0.0:
            return 0.0
        ratio = float(np.mean((diff / scale) ** 2))  # in (0, 1]
        loss = (scale * ratio) * scale
    if not np.isfinite(loss):
        raise ValueError("loss exceeds the float64 range (unsupported magnitude)")
    return float(loss)


def mse_grad(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """dL/dy_pred for L = mean((y_pred - y_true)^2)."""
    return 2.0 * (y_pred - y_true) / y_pred.size


class MLP:
    """Fully connected net; sizes = [in, h1, ..., out]."""

    def __init__(self, sizes, seed: int = DEFAULT_SEED):
        sizes = list(sizes)
        if len(sizes) < 2 or any((not isinstance(s, (int, np.integer))) or s < 1 for s in sizes):
            raise ValueError("sizes must be >= 2 positive integers")
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation (suited to ReLU)
            self.weights.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

    @property
    def params(self):
        """Flat list [W0, b0, W1, b1, ...] of the live arrays."""
        out = []
        for w, b in zip(self.weights, self.biases):
            out += [w, b]
        return out

    def _check_x(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.sizes[0]:
            raise ValueError(f"x must have shape (N, {self.sizes[0]}), got {x.shape}")
        if x.shape[0] == 0:
            raise ValueError("empty batch")
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains NaN/inf")
        return x

    def forward(self, x, return_cache: bool = False):
        x = self._check_x(x)
        a = x
        acts, pres = [x], []
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            pres.append(z)
            a = z if i == last else relu(z)
            acts.append(a)
        if return_cache:
            return a, (acts, pres)
        return a

    __call__ = forward

    def backward(self, cache, y_pred, y_true):
        """Return gradients [dW0, db0, dW1, db1, ...] matching `params`."""
        y_true = np.asarray(y_true, dtype=np.float64)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"shape mismatch: {y_pred.shape} vs {y_true.shape}")
        acts, pres = cache
        grads = [None] * (2 * len(self.weights))
        delta = mse_grad(y_pred, y_true)  # output layer is linear
        for i in range(len(self.weights) - 1, -1, -1):
            grads[2 * i] = acts[i].T @ delta
            grads[2 * i + 1] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.weights[i].T) * relu_grad(pres[i - 1])
        return grads

    def loss_and_grads(self, x, y_true):
        y_true = np.asarray(y_true, dtype=np.float64)
        if not np.all(np.isfinite(y_true)):
            raise ValueError("y contains NaN/inf")
        # Overflow is detected by explicit checks, not by the ambient errstate.
        with np.errstate(all="ignore"):
            y_pred, cache = self.forward(x, return_cache=True)
            loss = mse(y_pred, y_true)  # raises if loss is not a finite float64
            grads = self.backward(cache, y_pred, y_true)
        if not all(np.all(np.isfinite(g)) for g in grads):
            raise ValueError("gradient is not finite (unsupported magnitude)")
        return loss, grads

    def sgd_step(self, grads, lr: float) -> None:
        if not (lr > 0.0 and np.isfinite(lr)):
            raise ValueError("lr must be positive and finite")
        params = self.params
        grads = list(grads)
        if len(grads) != len(params):
            raise ValueError(f"expected {len(params)} gradients, got {len(grads)}")
        updated = []
        # Validate inputs and candidate results first so an invalid call
        # (including overflow of finite inputs) leaves the model untouched.
        for p, g in zip(params, grads):
            g = np.asarray(g, dtype=np.float64)
            if g.shape != p.shape:
                raise ValueError(f"gradient shape {g.shape} != parameter shape {p.shape}")
            if not np.all(np.isfinite(g)):
                raise ValueError("gradient contains NaN/inf")
            # Policy: underflow follows IEEE rounding (subnormal/zero accepted),
            # independent of the ambient errstate; overflow is rejected below.
            with np.errstate(all="ignore"):
                new = p - lr * g
            if not np.all(np.isfinite(new)):
                raise ValueError("SGD update overflows to NaN/inf")
            updated.append(new)
        for p, new in zip(params, updated):
            p[...] = new  # in place: params are the live arrays

    def fit(self, x, y, lr: float, steps: int, batch_size: int | None = None, seed: int = DEFAULT_SEED):
        """Plain SGD; full batch if batch_size is None. Returns loss history per step."""
        x = self._check_x(x)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 2 or y.shape[0] != x.shape[0] or y.shape[1] != self.sizes[-1]:
            raise ValueError(f"y must have shape ({x.shape[0]}, {self.sizes[-1]}), got {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN/inf")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        rng = np.random.default_rng(seed)
        n = x.shape[0]
        history = []
        for _ in range(steps):
            if batch_size is None or batch_size >= n:
                xb, yb = x, y
            else:
                if batch_size < 1:
                    raise ValueError("batch_size must be >= 1")
                idx = rng.choice(n, size=batch_size, replace=False)
                xb, yb = x[idx], y[idx]
            loss, grads = self.loss_and_grads(xb, yb)
            self.sgd_step(grads, lr)
            history.append(loss)
        return history


def numerical_grads(model: MLP, x, y, eps: float = 1e-6):
    """Central finite-difference gradients of the MSE, same layout as backward."""
    if not (eps > 0.0 and np.isfinite(eps)):
        raise ValueError("eps must be positive and finite")
    out = []
    for p in model.params:
        g = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            try:
                p[idx] = old + eps
                lp = mse(model.forward(x), y)
                p[idx] = old - eps
                lm = mse(model.forward(x), y)
            finally:
                p[idx] = old  # always restore, even if the loss raises
            g[idx] = (lp - lm) / (2.0 * eps)
        out.append(g)
    return out
