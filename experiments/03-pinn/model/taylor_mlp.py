"""NumPy Taylor-mode forward pass of a 1-D tanh MLP (issue #14, 03B).

Computes the network output and its exact derivatives d^k/dxi^k for k = 0..4
by propagating Taylor coefficients layer by layer (Faa di Bruno for tanh).
No torch here: CI has no torch, so this module is what replays stored
weights and recomputes every reported metric. Training uses torch nested
autograd, which is an independent derivative implementation; the two are
cross-checked in the tests.

Network layout (all float64):
    s = 2*xi - 1                       (fixed input normalisation, xi in [0, 1])
    h_1 = tanh(W_1 s + b_1)
    h_k = tanh(W_k h_{k-1} + b_k)      (k = 2..n_hidden)
    N   = W_out h_last + b_out         (scalar)

Parameters are a list of (W, b) pairs with W of shape (fan_out, fan_in),
matching torch.nn.Linear.weight, and b of shape (fan_out,).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

MAX_ORDER = 4
# d s / d xi for the fixed input normalisation s = 2 xi - 1.
INPUT_SCALE = 2.0
INPUT_SHIFT = -1.0

Params = Sequence[tuple[np.ndarray, np.ndarray]]


def as_params(raw: Sequence[Sequence[Sequence]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert JSON-style [[W, b], ...] into validated float64 (W, b) pairs."""
    params: list[tuple[np.ndarray, np.ndarray]] = []
    fan_in = 1
    for idx, layer in enumerate(raw):
        if len(layer) != 2:
            raise ValueError(f"layer {idx}: expected [W, b].")
        w = np.asarray(layer[0], dtype=np.float64)
        b = np.asarray(layer[1], dtype=np.float64)
        if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0] or w.shape[1] != fan_in:
            raise ValueError(f"layer {idx}: bad shapes W{w.shape} b{b.shape} (fan_in {fan_in}).")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError(f"layer {idx}: non-finite parameter.")
        params.append((w, b))
        fan_in = w.shape[0]
    if not params or params[-1][0].shape[0] != 1:
        raise ValueError("network must end in a single output unit.")
    if len(params) < 2:
        raise ValueError("network needs at least one hidden tanh layer.")
    return params


def _tanh_derivatives(z: np.ndarray) -> tuple[np.ndarray, ...]:
    """tanh and its first four derivatives with respect to z."""
    t = np.tanh(z)
    f1 = 1.0 - t * t
    f2 = -2.0 * t * f1
    f3 = -2.0 * (f1 * f1 + t * f2)
    f4 = -2.0 * (3.0 * f1 * f2 + t * f3)
    return t, f1, f2, f3, f4


def _tanh_taylor(z: list[np.ndarray]) -> list[np.ndarray]:
    """Derivatives (orders 0..4) of tanh(z(xi)) given those of z (Faa di Bruno)."""
    z0, z1, z2, z3, z4 = z
    t, f1, f2, f3, f4 = _tanh_derivatives(z0)
    y1 = f1 * z1
    y2 = f2 * z1**2 + f1 * z2
    y3 = f3 * z1**3 + 3.0 * f2 * z1 * z2 + f1 * z3
    y4 = (
        f4 * z1**4
        + 6.0 * f3 * z1**2 * z2
        + f2 * (3.0 * z2**2 + 4.0 * z1 * z3)
        + f1 * z4
    )
    return [t, y1, y2, y3, y4]


def forward_derivatives(params: Params, xi: Sequence[float] | np.ndarray) -> tuple[np.ndarray, ...]:
    """Return (N, N', N'', N''', N'''') at xi, each of shape (len(xi),).

    Derivatives are with respect to xi (the input normalisation is applied
    inside). Exact up to float64 rounding; no finite differences.
    """
    x = np.asarray(xi, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("xi must not be empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError("xi must be finite.")
    s = INPUT_SCALE * x + INPUT_SHIFT
    # Taylor coefficients of the input as rows (batch, features=1).
    h = [s[:, None], np.full((x.size, 1), INPUT_SCALE), *(np.zeros((x.size, 1)),) * 3]
    for layer_idx, (w, b) in enumerate(params):
        z = [h[0] @ w.T + b] + [hk @ w.T for hk in h[1:]]
        if layer_idx < len(params) - 1:
            h = _tanh_taylor(z)
        else:
            h = z
    return tuple(hk[:, 0] for hk in h)


def hard_bc_lift(
    n_left: float, n_right: float, n2_left: float, n2_right: float
) -> tuple[float, float, float, float]:
    """Coefficients (a, b, c, d) of p(xi) = a + b xi + c xi^2 + d xi^3 with
    p(0) = N(0), p(1) = N(1), p''(0) = N''(0), p''(1) = N''(1).

    v = N - p then satisfies v(0) = v(1) = v''(0) = v''(1) = 0 exactly (up to
    rounding) and v'''' = N'''' because p is cubic: the strong imposition of
    the simply supported boundary conditions does not touch the residual.
    """
    a = n_left
    c = 0.5 * n2_left
    d = (n2_right - n2_left) / 6.0
    b = n_right - a - c - d
    return a, b, c, d


def model_derivatives(
    params: Params, xi: Sequence[float] | np.ndarray, *, hard_bc: bool
) -> tuple[np.ndarray, ...]:
    """Derivatives (orders 0..4) of the model output v(xi).

    With hard_bc the cubic lift is subtracted, so v satisfies the four
    boundary conditions by construction.
    """
    out = forward_derivatives(params, xi)
    if not hard_bc:
        return out
    ends = forward_derivatives(params, [0.0, 1.0])
    a, b, c, d = hard_bc_lift(ends[0][0], ends[0][1], ends[2][0], ends[2][1])
    x = np.asarray(xi, dtype=np.float64).reshape(-1)
    p = [
        a + x * (b + x * (c + x * d)),
        b + x * (2.0 * c + 3.0 * d * x),
        2.0 * c + 6.0 * d * x,
        np.full_like(x, 6.0 * d),
        np.zeros_like(x),
    ]
    return tuple(o - pk for o, pk in zip(out, p))
