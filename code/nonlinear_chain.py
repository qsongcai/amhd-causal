"""Nonlinear causal chains for package 5.

The directed edge structure stays identical to GT6 so the ground-truth graph is
unchanged; only the functional form of each transmission is replaced by a
nonlinear mechanism. This isolates the conditional-independence test (ParCorr
versus CMIknn) without changing the graph the methods must recover.

Each nonlinear output is variance controlled (bounded tanh or a standardized
quadratic term) so the chain does not explode across its six nodes.
"""
from __future__ import annotations

import numpy as np


def _std(x):
    s = x.std()
    return x / s if s > 0 else x


def nonlinear_causal_chain(w, n, kind="mix"):
    """Six-node chain with the same parent-child structure as GT6.

    kind:
      * "mix"  : tanh saturation, a centered quadratic (zero linear dependence),
                 a ReLU threshold, and an AR feedback, one mechanism per edge.
      * "tanh" : every edge uses bounded tanh saturation (mild nonlinearity).
    """
    e1 = w[0].copy()
    e2 = np.zeros(n)
    e3 = np.zeros(n)
    e4 = np.zeros(n)
    e5 = np.zeros(n)
    e6 = np.zeros(n)

    if kind == "tanh":
        for t in range(1, n):
            e2[t] = 0.8 * np.tanh(1.3 * e1[t - 1]) + 0.1 * w[1][t]
        for t in range(2, n):
            e3[t] = 0.8 * np.tanh(1.3 * e2[t - 2]) + 0.1 * w[2][t]
        for t in range(1, n):
            e4[t] = (0.55 * np.tanh(1.3 * e3[t - 1])
                     + 0.5 * e4[t - 1] + 0.1 * w[3][t])
        for t in range(1, n):
            e5[t] = 0.8 * np.tanh(1.3 * e4[t]) + 0.1 * w[4][t]
        for t in range(2, n):
            e6[t] = 0.8 * np.tanh(1.3 * e5[t - 1]) + 0.1 * w[5][t]
        return [e1, e2, e3, e4, e5, e6]

    if kind != "mix":
        raise ValueError(f"unknown kind {kind}")

    # Edge 1->2 (lag1): bounded tanh saturation.
    for t in range(1, n):
        e2[t] = 0.8 * np.tanh(1.5 * e1[t - 1]) + 0.1 * w[1][t]
    # Edge 2->3 (lag2): centered quadratic, zero linear dependence on the parent.
    for t in range(2, n):
        q = e2[t - 2] ** 2
        q = _std(q - q.mean())
        e3[t] = 0.8 * q + 0.1 * w[2][t]
    # Edge 3->4 (lag1) with AR feedback: tanh plus persistence.
    for t in range(1, n):
        e4[t] = (0.55 * np.tanh(1.5 * e3[t - 1])
                 + 0.5 * e4[t - 1] + 0.1 * w[3][t])
    # Edge 4->5 (lag0): ReLU threshold (one-sided nonlinearity).
    for t in range(1, n):
        r = np.maximum(e4[t], 0.0)
        e5[t] = 0.9 * _std(r) + 0.1 * w[4][t]
    # Edge 5->6 (lag1): bounded tanh.
    for t in range(2, n):
        e6[t] = 0.8 * np.tanh(1.5 * e5[t - 1]) + 0.1 * w[5][t]
    return [e1, e2, e3, e4, e5, e6]


def linear_dependence_demo(n=2000, seed=0):
    """Report parent-child linear correlations to confirm ParCorr loses power."""
    rng = np.random.RandomState(seed)
    w = [rng.normal(0, 1, n) for _ in range(6)]
    chain = nonlinear_causal_chain(w, n, "mix")
    pairs = [("e1_lag1", "e2", chain[0][:-1], chain[1][1:]),
             ("e2_lag2", "e3", chain[1][:-2], chain[2][2:]),
             ("e3_lag1", "e4", chain[2][:-1], chain[3][1:]),
             ("e4_lag0", "e5", chain[3][1:], chain[4][1:]),
             ("e5_lag1", "e6", chain[4][:-1], chain[5][1:])]
    for name, child, x, y in pairs:
        c = np.corrcoef(x, y)[0, 1]
        print(f"{name} -> {child}: linear corr={c:+.3f}")
    return chain


if __name__ == "__main__":
    linear_dependence_demo()
