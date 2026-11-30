"""Matched control on the GPU: identical causal innovations, different season.

The same Gaussian innovation chain E is used in both datasets. Only the seasonal
term changes: a clean sinusoid versus the real non-sinusoidal shape. Each is
removed by its matching oracle. If the real-shape arm keeps false edges, they
must come from the season and its removal, not from the causal machinery.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from stress_dgp import GT6, BASE_PERIODS, COLS
from methods import discover, metrics
from adaptive_chirp import _detrend
import semi_synthetic as S

n, r, q = 1000, 0.5, 2.0
t = np.arange(n)
comp = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "real_components.npz"))
shape = comp["shape14"]

# identical, deterministic innovation chain for both arms
rng_e = np.random.RandomState(123)
w = [rng_e.normal(size=n) for _ in range(6)]
E = S.causal_chain(w, n)

seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]
phase = {c: S.chirp_phase(BASE_PERIODS[c], r, q, n) for c in seasonal}
sin_term = {c: np.sin(phase[c]) for c in seasonal}
real_term = {c: S.real_shape_value(shape, phase[c] / (2 * np.pi))
             for c in seasonal}


def build(term):
    out = {}
    for k, col in enumerate(COLS):
        p0 = BASE_PERIODS[col]
        if p0 is None:
            trend = 0.15 if col == "x4" else 0.0
            out[col] = 10 + trend * t + E[k]
        else:
            out[col] = 10 + term[col] + E[k]
    return pd.DataFrame(out)


def oracle_arm(df, n_harm):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.oracle_resid(y, p0, r, q, n_harm))
    return np.column_stack(out)


gt = set(GT6)
for name, term, H in [("sin arm", sin_term, 1),
                      ("real arm", real_term, 3)]:
    df = build(term)
    M = oracle_arm(df, H)
    edges = discover(M, COLS, "parcorr")
    tpr, fdr, shd = metrics(edges, GT6)
    print(f"=== {name}: FDR={fdr:.3f} SHD={shd} edges={len(edges)} ===")
    for edge in sorted(edges):
        print("  ", "TP" if edge in gt else "FP", edge)
    print()
