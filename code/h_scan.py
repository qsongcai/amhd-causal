"""Scan the oracle harmonic order H on the real-shape arm, fixed innovations.

Shows whether simply adding harmonics clears the high-frequency residual, up to
the Nyquist limit of the shortest period (p=12 allows at most 6 harmonics).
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

rng_e = np.random.RandomState(123)
w = [rng_e.normal(size=n) for _ in range(6)]
E = S.causal_chain(w, n)

seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]
phase = {c: S.chirp_phase(BASE_PERIODS[c], r, q, n) for c in seasonal}
real_term = {c: S.real_shape_value(shape, phase[c] / (2 * np.pi))
             for c in seasonal}


def build():
    out = {}
    for k, col in enumerate(COLS):
        p0 = BASE_PERIODS[col]
        if p0 is None:
            trend = 0.15 if col == "x4" else 0.0
            out[col] = 10 + trend * t + E[k]
        else:
            out[col] = 10 + real_term[col] + E[k]
    return pd.DataFrame(out)


df = build()
for H in (3, 4, 5, 6):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            if H > p0 // 2:
                Hc = p0 // 2  # respect Nyquist for this variable
            else:
                Hc = H
            out.append(S.oracle_resid(y, p0, r, q, Hc))
    M = np.column_stack(out)
    tpr, fdr, shd = metrics(discover(M, COLS, "parcorr"), GT6)
    print(f"H={H}: FDR={fdr:.3f} SHD={shd}")
