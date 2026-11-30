"""Edge-level inspection on the GPU: compare PCMCI+ edges from the original
DGP oracle and the semi-synthetic (Gaussian pool) oracle. Every edge is labeled
TP/FP so the false-edge pattern is visible and traceable to variable pairs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from stress_dgp import GT6, BASE_PERIODS, COLS
from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_drift_check import make_data, nonlinear_oracle_resid
import semi_synthetic as S

n, r, q, seed = 1000, 0.5, 2.0, 45
t = np.arange(n)

# original DGP oracle
rng = np.random.RandomState(seed)
d0 = make_data(n, r, q, rng)
o0 = []
for col in COLS:
    y = np.asarray(d0[col], float)
    p0 = BASE_PERIODS[col]
    if p0 is None:
        o0.append(_detrend(y)[1])
    else:
        inst = p0 * (1 + r * (t / n) ** q)
        ph = 2 * np.pi * np.cumsum(1 / inst)
        o0.append(nonlinear_oracle_resid(y, ph, n))
o0 = np.column_stack(o0)

# semi-synthetic Gaussian oracle
comp = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "real_components.npz"))
gauss = np.random.RandomState(2026).normal(size=7304)
ds = S.make_semi(n, comp["shape14"], gauss, seed, r, q)
os_ = []
for col in COLS:
    y = ds[col].to_numpy(float)
    p0 = BASE_PERIODS[col]
    if p0 is None:
        os_.append(_detrend(y)[1])
    else:
        os_.append(S.oracle_resid(y, p0, r, q, 3))
os_ = np.column_stack(os_)

gt = set(GT6)
for name, M in [("original", o0), ("semi_gauss", os_)]:
    edges = discover(M, COLS, "parcorr")
    tpr, fdr, shd = metrics(edges, GT6)
    print(f"=== {name}: shape={M.shape} nan={np.isnan(M).sum()} "
          f"FDR={fdr:.3f} SHD={shd} edges={len(edges)} ===")
    print("stds:", np.round(M.std(axis=0), 3))
    for edge in sorted(edges):
        print("  ", "TP" if edge in gt else "FP", edge)
    print()
