"""Compare oracle residual structure: original Gaussian DGP vs semi-synthetic
with a Gaussian control pool. Full correlation matrices and variances reveal
any structural difference that could drive PCMCI false edges.
"""

import numpy as np

import semi_synthetic as S
from adaptive_chirp import _detrend
from nonlinear_drift_check import make_data, nonlinear_oracle_resid
from stress_dgp import BASE_PERIODS, COLS

n, r, q, seed = 1000, 0.5, 2.0, 45

# 1. original DGP oracle (single harmonic, matching its sin season)
rng = np.random.RandomState(seed)
data = make_data(n, r, q, rng)
t = np.arange(n)
orig = []
for col in COLS:
    y = np.asarray(data[col], float)
    p0 = BASE_PERIODS[col]
    if p0 is None:
        orig.append(_detrend(y)[1])
    else:
        inst = p0 * (1 + r * (t / n) ** q)
        phase = 2 * np.pi * np.cumsum(1.0 / inst)
        orig.append(nonlinear_oracle_resid(y, phase, n))
orig = np.column_stack(orig)

# 2. semi-synthetic with Gaussian pool, multi-harmonic oracle
shape14, _ = S.load_real(14)
gauss = np.random.RandomState(1).normal(size=7304)
sdf = S.make_semi(n, shape14, gauss, seed, r, q)
semi = []
for col in COLS:
    y = sdf[col].to_numpy(float)
    p0 = BASE_PERIODS[col]
    if p0 is None:
        semi.append(_detrend(y)[1])
    else:
        semi.append(S.oracle_resid(y, p0, r, q, 3))
semi = np.column_stack(semi)

for name, M in [("original DGP", orig), ("semi Gaussian", semi)]:
    print(f"--- {name} ---")
    print("variances:", np.round(M.var(axis=0), 3))
    C = np.round(np.corrcoef(M.T), 2)
    print("correlation matrix:")
    print(C)
    print()
