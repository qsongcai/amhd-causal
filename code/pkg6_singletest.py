"""Measure the single ParCorr test cost on the pathological unit as the number
of conditioning variables grows, to explain why the p=0 skeleton is slow.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

from adaptive_chirp import _detrend
from scale_dgp import make_scale_data

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N = 1000

d, n_latent, seed, client = 20, 2, 49, "200"
shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=.5, q=2.,
                               n_latent=n_latent)
cols = list(df.columns)
mat = np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])

pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
              cond_ind_test=ParCorr(), verbosity=0)
parents = pcmci.run_pc_stable(tau_min=1, tau_max=2, pc_alpha=.05)

# Pick a fixed target pair and grow the conditioning set from node 0's parents.
X, Y = [(0, 0)], [(1, 0)]
pool0 = parents[1]
print("available lagged parents for node 1:", len(pool0))
for nz in (0, 5, 10, 15, 20):
    if nz > len(pool0):
        break
    Z = pool0[:nz]
    ts = []
    for rep in range(3):
        t0 = time.time()
        val, pval = pcmci.cond_ind_test.run_test(X=X, Y=Y, Z=list(Z),
                                                 tau_max=2)
        ts.append(time.time() - t0)
    print(f"n_cond={nz:2d}: mean={np.mean(ts):.3f}s runs={np.round(ts,3)} "
          f"val={val:.3f} p={pval:.3f}")
