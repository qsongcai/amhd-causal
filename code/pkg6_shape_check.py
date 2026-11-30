"""Compare detrend vs shape-oracle on the pathological unit (d=20, n_latent=2,
client=200, seed=49) to see whether removing the true season lets the skeleton
sparsify. Only the p=2 skeleton is run, so it finishes quickly.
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
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N, R, Q = 1000, 0.5, 2.0

d, n_latent, seed, client = 20, 2, 49, "200"
shape_t, pool = ELEC["shape200"], ELEC["innov200"]
df, gt, meta = make_scale_data(d, N, shape_t, pool, seed=seed, r=R, q=Q,
                               n_latent=n_latent)
cols = list(df.columns)

detrend = np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])
shape_rows = []
for j, col in enumerate(cols):
    y = df[col].to_numpy(float)
    if j in meta["periods"]:
        p0 = meta["periods"][j]
        u = chirp_phase(p0, R, Q, N) / (2 * np.pi)
        true_season = S.real_shape_value(shape_t, u)
        shape_rows.append(_detrend(y - true_season)[1])
    else:
        shape_rows.append(_detrend(y)[1])
shape_mat = np.column_stack(shape_rows)

for name, mat in (("detrend", detrend), ("shape_oracle", shape_mat)):
    pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
                  cond_ind_test=ParCorr(), verbosity=0)
    lp = pcmci.run_pc_stable(tau_min=1, tau_max=2, pc_alpha=.05)
    g0 = np.ones((d, d, 3), dtype="<U3")
    g0[:, :, 0] = "o-o"
    g0[:, :, 1:] = "-->"
    g0[range(d), range(d), 0] = ""
    t0 = time.time()
    sk = pcmci._pcalg_skeleton(
        initial_graph=g0, lagged_parents=lp, mode="contemp_conds",
        pc_alpha=.05, tau_min=0, tau_max=2, max_conds_dim=2,
        max_combinations=np.inf, max_conds_py=None, max_conds_px=None,
        max_conds_px_lagged=None)
    n = int((sk["graph"] != "").sum())
    print(f"{name:13s}: p=2 skeleton non-empty edges={n} "
          f"({time.time()-t0:.1f}s)")
