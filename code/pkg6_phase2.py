"""Real-time instrumentation of run_pcmciplus on the pathological unit. Prints
the cumulative number of independence tests every 200 calls with a timestamp,
so the slow phase and call rate are visible without waiting for completion.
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
orig = pcmci.cond_ind_test.run_test
state = {"n": 0, "t0": time.time()}


def wrapped(*a, **k):
    r = orig(*a, **k)
    state["n"] += 1
    if state["n"] % 200 == 0:
        el = time.time() - state["t0"]
        print(f"calls={state['n']:6d} elapsed={el:7.1f}s "
              f"rate={state['n']/el:.1f}/s", flush=True)
    return r


pcmci.cond_ind_test.run_test = wrapped
print("starting run_pcmciplus max_conds_dim=0", flush=True)
res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=.05,
                          max_conds_dim=0)
print("DONE total calls=%d graph_entries=%d" %
      (state["n"], int((res["graph"] != "").sum())), flush=True)
