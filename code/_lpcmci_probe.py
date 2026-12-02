"""Probe LPCMCI output: dump PAG edge marks on a d=12 latent=2 unit."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from tigramite import data_processing as pp
from tigramite.lpcmci import LPCMCI
from tigramite.independence_tests.parcorr import ParCorr

from scale_dgp import make_scale_data

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()

d, n, n_latent, seed = 12, 1000, 2, 45
shape, pool = ELEC["shape100"], ELEC["innov100"]
df, gt, meta = make_scale_data(d, n, shape, pool, seed=seed, r=.5, q=2.0,
                               n_latent=n_latent)
cols = list(df.columns)
data = df.to_numpy()

lpcmci = LPCMCI(dataframe=pp.DataFrame(data, var_names=cols),
                cond_ind_test=ParCorr(), verbosity=0)
results = lpcmci.run_lpcmci(tau_min=0, tau_max=2, pc_alpha=.05)
graph = results["graph"]
print("graph shape:", graph.shape)

marks = {}
for i in range(d):
    for j in range(d):
        for tau in range(3):
            if i == j and tau == 0:
                continue
            m = graph[i, j, tau]
            if m != "":
                marks.setdefault(m, 0)
                marks[m] += 1
print("edge marks histogram:", marks)
print("n GT edges:", len(gt))
# Show a few concrete edges.
shown = 0
for i in range(d):
    for j in range(d):
        for tau in range(3):
            if i == j and tau == 0:
                continue
            if graph[i, j, tau] != "" and shown < 12:
                print("%s_lag%d %s %s_lag0" % (cols[i], tau, graph[i, j, tau], cols[j]))
                shown += 1
