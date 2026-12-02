"""LPCMCI probe with a latent common cause: dump all PAG edge marks."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from tigramite import data_processing as pp
from tigramite.lpcmci import LPCMCI
from tigramite.independence_tests.parcorr import ParCorr

rng = np.random.default_rng(1)
n = 800
# Observed x0,x1,x2; latent L drives x1 and x2 (unobserved common cause).
L = np.zeros(n)
X = np.zeros((n, 3))
U = rng.standard_normal((n, 3))
L[0] = rng.standard_normal()
for t in range(1, n):
    L[t] = .7 * L[t - 1] + rng.standard_normal()
    X[t, 0] = .6 * X[t - 1, 0] + U[t, 0]
    # x1 and x2 share latent L; x0 -> x1 at lag 1.
    X[t, 1] = .5 * X[t - 1, 1] + .5 * X[t - 1, 0] + .8 * L[t] + U[t, 1]
    X[t, 2] = .5 * X[t - 1, 2] + .8 * L[t] + U[t, 2]

cols = ["x%d" % i for i in range(3)]
lpcmci = LPCMCI(dataframe=pp.DataFrame(X, var_names=cols),
                cond_ind_test=ParCorr(), verbosity=0)
graph = lpcmci.run_lpcmci(tau_min=0, tau_max=1, pc_alpha=.05)["graph"]

allmarks = set()
for i in range(3):
    for j in range(3):
        for tau in range(2):
            if i == j and tau == 0:
                continue
            m = graph[i, j, tau]
            if m != "":
                allmarks.add(str(m))
                print("%s_lag%d %s %s_lag0" % (cols[i], tau, m, cols[j]))
print("distinct marks:", sorted(allmarks))
