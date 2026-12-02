"""Minimal LPCMCI probe: dump PAG edge marks on a small d=4 chain."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from tigramite import data_processing as pp
from tigramite.lpcmci import LPCMCI
from tigramite.independence_tests.parcorr import ParCorr

rng = np.random.default_rng(0)
n = 600
d = 4
X = np.zeros((n, d))
U = rng.standard_normal((n, d))
# Chain x0 -> x1 -> x2 -> x3 at lag 1, plus contemporaneous x0 -> x1.
for t in range(1, n):
    X[t, 0] = U[t, 0]
    X[t, 1] = .6 * X[t - 1, 1] + .5 * X[t - 1, 0] + .4 * X[t, 0] + U[t, 1]
    X[t, 2] = .6 * X[t - 1, 2] + .5 * X[t - 1, 1] + U[t, 2]
    X[t, 3] = .6 * X[t - 1, 3] + .5 * X[t - 1, 2] + U[t, 3]

cols = ["x%d" % i for i in range(d)]
lpcmci = LPCMCI(dataframe=pp.DataFrame(X, var_names=cols),
                cond_ind_test=ParCorr(), verbosity=0)
graph = lpcmci.run_lpcmci(tau_min=0, tau_max=1, pc_alpha=.05)["graph"]

marks = {}
for i in range(d):
    for j in range(d):
        for tau in range(2):
            if i == j and tau == 0:
                continue
            m = graph[i, j, tau]
            if m != "":
                marks[m] = marks.get(m, 0) + 1
print("marks histogram:", marks)
for i in range(d):
    for j in range(d):
        for tau in range(2):
            if i == j and tau == 0:
                continue
            if graph[i, j, tau] != "":
                print("%s_lag%d %s %s_lag0" % (cols[i], tau, graph[i, j, tau], cols[j]))
