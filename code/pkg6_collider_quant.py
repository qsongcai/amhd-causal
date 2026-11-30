"""Quantify collider cost by running only the p=0 skeleton manually, never
invoking the collider phase. Reports adjacency sizes, unshielded triples, and
the 2^k neighbor-subset count each triple would trigger.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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

import time

for MC in (3, 4, 5):
    pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
                  cond_ind_test=ParCorr(), verbosity=0)
    lagged_parents = pcmci.run_pc_stable(tau_min=1, tau_max=2, pc_alpha=.05)
    graph = np.ones((d, d, 3), dtype="<U3")
    graph[:, :, 0] = "o-o"
    graph[:, :, 1:] = "-->"
    graph[range(d), range(d), 0] = ""

    t0 = time.time()
    sk = pcmci._pcalg_skeleton(
        initial_graph=graph, lagged_parents=lagged_parents,
        mode="contemp_conds", pc_alpha=.05, tau_min=0, tau_max=2,
        max_conds_dim=MC, max_combinations=np.inf, max_conds_py=None,
        max_conds_px=None, max_conds_px_lagged=None)
    g = sk["graph"]
    print(f"\n===== skeleton through p={MC} ({time.time()-t0:.1f}s) =====")
    print("non-empty entries:", int((g != "").sum()))

    adjt = pcmci._get_adj_time_series_contemp(g)
    sizes = [len(adjt[j]) for j in range(d)]
    print("contemp adjacency per node:", sizes, "max:", max(sizes))

    triples = pcmci._find_unshielded_triples(g)
    print("unshielded triples:", len(triples))
    rows = []
    for (i, tau), k, j in triples:
        s_j = [(l, t) for (l, t) in adjt[j] if not (l == i and t == tau)]
        ksub = 2 ** len(s_j)
        if tau == 0:
            s_i = [(l, t) for (l, t) in adjt[i] if not (l == j and t == 0)]
            ksub += 2 ** len(s_i)
        rows.append((ksub, len(s_j), (cols[i], tau, cols[k], cols[j])))
    rows.sort(reverse=True)
    for ksub, ns, label in rows[:8]:
        print(f"  adj={ns} -> {ksub:>12,} tests triple={label}")
    print("total tests if all triples evaluated: {:,}".format(
        sum(r[0] for r in rows)))
