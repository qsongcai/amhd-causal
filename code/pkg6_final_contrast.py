"""Clean contrast on the pathological unit d=20, n_latent=2, c=200, seed=49.

Runs run_pcmciplus on the detrend residual matrix with a max_conds_dim given
on the command line (-1 means None). Instruments the per-layer adjacency call
so the number of contemporaneous edges, CI calls, elapsed time and RSS are
printed after every skeleton layer. This resolves whether a condition cap
bounds runtime and whether edges are ever removed on this unit.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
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
N, R, Q = 1000, 0.5, 2.0


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0.0


def main():
    cap = int(sys.argv[1])
    d, n_latent, seed, client = 20, 2, 49, "200"
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    mat = np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])
    print("gt_edges=%d cap=%s start" % (len(gt), cap), flush=True)

    pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
                  cond_ind_test=ParCorr(), verbosity=0)

    state = {"calls": 0, "t0": time.time()}
    orig_test = pcmci.cond_ind_test.run_test

    def wrapped_test(*a, **k):
        r = orig_test(*a, **k)
        state["calls"] += 1
        return r

    pcmci.cond_ind_test.run_test = wrapped_test

    orig_adj = pcmci._get_adj_time_series_contemp

    def adj_log(graph, *a, **k):
        adjt = orig_adj(graph, *a, **k)
        contemp_pairs = int((graph[:, :, 0] != "").sum() / 2)
        sizes = [len(v) for v in adjt.values()]
        el = time.time() - state["t0"]
        print("LAYER contemp_pairs=%d adj_min=%d adj_max=%d "
              "ci_calls=%d t=%.1fs rss=%.0fMB" %
              (contemp_pairs, min(sizes), max(sizes), state["calls"],
               el, rss_mb()), flush=True)
        return adjt

    pcmci._get_adj_time_series_contemp = adj_log

    mc = None if cap < 0 else cap
    t0 = time.time()
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=.05,
                              max_conds_dim=mc)
    graph = res["graph"]
    final_pairs = int((graph[:, :, 0] != "").sum() / 2)
    print("DONE total_t=%.1fs final_contemp_pairs=%d graph_entries=%d "
          "rss=%.0fMB" %
          (time.time() - t0, final_pairs, int((graph != "").sum()),
           rss_mb()), flush=True)


if __name__ == "__main__":
    main()
