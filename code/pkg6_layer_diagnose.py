"""Instrumented diagnosis of the pathological unit d=20, n_latent=2, c=200,
seed=49. Separately times the PC1 condition-selection step and instruments the
independence test to count calls and measure per-test cost, so the slow layer
and the reason edges are not removed become explicit.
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
N, R, Q = 1000, 0.5, 2.0


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024


def main():
    d, n_latent, seed, client = 20, 2, 49, "200"
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    mat = np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])
    print(f"gt edges={len(gt)} RSS after data={rss_mb():.0f}MB")

    pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
                  cond_ind_test=ParCorr(), verbosity=0)

    # Step 1: PC1 lagged parent selection.
    t0 = time.time()
    parents = pcmci.run_pc_stable(tau_min=1, tau_max=2, pc_alpha=.05)
    print(f"Step1 run_pc_stable: {time.time()-t0:.1f}s RSS={rss_mb():.0f}MB")
    counts = [len(parents[j]) for j in range(d)]
    print("lagged parents per node:", counts, "mean=%.1f" % np.mean(counts))

    # Instrument the CI test to count and time calls during a p=0 skeleton.
    orig = pcmci.cond_ind_test.run_test
    timings = []

    def wrapped(*a, **k):
        t0 = time.time()
        r = orig(*a, **k)
        timings.append(time.time() - t0)
        return r

    pcmci.cond_ind_test.run_test = wrapped
    t0 = time.time()
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=.05,
                              max_conds_dim=0)
    dt = time.time() - t0
    pcmci.cond_ind_test.run_test = orig
    tt = np.array(timings)
    n_edges = int((res["graph"] != "").sum() / 2)
    print(f"\np=0 skeleton: {dt:.1f}s CI calls={len(tt)} "
          f"RSS={rss_mb():.0f}MB graph_entries={int((res['graph']!='').sum())}")
    if len(tt):
        print(f"per-test s: mean={tt.mean():.3f} p50={np.median(tt):.3f} "
              f"p95={np.quantile(tt,.95):.3f} max={tt.max():.3f}")


if __name__ == "__main__":
    main()
