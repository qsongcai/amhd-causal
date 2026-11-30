"""Subprocess worker: build the detrend residual matrix for one package-6 unit
and run PCMCI+ ParCorr discovery, optionally with a capped condition dimension.

Prints a JSON line with timings, peak RSS, and the number of returned edges. A
wall-clock guard is enforced by the parent scheduler, which terminates this
process if discovery blows up.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import resource
import sys
import time

import numpy as np

from methods import discover, metrics
from adaptive_chirp import _detrend
from scale_dgp import make_scale_data

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N, R, Q = 1000, 0.5, 2.0


def main():
    d, n_latent, seed, client = int(sys.argv[1]), int(sys.argv[2]), \
        int(sys.argv[3]), sys.argv[4]
    max_conds = int(sys.argv[5])
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    mat = np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])

    t0 = time.time()
    if max_conds < 0:
        edges = discover(mat, cols, "parcorr")
    else:
        # Re-run with an explicit cap on the skeleton condition cardinality.
        from tigramite import data_processing as pp
        from tigramite.pcmci import PCMCI
        from tigramite.independence_tests.parcorr import ParCorr
        pcmci = PCMCI(dataframe=pp.DataFrame(mat, var_names=cols),
                      cond_ind_test=ParCorr(), verbosity=0)
        res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=.05,
                                  max_conds_dim=max_conds)
        graph = res["graph"]
        edges = set()
        for i in range(len(cols)):
            for j in range(len(cols)):
                for tau in range(3):
                    if i == j and tau == 0:
                        continue
                    if graph[i, j, tau] in ("-->", "o-o", "x-x"):
                        edges.add((f"{cols[i]}_lag{tau}", f"{cols[j]}_lag0"))
    dt = time.time() - t0
    tpr, fdr, shd = metrics(edges, gt)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({"d": d, "n_latent": n_latent, "seed": seed,
                      "client": client, "max_conds": max_conds,
                      "discover_s": round(dt, 1), "peak_mb": round(peak_mb),
                      "edges": len(edges), "TPR": round(tpr, 3),
                      "FDR": round(fdr, 3), "SHD": shd}))


if __name__ == "__main__":
    main()
