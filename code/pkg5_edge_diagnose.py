"""Package 5 edge-level diagnosis on the clean shape-oracle matrix.

Runs PCMCI+ once per test and reports, for every GT6 edge, whether it is
recovered and its p-value, so the source of the low TPR can be identified
instead of inferred from the aggregate.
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
from methods import make_ci
from stress_dgp import GT6, BASE_PERIODS, COLS
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()
N, R, Q, SEED, CLIENT = 1000, 0.5, 2.0, 45, "100"


def clean_matrix(shape):
    out = []
    rng = np.random.RandomState(SEED)
    from nonlinear_chain import nonlinear_causal_chain
    w = [S.bootstrap_innovations(ELEC[f"innov{CLIENT}"], N, rng) for _ in range(6)]
    E = nonlinear_causal_chain(w, N, "mix")
    for k, col in enumerate(COLS):
        p0 = BASE_PERIODS[col]
        e = E[k]
        if p0 is None:
            out.append(_detrend(10 + e)[1])
        else:
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            season = S.real_shape_value(shape, u)
            out.append(_detrend(10 + season + e - season)[1])
    return np.column_stack(out)


def run(test):
    shape = ELEC[f"shape{CLIENT}"]
    data = clean_matrix(shape)
    ci = make_ci(test, workers=1, sig_samples=200)
    pcmci = PCMCI(dataframe=pp.DataFrame(data, var_names=COLS),
                  cond_ind_test=ci, verbosity=0)
    t0 = time.time()
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=2, pc_alpha=0.05)
    print(f"\n=== {test} (time {time.time()-t0:.0f}s) ===")
    graph, pmat = res["graph"], res["p_matrix"]
    for src, tgt in GT6:
        scol, lag = src.split("_lag")
        tcol = tgt.split("_lag")[0]
        i, j, tau = COLS.index(scol), COLS.index(tcol), int(lag)
        mark = graph[i, j, tau]
        pv = pmat[i, j, tau]
        print(f"{src:9s} -> {tgt:6s} graph={mark!r:6s} p={pv:.4f} "
              f"{'RECOVERED' if mark in ('-->','o-o','x-x') else 'MISSED'}")


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or ["parcorr", "cmiknn"]):
        run(t)
