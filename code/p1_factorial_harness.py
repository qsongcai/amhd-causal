"""Independent 2x2 factorial rerun on the latent-free d=12 system.

This is a standalone implementation that does not read or reuse the earlier
ablation outputs. On identical generated data every unit crosses two factors:

  order   fixed three-harmonic basis versus blocked-CV order selection
  gate    gate disabled (every column is decomposed) versus gate enabled
          (a surrogate test decides each column; a closed column is detrended)

The four arms are fixed_off, adaptive_off, fixed_on, and adaptive_on. Each is
scored with the same PCMCI+ call and the unified PAG parser. We report the
adjacency FDR and TPR and the wall-clock decomposition time. The two gate-on
arms share the same per-column surrogate seed, so their gate decisions are
identical. Runs locally on CPU.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
from adaptive_chirp import _detrend, _phase_surrogates
from semi_synthetic import (multi_harmonic_fit, multi_harmonic_explained,
                            blocked_cv_h, multi_design, FINE_Q)
from lpcmci_wrapper import run_pcmciplus_graph, pag_metrics

D, N, R, Q = 12, 1000, 0.5, 2.0
TAU_MAX, PC_ALPHA, MAX_CONDS = 2, 0.05, 4
GATE_HARM, GATE_ALPHA, GATE_K = 3, 0.01, 100
OUT_CSV = "p1_factorial.csv"
ARMS = ("fixed_off", "adaptive_off", "fixed_on", "adaptive_on")


def _load_elec():
    raw = np.load(os.path.join(_HERE, "..", "data", "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def _gate_is_open(y, gate_seed):
    """Surrogate gate decision for one column."""
    _, z = _detrend(y)
    rng = np.random.RandomState(gate_seed)
    real_expl = multi_harmonic_explained(y, GATE_HARM)
    null = np.array([multi_harmonic_explained(s, GATE_HARM)
                     for s in _phase_surrogates(z, GATE_K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (GATE_K + 1)
    return pval < GATE_ALPHA


def _harmonic_residual(y, adaptive):
    """Phase search on the fine grid, then a fixed or CV-selected order."""
    _, phase_params, _ = multi_harmonic_fit(y, GATE_HARM, q_grid=FINE_Q)
    if adaptive:
        H, _ = blocked_cv_h(y, phase_params)
    else:
        H = GATE_HARM
    p0, r, q = phase_params
    phase = chirp_phase(p0, r, q, len(y))
    design = multi_design(phase, H)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def _decompose_column(y, use_gate, adaptive, gate_seed):
    """Return the residual and whether the column received a harmonic fit."""
    if use_gate and not _gate_is_open(y, gate_seed):
        return _detrend(y)[1], False
    return _harmonic_residual(y, adaptive), True


def worker(seed):
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta = make_scale_data(D, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=0)
    cols = list(df.columns)
    raw = {c: df[c].to_numpy(float) for c in cols}

    rows = []
    for arm in ARMS:
        use_gate = arm.endswith("_on")
        adaptive = arm.startswith("adaptive")
        t0 = time.time()
        resid, n_open = [], 0
        for j, c in enumerate(cols):
            gate_seed = seed * 13 + j
            rj, fitted = _decompose_column(raw[c], use_gate, adaptive,
                                           gate_seed)
            resid.append(rj)
            n_open += int(fitted)
        mat = np.column_stack(resid)
        decomp_s = time.time() - t0

        graph = run_pcmciplus_graph(mat, cols, TAU_MAX, PC_ALPHA, MAX_CONDS)
        m = pag_metrics(graph, gt, cols, TAU_MAX)
        rows.append({
            "seed": seed, "arm": arm,
            "adj_fdr": round(m["adj_fdr"], 4),
            "adj_tpr": round(m["adj_tpr"], 4),
            "decomp_s": round(decomp_s, 2),
            "n_harmonic_cols": n_open,
        })
    return rows


def main():
    n_workers = int(os.environ.get("FAC_WORKERS", "2"))
    seeds = tuple(range(45, 70))
    print("factorial units=%d workers=%d" % (len(seeds), n_workers), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(n_workers) as p:
        for nested in p.imap_unordered(worker, seeds):
            pd.DataFrame(nested).to_csv(OUT_CSV, mode="a", header=header,
                                        index=False)
            header = False
            done += 1
            print("unit %d/%d written" % (done, len(seeds)), flush=True)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
