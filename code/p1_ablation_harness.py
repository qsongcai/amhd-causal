"""Component ablation on the latent-free d=12 system.

On identical generated data each unit builds four residual arms:
  fixed_H1      global phase search, single harmonic, no order selection, no gate
  fixed_H3      global phase search, three harmonics, no order selection, no gate
  adaptive_order  global phase search then blocked-CV order selection, no gate
  full          surrogate gate plus phase search and blocked-CV order selection

Every arm is scored with the same PCMCI+ call and the unified PAG parser. We
report seasonal component RMSE against the known true season, adjacency FDR and
TPR, the gate open rate (full arm only), and wall-clock decomposition time.
Runs locally on CPU; no GPU is used.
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

from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S
from semi_synthetic import (multi_harmonic_fit, blocked_cv_h, multi_design,
                            semi_adaptive_matrix)
from lpcmci_wrapper import run_pcmciplus_graph, pag_metrics

D, N, R, Q = 12, 1000, 0.5, 2.0
TAU_MAX, PC_ALPHA, MAX_CONDS = 2, 0.05, 4
OUT_CSV = "p1_ablation.csv"


def _load_elec():
    raw = np.load(os.path.join(_HERE, "..", "data", "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def _adaptive_order_resid(y):
    """Phase search at H=3 then blocked-CV order, no surrogate gate."""
    _, phase_params, _ = multi_harmonic_fit(y, 3)
    H, _ = blocked_cv_h(y, phase_params)
    p0, r, q = phase_params
    phase = chirp_phase(p0, r, q, len(y))
    design = multi_design(phase, H)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta, H


def _true_season_cols(df, cols, meta, shape):
    """Known seasonal component per column, zero for non-seasonal variables."""
    out = []
    for j, col in enumerate(cols):
        if j in meta["periods"]:
            p0 = meta["periods"][j]
            phase = chirp_phase(p0, R, Q, N)
            out.append(S.real_shape_value(shape, phase / (2 * np.pi)))
        else:
            out.append(np.zeros(N))
    return out


def _season_rmse(df, cols, residual_mat, true_season):
    """RMSE between estimated and true seasonal components, all columns."""
    se = 0.0
    for j, col in enumerate(cols):
        ystar = _detrend(df[col].to_numpy(float))[1]
        m_hat = ystar - residual_mat[:, j]
        se += np.sum((m_hat - true_season[j]) ** 2)
    return float(np.sqrt(se / (N * len(cols))))


def _build_arms(df, cols, seed):
    arms = {}
    t0 = time.time()
    arms["fixed_H1"] = np.column_stack([multi_harmonic_fit(df[c].to_numpy(float), 1)[2]
                                        for c in cols])
    t_h1 = time.time() - t0
    t0 = time.time()
    arms["fixed_H3"] = np.column_stack([multi_harmonic_fit(df[c].to_numpy(float), 3)[2]
                                        for c in cols])
    t_h3 = time.time() - t0
    t0 = time.time()
    order_resids, sel_h = [], []
    for c in cols:
        rj, hh = _adaptive_order_resid(df[c].to_numpy(float))
        order_resids.append(rj)
        sel_h.append(hh)
    arms["adaptive_order"] = np.column_stack(order_resids)
    t_ord = time.time() - t0
    t0 = time.time()
    full_mat, full_params = semi_adaptive_matrix(df, cols, gate_harm=3,
                                                 seed=seed * 13, K=100,
                                                 return_params=True)
    arms["full"] = full_mat
    t_full = time.time() - t0
    times = {"fixed_H1": t_h1, "fixed_H3": t_h3,
             "adaptive_order": t_ord, "full": t_full}
    n_open = sum(1 for par in full_params.values() if par is not None)
    return arms, times, n_open, sel_h


def worker(seed):
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta = make_scale_data(D, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=0)
    cols = list(df.columns)
    true_season = _true_season_cols(df, cols, meta, shape)
    arms, times, n_open, sel_h = _build_arms(df, cols, seed)

    rows = []
    for arm in ("fixed_H1", "fixed_H3", "adaptive_order", "full"):
        mat = arms[arm]
        srmse = _season_rmse(df, cols, mat, true_season)
        graph = run_pcmciplus_graph(mat, cols, TAU_MAX, PC_ALPHA, MAX_CONDS)
        m = pag_metrics(graph, gt, cols, TAU_MAX)
        gate_rate = n_open / len(cols) if arm == "full" else np.nan
        rows.append({"seed": seed, "arm": arm,
                     "season_rmse": round(srmse, 4),
                     "adj_fdr": round(m["adj_fdr"], 4),
                     "adj_tpr": round(m["adj_tpr"], 4),
                     "gate_open_rate": round(gate_rate, 3) if arm == "full" else np.nan,
                     "decomp_s": round(times[arm], 2)})
    return rows


def main():
    n_workers = int(os.environ.get("ABL_WORKERS", "4"))
    seeds = tuple(range(45, 70))
    print("ablation units=%d workers=%d" % (len(seeds), n_workers), flush=True)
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
