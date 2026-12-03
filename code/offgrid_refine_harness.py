"""Off-grid local refinement stress test.

The standard adaptive pipeline profiles the chirp phase on a coarse grid
(integer p0, r in 0.05 steps, q in 0.1 steps). The E1 off-grid truth uses
continuous parameters that this grid cannot hit, leaving a quantization bias.

This harness keeps every other component fixed and refines only the phase:
  * the surrogate gate is run once and its decision is reused, so the refined
    pipeline never changes an abstention;
  * for each gate-accepted variable, a local fine grid is searched in a window
    around the coarse optimum;
  * the harmonic order is then selected with the same blocked CV rule;
  * PCMCI+ is run with the identical call.

It compares seasonal component RMSE, adjacency TPR/FDR, and wall time between
the coarse adaptive and the locally refined pipelines.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import argparse
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from semi_synthetic import (
    _detrend, multi_design, chirp_phase, semi_adaptive_matrix, blocked_cv_h,
)
import p1_dgp as P

TAU_MAX = 2
PC_ALPHA = 0.05
MAX_CONDS = 4
N = 1000


def discover(data, cols, test, tau_max=2, pc_alpha=0.05, max_conds=None):
    """PCMCI+ edge set, identical logic to methods.discover."""
    pcmci = PCMCI(dataframe=pp.DataFrame(data, var_names=cols),
                  cond_ind_test=ParCorr(), verbosity=0)
    graph = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha,
                                max_conds_dim=max_conds)["graph"]
    edges = set()
    for i in range(len(cols)):
        for j in range(len(cols)):
            for tau in range(tau_max + 1):
                if i == j and tau == 0:
                    continue
                if graph[i, j, tau] in ("-->", "o-o", "x-x"):
                    edges.add((f"{cols[i]}_lag{tau}", f"{cols[j]}_lag0"))
    return edges


def metrics(edges, ground_truth):
    """TPR, FDR, SHD, identical to methods.metrics."""
    edges, ground_truth = set(edges), set(ground_truth)
    tp = len(edges & ground_truth)
    fp = len(edges - ground_truth)
    fn = len(ground_truth - edges)
    tpr = tp / len(ground_truth) if ground_truth else 0.0
    fdr = fp / len(edges) if edges else 0.0
    return tpr, fdr, fp + fn


def _local_grid(coarse_phase):
    """Build a fine grid in a window around the coarse optimum."""
    p0c, rc, qc = coarse_phase
    p_grid = np.round(np.arange(p0c - 0.5, p0c + 0.501, 0.1), 2)
    r_grid = np.round(np.arange(rc - 0.05, rc + 0.0501, 0.01), 3)
    q_grid = np.round(np.arange(qc - 0.1, qc + 0.101, 0.02), 3)
    return p_grid, r_grid, q_grid


def _refine_phase(y, coarse_phase):
    """Search the local fine grid and return the best (p0, r, q)."""
    n = len(y)
    p_grid, r_grid, q_grid = _local_grid(coarse_phase)
    best_rss, best_params = np.inf, coarse_phase
    for p0 in p_grid:
        for r in r_grid:
            for q in q_grid:
                from semi_synthetic import _fast_rss
                rss = _fast_rss(y, n, float(p0), float(r), float(q), 3)
                if rss < best_rss:
                    best_rss, best_params = rss, (float(p0), float(r), float(q))
    return best_params


def _refined_residual(y, coarse_par):
    """Refine one variable; reuse abstention when the gate rejected it."""
    if coarse_par is None:
        return _detrend(y)[1]
    coarse_phase = coarse_par["phase"]
    refined_phase = _refine_phase(y, coarse_phase)
    H, _ = blocked_cv_h(y, refined_phase)
    p0, r, q = refined_phase
    phase = chirp_phase(p0, r, q, len(y))
    D = multi_design(phase, H)
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ beta


def _true_season(meta, cols):
    out = []
    for j, _c in enumerate(cols):
        s = meta["season"][j]
        out.append(np.zeros(N) if s is None else np.asarray(s, float))
    return out


def _season_rmse(df, cols, residual_mat, true_season):
    se = 0.0
    for j, col in enumerate(cols):
        ystar = _detrend(df[col].to_numpy(float))[1]
        m_hat = ystar - residual_mat[:, j]
        se += np.sum((m_hat - true_season[j]) ** 2)
    return float(np.sqrt(se / (N * len(cols))))


def _score(mat, gt, cols):
    t0 = time.time()
    edges = discover(mat, cols, "parcorr", tau_max=TAU_MAX,
                     pc_alpha=PC_ALPHA, max_conds=MAX_CONDS)
    pcmci_s = time.time() - t0
    tpr, fdr, _shd = metrics(edges, gt)
    return tpr, fdr, pcmci_s


def worker(seed):
    df, meta = P.e1_offgrid(N, seed=seed, gaussian=True)
    cols = list(df.columns)
    gt = meta["gt"]
    true_season = _true_season(meta, cols)

    # Coarse adaptive, gate decision and coarse phase reused below.
    t0 = time.time()
    coarse_mat, coarse_params = semi_adaptive_matrix(
        df, cols, gate_harm=3, seed=seed * 13, K=100, return_params=True)
    coarse_decomp_s = time.time() - t0

    # Locally refined, same gate and CV rule.
    t0 = time.time()
    refined_cols = []
    for col in cols:
        refined_cols.append(_refined_residual(
            df[col].to_numpy(float), coarse_params[col]))
    refined_mat = np.column_stack(refined_cols)
    refine_decomp_s = time.time() - t0

    rows = []
    for mname, mat, decomp_s in (
        ("adaptive", coarse_mat, coarse_decomp_s),
        ("adaptive_refined", refined_mat, coarse_decomp_s + refine_decomp_s),
    ):
        tpr, fdr, pcmci_s = _score(mat, gt, cols)
        srmse = _season_rmse(df, cols, mat, true_season)
        rows.append({"seed": seed, "method": mname,
                     "season_rmse": round(srmse, 4),
                     "adj_tpr": round(tpr, 4), "adj_fdr": round(fdr, 4),
                     "decomp_s": round(decomp_s, 2),
                     "pcmci_s": round(pcmci_s, 2)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    parser.add_argument("--out", type=str, default="offgrid_refine.csv")
    args = parser.parse_args()

    if os.path.exists(args.out):
        os.remove(args.out)
    header = True
    for seed in args.seeds:
        for row in worker(seed):
            pd.DataFrame([row]).to_csv(args.out, mode="a", header=header,
                                       index=False)
            header = False
        print("seed %d done" % seed, flush=True)

    out = pd.read_csv(args.out)
    summ = out.groupby("method").agg(
        season_rmse=("season_rmse", "mean"),
        adj_tpr=("adj_tpr", "mean"), adj_fdr=("adj_fdr", "mean"),
        fdr_worst=("adj_fdr", "max"),
        decomp_s=("decomp_s", "mean"), pcmci_s=("pcmci_s", "mean"))
    print("\n" + summ.round(4).to_string())
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
