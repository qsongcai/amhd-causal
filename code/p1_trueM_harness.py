"""Mechanism probe against the true structural process M.

The shape-oracle probe reconstructs the causal process from the observed data
by subtracting the known season and detrending. This probe instead uses the
latent structural process M returned directly by the DGP, which is the most
authoritative reference and involves no detrending step. On identical units we
measure the ParCorr statistic change, the per-test decision flip rate against
pc_alpha, and the graph-level adjacency agreement between M and the adaptive
residual. Runs locally on CPU.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

from scale_dgp import make_scale_data
import semi_synthetic as S
from p1_mechanism_harness import _pval_band, _adjacency_agreement
from lpcmci_wrapper import pag_metrics

D, N = 12, 1000
TAU_MAX, PC_ALPHA, MAX_CONDS = 2, 0.05, 4
TEST_CSV = "p1_trueM_tests.csv"
UNIT_CSV = "p1_trueM_units.csv"


def _load_elec():
    raw = np.load(os.path.join(_HERE, "..", "data", "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def worker(seed):
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta, M = make_scale_data(D, N, shape, pool, seed=seed, r=.5,
                                     q=2.0, n_latent=0, return_M=True)
    cols = list(df.columns)
    true_mat = M.T  # n x d, already free of season and deterministic trend
    adaptive = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=seed * 13,
                                      K=100)

    pc_m = PCMCI(dataframe=pp.DataFrame(true_mat, var_names=cols),
                 cond_ind_test=ParCorr(), verbosity=0)
    out_m = pc_m.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                               max_conds_dim=MAX_CONDS)
    graph_m = out_m["graph"]
    test_m = pc_m.cond_ind_test

    pc_a = PCMCI(dataframe=pp.DataFrame(adaptive, var_names=cols),
                 cond_ind_test=ParCorr(), verbosity=0)
    out_a = pc_a.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                               max_conds_dim=MAX_CONDS)
    graph_a = out_a["graph"]
    test_a = pc_a.cond_ind_test

    metric_m = pag_metrics(graph_m, gt, cols, TAU_MAX)
    metric_a = pag_metrics(graph_a, gt, cols, TAU_MAX)
    jaccard, exact_match = _adjacency_agreement(graph_m, graph_a)

    test_rows = []
    for key in list(test_m.ci_results.keys()):
        X, Y, Z = key
        vm, pvm, dm = test_m.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                      tau_max=TAU_MAX,
                                      alpha_or_thres=PC_ALPHA)
        va, pva, da = test_a.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                      tau_max=TAU_MAX,
                                      alpha_or_thres=PC_ALPHA)
        dm, da = bool(dm), bool(da)
        test_rows.append({
            "seed": seed,
            "triple": "%s|%s|%s" % (X, Y, Z),
            "val_trueM": round(float(vm), 6),
            "pval_trueM": round(float(pvm), 6),
            "val_adaptive": round(float(va), 6),
            "pval_adaptive": round(float(pva), 6),
            "abs_delta_val": round(abs(float(va) - float(vm)), 6),
            "band": _pval_band(float(pvm)),
            "flipped": int(dm != da),
        })

    tests_df = pd.DataFrame(test_rows)
    band_flip = tests_df.groupby("band").agg(
        n=("flipped", "size"), flips=("flipped", "sum"))
    band_flip["rate"] = band_flip["flips"] / band_flip["n"]

    unit = {
        "seed": seed,
        "n_tests": len(tests_df),
        "n_flips": int(tests_df["flipped"].sum()),
        "flip_rate": round(float(tests_df["flipped"].mean()), 4),
        "median_abs_delta_val": round(float(tests_df["abs_delta_val"].median()),
                                     4),
        "adj_jaccard": round(jaccard, 4),
        "exact_adj_match": int(exact_match),
        "fdr_trueM": round(metric_m["adj_fdr"], 4),
        "fdr_adaptive": round(metric_a["adj_fdr"], 4),
        "tpr_trueM": round(metric_m["adj_tpr"], 4),
        "tpr_adaptive": round(metric_a["adj_tpr"], 4),
    }
    for band in ("strong_dependent", "border_dependent",
                 "border_independent", "strong_independent"):
        unit["flip_%s" % band] = (round(float(band_flip.loc[band, "rate"]), 4)
                                  if band in band_flip.index else np.nan)
    return tests_df, unit


def main():
    n_workers = int(os.environ.get("TM_WORKERS", "2"))
    seeds = tuple(range(45, 70))
    print("true-M units=%d workers=%d" % (len(seeds), n_workers), flush=True)
    for path in (TEST_CSV, UNIT_CSV):
        if os.path.exists(path):
            os.remove(path)
    th, uh, done = True, True, 0
    with Pool(n_workers) as p:
        for tests_df, unit in p.imap_unordered(worker, seeds):
            tests_df.to_csv(TEST_CSV, mode="a", header=th, index=False)
            th = False
            pd.DataFrame([unit]).to_csv(UNIT_CSV, mode="a", header=uh,
                                       index=False)
            uh = False
            done += 1
            print("unit %d/%d written" % (done, len(seeds)), flush=True)
    print("saved", TEST_CSV, UNIT_CSV)


if __name__ == "__main__":
    main()
