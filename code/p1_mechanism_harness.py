"""Test-level mechanism probe on the latent-free d=12 system.

The central claim is that seasonal decomposition error propagates into the
conditional independence decisions that drive PCMCI+. This probe compares the
adaptive residual against the shape oracle residual, which is the closest
observable proxy for the true causal process M.

For each unit we run the full PCMCI+ pipeline on both residuals and then
re-evaluate the exact set of oracle tests on the adaptive data, so every
comparison uses an identical test triple (X, Y, Z). We record the partial
correlation difference, the decision flip rate against pc_alpha, and the
graph-level adjacency agreement. Tests are grouped by how close the oracle
p-value is to the threshold, which isolates where the remaining flips occur.

Runs locally on CPU; no GPU is used.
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
from p1_scale_harness import _shape_oracle_mat
from lpcmci_wrapper import parse_tigramite_graph, pag_metrics

D, N = 12, 1000
TAU_MAX, PC_ALPHA, MAX_CONDS = 2, 0.05, 4
TEST_CSV = "p1_mechanism_tests.csv"
UNIT_CSV = "p1_mechanism_units.csv"


def _load_elec():
    raw = np.load(os.path.join(_HERE, "..", "data", "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def _pval_band(pval):
    """Distance-to-threshold band based on the oracle p-value."""
    if pval < 0.01:
        return "strong_dependent"
    if pval <= 0.05:
        return "border_dependent"
    if pval <= 0.10:
        return "border_independent"
    return "strong_independent"


def _adjacency_agreement(graph_o, graph_a):
    """Adjacency Jaccard agreement and an exact-match flag."""
    adj_o, _ = parse_tigramite_graph(graph_o, D, TAU_MAX)
    adj_a, _ = parse_tigramite_graph(graph_a, D, TAU_MAX)
    union = adj_o | adj_a
    jaccard = len(adj_o & adj_a) / len(union) if union else 1.0
    return jaccard, adj_o == adj_a


def worker(seed):
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta = make_scale_data(D, N, shape, pool, seed=seed, r=.5, q=2.0,
                                   n_latent=0)
    cols = list(df.columns)
    oracle = _shape_oracle_mat(df, cols, meta, shape, N)
    adaptive = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=seed * 13,
                                      K=100)

    pc_o = PCMCI(dataframe=pp.DataFrame(oracle, var_names=cols),
                 cond_ind_test=ParCorr(), verbosity=0)
    out_o = pc_o.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                               max_conds_dim=MAX_CONDS)
    graph_o = out_o["graph"]
    test_o = pc_o.cond_ind_test

    pc_a = PCMCI(dataframe=pp.DataFrame(adaptive, var_names=cols),
                 cond_ind_test=ParCorr(), verbosity=0)
    out_a = pc_a.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                               max_conds_dim=MAX_CONDS)
    graph_a = out_a["graph"]
    test_a = pc_a.cond_ind_test

    metric_o = pag_metrics(graph_o, gt, cols, TAU_MAX)
    metric_a = pag_metrics(graph_a, gt, cols, TAU_MAX)
    jaccard, exact_match = _adjacency_agreement(graph_o, graph_a)

    test_rows = []
    keys = list(test_o.ci_results.keys())
    for key in keys:
        X, Y, Z = key
        vo, pvo, do_ = test_o.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                       tau_max=TAU_MAX,
                                       alpha_or_thres=PC_ALPHA)
        va, pva, da = test_a.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                      tau_max=TAU_MAX,
                                      alpha_or_thres=PC_ALPHA)
        do_ = bool(do_)
        da = bool(da)
        test_rows.append({
            "seed": seed,
            "triple": "%s|%s|%s" % (X, Y, Z),
            "val_oracle": round(float(vo), 6),
            "pval_oracle": round(float(pvo), 6),
            "val_adaptive": round(float(va), 6),
            "pval_adaptive": round(float(pva), 6),
            "abs_delta_val": round(abs(float(va) - float(vo)), 6),
            "band": _pval_band(float(pvo)),
            "flipped": int(do_ != da),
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
        "fdr_oracle": round(metric_o["adj_fdr"], 4),
        "fdr_adaptive": round(metric_a["adj_fdr"], 4),
        "tpr_oracle": round(metric_o["adj_tpr"], 4),
        "tpr_adaptive": round(metric_a["adj_tpr"], 4),
    }
    for band in ("strong_dependent", "border_dependent",
                 "border_independent", "strong_independent"):
        if band in band_flip.index:
            unit["flip_%s" % band] = round(float(band_flip.loc[band, "rate"]),
                                           4)
        else:
            unit["flip_%s" % band] = np.nan
    return tests_df, unit


def main():
    n_workers = int(os.environ.get("MECH_WORKERS", "2"))
    seeds = tuple(range(45, 70))
    print("mechanism units=%d workers=%d" % (len(seeds), n_workers), flush=True)
    for path in (TEST_CSV, UNIT_CSV):
        if os.path.exists(path):
            os.remove(path)
    test_header, unit_header, done = True, True, 0
    with Pool(n_workers) as p:
        for tests_df, unit in p.imap_unordered(worker, seeds):
            tests_df.to_csv(TEST_CSV, mode="a", header=test_header, index=False)
            test_header = False
            pd.DataFrame([unit]).to_csv(UNIT_CSV, mode="a", header=unit_header,
                                        index=False)
            unit_header = False
            done += 1
            print("unit %d/%d written" % (done, len(seeds)), flush=True)
    print("saved", TEST_CSV, UNIT_CSV)


if __name__ == "__main__":
    main()
