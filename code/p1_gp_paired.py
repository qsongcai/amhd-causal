"""Paired GP comparison on the common 24 seeds.

The GP pipeline was originally scored on 24 seeds and the other pipelines on
100. This script reruns detrend and adaptive on the same 24 seeds (0..23) and
reads the persisted GP residuals for those seeds, so every method is compared
on identical generated data. Paired FDR differences remove the seed-count
objection without changing any estimator.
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
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from methods import discover, metrics
from adaptive_chirp import _detrend
from stress_dgp import GT6
import semi_synthetic as S
import p1_dgp as P

N = 1000
N_SEED = 24
DESIGNS = ("E1_offgrid", "E3_piecewise", "E5_common")
OUT_CSV = "p1_gp_paired.csv"


def worker(task):
    design, seed = task
    df, meta = P.P1_FUNCS[design](N, seed=seed, gaussian=True)
    cols = list(df.columns)
    gt = meta["gt"]

    detrend_mat = np.column_stack(
        [_detrend(df[c].to_numpy(float))[1] for c in cols])
    adaptive_mat = S.semi_adaptive_matrix(
        df, cols, gate_harm=3, seed=seed * 13, K=100)

    gpz = np.load(os.path.join(
        _HERE, "gp_resid", f"{design}_s{seed}.npz"), allow_pickle=True)
    gp_mat = np.asarray(gpz["resid"])

    mats = {"detrend": detrend_mat, "adaptive": adaptive_mat,
            "gp_chirp": gp_mat}
    rows = []
    for mname, mat in mats.items():
        edges = discover(mat, cols, "parcorr", tau_max=2,
                         pc_alpha=.05, max_conds=4)
        tpr, fdr, shd = metrics(edges, gt)
        rows.append({"design": design, "seed": seed, "method": mname,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "24"))
    tasks = [(d, s) for d in DESIGNS for s in range(N_SEED)]
    print("paired units=%d workers=%d" % (len(tasks), n_workers), flush=True)
    nested = []
    with Pool(n_workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(worker, tasks), 1):
            nested.extend(rows)
            if i % 12 == 0 or i == len(tasks):
                print("unit %d/%d done" % (i, len(tasks)), flush=True)
    df = pd.DataFrame(nested)
    df.to_csv(OUT_CSV, index=False)

    wide = df.pivot_table(index=["design", "seed"], columns="method",
                          values="FDR")
    print("\n=== mean FDR by method ===")
    print(df.groupby(["design", "method"]).FDR.mean().round(3).to_string())

    print("\n=== paired FDR difference (gp - adaptive) ===")
    diff = (wide["gp_chirp"] - wide["adaptive"]).groupby(level=0)
    print(diff.agg(["mean", "median",
                    lambda x: np.quantile(x, .05),
                    lambda x: np.quantile(x, .95)]).round(3).to_string())
    print("\n=== share of seeds where gp FDR > adaptive FDR ===")
    win = (wide["gp_chirp"] > wide["adaptive"]).groupby(level=0).mean()
    print(win.round(3).to_string())
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
