"""CMIknn final verification on the representative setting (n=1000, rate=.5).

CMIknn is expensive, so this runs a modest set of seeds in parallel with
single-threaded workers. It checks whether the adaptive advantage observed with
ParCorr also holds under a permutation-based nonlinear conditional test.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from multiprocessing import Pool

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from methods import harmonic_matrix, discover, metrics
from adaptive_chirp import adaptive_chirp_matrix

N = 1000
RATE = 0.5
SEEDS = range(45, 65)


def worker(seed):
    df, gt, _ = STRESS_FUNCS["S2_drifting"](N, seed, strength=RATE)
    ha = harmonic_matrix(df, COLS, "harmonic_auto", BASE_PERIODS)
    ad = adaptive_chirp_matrix(df, COLS, seed=seed * 13, K=100)
    rows = []
    for method, data in (("dcd_harm_auto", ha), ("adaptive_chirp", ad)):
        tpr, fdr, shd = metrics(
            discover(data, COLS, "cmiknn", workers=1, sig_samples=200), gt)
        rows.append({"seed": seed, "method": method, "TPR": tpr,
                     "FDR": fdr, "SHD": shd})
    return rows


def main():
    with Pool(24) as pool:
        nested = pool.map(worker, list(SEEDS))
    rows = [r for unit in nested for r in unit]

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv("s2_cmiknn_verify.csv", index=False)
    summary = df.groupby("method").agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_p90=("FDR", lambda x: np.quantile(x, 0.9)),
        FDR_max=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
    )
    print(summary.round(3).to_string())
    print("\nsaved s2_cmiknn_verify.csv")


if __name__ == "__main__":
    main()
