"""Parallel 100-seed stress runner.

Tasks are (factor, strength, seed) units distributed across a process pool.
Each worker runs the three decomposition methods single-threaded, so the
speedup comes from process-level parallelism without nested thread contention.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool

import numpy as np
import pandas as pd

from stress_dgp import STRESS_FUNCS, COLS
from methods import (
    residual_matrix,
    harmonic_matrix,
    spectral_matrix,
    discover,
    metrics,
)


def worker(task):
    factor, strength, seed, n = task
    func = STRESS_FUNCS[factor]
    df, gt, true_periods = func(n, seed=seed, strength=strength)
    matrices = {
        "dcd_auto": residual_matrix(df, COLS, "auto", true_periods),
        "harmonic_auto": harmonic_matrix(df, COLS, "harmonic_auto", true_periods),
        "spectral_harmonic": spectral_matrix(df, COLS),
        "harmonic_oracle": harmonic_matrix(
            df, COLS, "harmonic_oracle", true_periods
        ),
    }
    rows = []
    for method, data in matrices.items():
        edges = discover(data, COLS, "parcorr")
        tpr, fdr, shd = metrics(edges, gt)
        rows.append(
            {
                "factor": factor,
                "strength": strength,
                "seed": seed,
                "method": method,
                "TPR": tpr,
                "FDR": fdr,
                "SHD": shd,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=45)
    parser.add_argument(
        "--factors",
        nargs="+",
        default=[
            "S1_multiplicative",
            "S2_drifting",
            "S3_multiperiod",
            "S4_cross_frequency",
            "S5_baseline",
            "S6_shared_latent",
            "S7_missing",
        ],
    )
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=str, default="stress_100seed.csv")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    tasks = [
        (factor, strength, seed, args.n)
        for factor in args.factors
        for strength in args.strengths
        for seed in seeds
    ]
    print(f"total units={len(tasks)} workers={args.workers}", flush=True)

    with Pool(args.workers) as pool:
        nested = pool.map(worker, tasks, chunksize=4)

    rows = [row for unit in nested for row in unit]
    results = pd.DataFrame(rows)
    results.to_csv(args.out, index=False)

    print("\n=== mean / p90 / worst FDR and mean SHD by factor x method ===")
    summary = results.groupby(["factor", "method"]).agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_p90=("FDR", lambda x: np.quantile(x, 0.9)),
        FDR_worst=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
        SHD_worst=("SHD", "max"),
    )
    print(summary.round(3).to_string())
    print(f"\nsaved {len(results)} rows to {args.out}")


if __name__ == "__main__":
    main()
