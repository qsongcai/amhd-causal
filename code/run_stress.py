"""Run the seven-factor stress test across decomposition methods and seeds.

Each cell records PCMCI+ (ParCorr by default) TPR/FDR/SHD. Three decomposition
methods are compared:

* dcd_auto        : original DCD, variance-max period + STL (period=None bug).
* harmonic_auto   : variance-max period + global harmonic regression.
* harmonic_oracle : true periods + harmonic regression (reference upper bound).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from stress_dgp import STRESS_FUNCS, COLS
from methods import residual_matrix, harmonic_matrix, discover, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47, 48, 49])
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
    parser.add_argument("--test", type=str, default="parcorr")
    parser.add_argument("--out", type=str, default="stress_results.csv")
    args = parser.parse_args()

    rows = []
    for factor in args.factors:
        func = STRESS_FUNCS[factor]
        for strength in args.strengths:
            for seed in args.seeds:
                df, gt, true_periods = func(args.n, seed=seed, strength=strength)
                matrices = {
                    "dcd_auto": residual_matrix(df, COLS, "auto", true_periods),
                    "harmonic_auto": harmonic_matrix(
                        df, COLS, "harmonic_auto", true_periods
                    ),
                    "harmonic_oracle": harmonic_matrix(
                        df, COLS, "harmonic_oracle", true_periods
                    ),
                }
                for method, data in matrices.items():
                    edges = discover(data, COLS, args.test)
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
            print(f"done {factor} strength={strength}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(args.out, index=False)

    print("\n=== mean FDR / FDR worst / mean SHD by factor x method ===")
    summary = results.groupby(["factor", "method"]).agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_worst=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
    )
    print(summary.round(3).to_string())
    print(f"\nsaved per-cell results to {args.out}")


if __name__ == "__main__":
    main()
