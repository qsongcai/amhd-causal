"""Locate DCD's finite-sample failure region along innovation noise and AR.

The DCD DGP is run on a grid of innovation standard deviations and x4
autoregressive coefficients. Oracle periods are used so the decomposition
cannot confound the diagnosis. Each cell aggregates over several seeds and
reports mean and worst-case FDR.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from dgp import make_6var_configurable
from methods import residual_matrix, discover, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47, 48, 49])
    parser.add_argument(
        "--innov-grid", type=float, nargs="+", default=[0.1, 0.3, 0.5, 1.0]
    )
    parser.add_argument("--ar-grid", type=float, nargs="+", default=[0.8, 0.5, 0.2])
    parser.add_argument("--tests", nargs="+", default=["parcorr"])
    parser.add_argument("--out", type=str, default="inertia_scan.csv")
    args = parser.parse_args()

    cols = ["x1", "x2", "x3", "x4", "x5", "x6"]
    rows = []

    for innov in args.innov_grid:
        for ar in args.ar_grid:
            for test in args.tests:
                tprs, fdrs, shds = [], [], []
                for seed in args.seeds:
                    df, gt, true_periods = make_6var_configurable(
                        args.n, seed=seed, innov_sd=innov, ar4=ar
                    )
                    data = residual_matrix(df, cols, "oracle", true_periods)
                    edges = discover(data, cols, test)
                    tpr, fdr, shd = metrics(edges, gt)
                    tprs.append(tpr)
                    fdrs.append(fdr)
                    shds.append(shd)
                rows.append(
                    {
                        "innov_sd": innov,
                        "ar4": ar,
                        "test": test,
                        "TPR_mean": round(np.mean(tprs), 3),
                        "FDR_mean": round(np.mean(fdrs), 3),
                        "FDR_worst": round(np.max(fdrs), 3),
                        "SHD_mean": round(np.mean(shds), 2),
                    }
                )
                print(
                    f"innov={innov:.1f} ar={ar:.1f} {test:7s} "
                    f"TPR={np.mean(tprs):.3f} FDR={np.mean(fdrs):.3f} "
                    f"FDR_worst={np.max(fdrs):.3f} SHD={np.mean(shds):.2f}",
                    flush=True,
                )

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nsaved grid to {args.out}")


if __name__ == "__main__":
    main()
