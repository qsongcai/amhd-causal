"""Baseline diagnosis: period strategy x CI test over many independent seeds.

Example
-------
python run_baseline.py --n 1000 --seeds 45 46 47 48 49 \
    --strategies oracle auto fixed --tests parcorr
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from dgp import GENERATORS
from methods import residual_matrix, discover, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-vars", type=int, default=6)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47, 48, 49])
    parser.add_argument(
        "--strategies", nargs="+", default=["oracle", "auto", "fixed"]
    )
    parser.add_argument("--tests", nargs="+", default=["parcorr"])
    parser.add_argument("--tau-max", type=int, default=2)
    parser.add_argument("--fixed-period", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sig-samples", type=int, default=200)
    parser.add_argument("--out", type=str, default="baseline_results.csv")
    args = parser.parse_args()

    gen = GENERATORS[args.n_vars]
    cols = [f"x{k}" for k in range(1, args.n_vars + 1)]
    rows = []

    for seed in args.seeds:
        df, ground_truth, true_periods = gen(args.n, seed=seed)
        for strategy in args.strategies:
            data = residual_matrix(
                df,
                cols,
                strategy,
                true_periods,
                fixed_period=args.fixed_period,
            )
            for test in args.tests:
                t0 = time.time()
                edges = discover(
                    data,
                    cols,
                    test,
                    tau_max=args.tau_max,
                    workers=args.workers,
                    sig_samples=args.sig_samples,
                )
                tpr, fdr, shd = metrics(edges, ground_truth)
                rows.append(
                    {
                        "seed": seed,
                        "strategy": strategy,
                        "test": test,
                        "n": args.n,
                        "TPR": tpr,
                        "FDR": fdr,
                        "SHD": shd,
                        "n_edges": len(edges),
                        "time_s": round(time.time() - t0, 2),
                    }
                )
                print(
                    f"seed={seed} {strategy:6s} {test:7s} "
                    f"TPR={tpr:.3f} FDR={fdr:.3f} SHD={shd} "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )

    results = pd.DataFrame(rows)
    results.to_csv(args.out, index=False)

    print("\n=== summary over seeds (mean / p90 / worst) ===")
    summary = results.groupby(["strategy", "test"]).agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_p90=("FDR", lambda x: np.quantile(x, 0.9)),
        FDR_worst=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
        SHD_worst=("SHD", "max"),
    )
    print(summary.round(3).to_string())
    print(f"\nsaved per-seed results to {args.out}")


if __name__ == "__main__":
    main()
