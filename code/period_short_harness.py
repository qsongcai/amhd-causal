"""GPU short-period extension: p=4..7 to locate the actual Nyquist boundary.

Reuses the worker and DGP from period_boundary_harness; only the period grid and
output file differ, so the already-completed p=8..30 results are not rerun.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

import period_boundary_harness as PB

PERIODS = (4, 5, 6, 7)
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 60))


def build_tasks():
    return [(p, s, c) for p in PERIODS
            for c in CLIENTS for s in SEEDS]


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(PB.worker, tasks, chunksize=1)
    out = pd.DataFrame([r for unit in nested for r in unit])
    out.to_csv("period_boundary_short.csv", index=False)
    summ = out.groupby(["p", "method"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved period_boundary_short.csv")


if __name__ == "__main__":
    main()
