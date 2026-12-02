"""P1 GP runner for E7: generate GP-chirp residual matrices in the chirpgp
environment and persist them as npz files for the dcd environment to score.

The GP fit is run on the E1 off-grid, E3 piecewise, and E5 common designs at
n=1000. Each fit reports whether the state-space calibration succeeded, so the
documented model-mismatch behavior on piecewise signals can be quantified
rather than assumed.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

import p1_dgp as P
from gp_chirp import gp_chirp_fit

OUT_DIR = "gp_resid"
N = 1000
DESIGNS = ("E1_offgrid", "E3_piecewise", "E5_common")


def worker(task):
    design, seed = task
    df, meta = P.P1_FUNCS[design](N, seed=seed, gaussian=True)
    cols = list(df.columns)
    resids, success, freq_end = [], 0, []
    for c in cols:
        r, info = gp_chirp_fit(df[c].to_numpy(float))
        resids.append(r)
        success += int(info["success"])
        if info["freq"] is not None:
            freq_end.append(float(np.asarray(info["freq"])[-1]))
        else:
            freq_end.append(np.nan)
    mat = np.column_stack(resids)
    out = os.path.join(OUT_DIR, f"{design}_s{seed}.npz")
    np.savez_compressed(out, resid=mat, cols=np.asarray(cols),
                        success=success, freq_end=np.asarray(freq_end))
    return {"design": design, "seed": seed, "success": success}


def build_tasks():
    n_seed = int(os.environ.get("GP_SEED", "24"))
    return [(design, seed) for design in DESIGNS for seed in range(n_seed)]


def main():
    n_workers = int(os.environ.get("GP_WORKERS", "16"))
    os.makedirs(OUT_DIR, exist_ok=True)
    tasks = build_tasks()
    print("total GP units=%d workers=%d" % (len(tasks), n_workers), flush=True)
    rows = []
    with Pool(n_workers) as pool:
        for i, row in enumerate(pool.imap_unordered(worker, tasks), 1):
            rows.append(row)
            print("unit %d/%d done" % (i, len(tasks)), flush=True)
    print(pd.DataFrame(rows).groupby("design").success.describe())
    print("saved to", OUT_DIR)


if __name__ == "__main__":
    main()
