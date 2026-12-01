"""Parallel smoke test: state-space seasonal model vs adaptive multi-harmonic.

Strongest-opponent configuration. The state-space model receives the true
seasonal period and uses a stochastic seasonal component, so it can track a
slowly changing season. Non-seasonal variables use a local level only. The
comparison uses n_latent=0 to isolate the decomposition layer, d=12, five
seeds, and drift rates r=0 and r=0.5. All pipelines run the same PCMCI+
(ParCorr, max_conds=4). DGP instances run in parallel and results are written
incrementally.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

from statsmodels.tsa.statespace.structural import UnobservedComponents

from methods import discover, metrics
from adaptive_chirp import _detrend
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
SHAPE = np.asarray(_raw["shape100"])
POOL_INNOV = np.asarray(_raw["innov100"])
_raw.close()

D, N, Q, NLATENT = 12, 1000, 2.0, 0
SEEDS = (45, 46, 47, 48, 49)
RATES = (0.0, 0.5)
MAX_CONDS = 4
OUT_CSV = "ss_smoke.csv"


def statespace_matrix(df, cols, meta):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        try:
            if j in meta["periods"]:
                model = UnobservedComponents(
                    y, level="local level", seasonal=meta["periods"][j])
            else:
                model = UnobservedComponents(y, level="local level")
            resid = np.asarray(model.fit(disp=False).resid)
        except Exception as exc:  # pragma: no cover - fallback only
            print(f"  UC failed on {col}: {exc}; fallback to detrend", flush=True)
            resid = _detrend(y)[1]
        out.append(resid)
    return np.column_stack(out)


def detrend_matrix(df, cols):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])


def worker(task):
    r, seed = task
    df, gt, meta = make_scale_data(
        D, N, SHAPE, POOL_INNOV, seed=seed, r=r, q=Q, n_latent=NLATENT)
    cols = list(df.columns)
    builders = {
        "detrend": lambda: detrend_matrix(df, cols),
        "adaptive": lambda: S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100),
        "statespace": lambda: statespace_matrix(df, cols, meta),
    }
    rows = []
    for mname, build in builders.items():
        t0 = time.time()
        mat = build()
        tpr, fdr, shd = metrics(
            discover(mat, cols, "parcorr", max_conds=MAX_CONDS), gt)
        rows.append({"r": r, "seed": seed, "method": mname,
                     "TPR": round(tpr, 3), "FDR": round(fdr, 3),
                     "SHD": shd, "n_gt": len(gt),
                     "seconds": round(time.time() - t0, 1)})
    print(f"finished r={r} seed={seed}", flush=True)
    return rows


def main():
    tasks = [(r, s) for r in RATES for s in SEEDS]
    print("total DGP instances=%d" % len(tasks), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(min(10, len(tasks))) as pool:
        for nested in pool.imap_unordered(worker, tasks):
            pd.DataFrame(nested).to_csv(OUT_CSV, mode="a", header=header,
                                        index=False)
            header = False
            done += 1
            print("written %d/%d" % (done, len(tasks)), flush=True)

    df = pd.read_csv(OUT_CSV)
    pd.set_option("display.max_rows", 100)
    print("\n=== per-run rows ===")
    print(df.sort_values(["r", "seed", "method"]).to_string(index=False))
    print("\n=== mean by rate and method ===")
    print(df.groupby(["r", "method"])[["TPR", "FDR", "SHD"]].mean().round(3))
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
