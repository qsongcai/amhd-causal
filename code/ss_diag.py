"""Single-instance step-by-step timing to locate the bottleneck."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np

from statsmodels.tsa.statespace.structural import UnobservedComponents

from methods import discover, metrics
from adaptive_chirp import _detrend
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
SHAPE = np.asarray(raw["shape100"])
POOL_INNOV = np.asarray(raw["innov100"])
raw.close()


def stamp(msg, t0):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)


def main():
    t0 = time.time()
    r, seed = 0.5, 45
    df, gt, meta = make_scale_data(
        12, 1000, SHAPE, POOL_INNOV, seed=seed, r=r, q=2.0, n_latent=0)
    cols = list(df.columns)
    stamp(f"data built: seasonal vars={int(meta['is_season'].sum())} n_gt={len(gt)}", t0)

    for name, build in [
        ("detrend", lambda: np.column_stack(
            [_detrend(df[c].to_numpy(float))[1] for c in cols])),
        ("adaptive", lambda: S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100)),
    ]:
        t1 = time.time()
        mat = build()
        stamp(f"{name} matrix built in {time.time()-t1:.1f}s", t0)
        t1 = time.time()
        edges = discover(mat, cols, "parcorr", max_conds=4)
        tpr, fdr, shd = metrics(edges, gt)
        stamp(f"{name} discover {time.time()-t1:.1f}s -> TPR={tpr:.3f} FDR={fdr:.3f} SHD={shd}", t0)

    t1 = time.time()
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            model = UnobservedComponents(y, level="local level",
                                         seasonal=meta["periods"][j])
        else:
            model = UnobservedComponents(y, level="local level")
        out.append(np.asarray(model.fit(disp=False).resid))
    ssmat = np.column_stack(out)
    stamp(f"statespace matrix built in {time.time()-t1:.1f}s", t0)
    t1 = time.time()
    edges = discover(ssmat, cols, "parcorr", max_conds=4)
    tpr, fdr, shd = metrics(edges, gt)
    stamp(f"statespace discover {time.time()-t1:.1f}s -> TPR={tpr:.3f} FDR={fdr:.3f} SHD={shd}", t0)
    stamp("done", t0)


if __name__ == "__main__":
    main()
