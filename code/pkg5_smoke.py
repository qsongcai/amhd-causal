"""Package 5 smoke test: nonlinear chain with ParCorr versus CMIknn.

One seed, production backbone (n=1000, r=0.5, q=2, BASE_PERIODS). Builds three
residual matrices (detrend-only, multi-harmonic adaptive, shape oracle) and runs
both CI tests, reporting metrics and wall-clock time. CMIknn uses workers=1 so
the timing extrapolates directly to the 24-process production pool.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np
import pandas as pd

from stress_dgp import GT6, BASE_PERIODS, COLS
from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from nonlinear_chain import nonlinear_causal_chain
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

N, R, Q, SEED, CLIENT = 1000, 0.5, 2.0, 45, "100"


def make_nl(kind):
    shape, pool = ELEC[f"shape{CLIENT}"], ELEC[f"innov{CLIENT}"]
    rng = np.random.RandomState(SEED)
    t = np.arange(N)
    w = [S.bootstrap_innovations(pool, N, rng) for _ in range(6)]
    E = nonlinear_causal_chain(w, N, kind)
    out = {}
    for k, col in enumerate(COLS):
        e = E[k]
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out[col] = 10 + (0.15 * t if col == "x4" else 0) + e
        else:
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            out[col] = 10 + S.real_shape_value(shape, u) + e
    return pd.DataFrame(out), shape


def shape_oracle_mat(df, shape):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
            continue
        phase = chirp_phase(p0, R, Q, N)
        u = phase / (2 * np.pi)
        true_season = S.real_shape_value(shape, u)
        out.append(_detrend(y - true_season)[1])
    return np.column_stack(out)


def detrend_mat(df):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in COLS])


def main():
    df, shape = make_nl("mix")
    mats = {
        "detrend_only": detrend_mat(df),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, gate_harm=3, seed=SEED * 13, K=100),
        "shape_oracle": shape_oracle_mat(df, shape),
    }
    rows = []
    for mname, data in mats.items():
        for test in ("parcorr", "cmiknn"):
            t0 = time.time()
            tpr, fdr, shd = metrics(
                discover(data, COLS, test, workers=1, sig_samples=200), GT6)
            dt = time.time() - t0
            rows.append({"matrix": mname, "test": test, "TPR": round(tpr, 3),
                         "FDR": round(fdr, 3), "SHD": round(shd, 2),
                         "seconds": round(dt, 1)})
            print(f"{mname:18s} {test:8s} TPR={tpr:.3f} FDR={fdr:.3f} "
                  f"SHD={shd:.2f} time={dt:.1f}s", flush=True)
    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
