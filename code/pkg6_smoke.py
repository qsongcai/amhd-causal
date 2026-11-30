"""Package 6 smoke test: scalability across d=12,16,20 (ParCorr).

One seed per dimension. Builds detrend-only, multi-harmonic adaptive, and shape
oracle residual matrices, reports TPR/FDR/SHD and separate decomposition and
PCMCI timings, so the scaling behavior and the decomposition advantage at high
dimension are observed before the full multi-seed run.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np
import pandas as pd

from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

N, R, Q, SEED, CLIENT = 1000, 0.5, 2.0, 45, "100"
DIMS = (12, 16, 20)


def shape_oracle_mat(df, cols, meta, shape):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            p0 = meta["periods"][j]
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            true_season = S.real_shape_value(shape, u)
            out.append(_detrend(y - true_season)[1])
        else:
            out.append(_detrend(y)[1])
    return np.column_stack(out)


def detrend_mat(df, cols):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])


def run_dim(d):
    shape, pool = ELEC[f"shape{CLIENT}"], ELEC[f"innov{CLIENT}"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=SEED, r=R, q=Q)
    cols = list(df.columns)
    print(f"\n===== d={d} GT edges={len(gt)} =====", flush=True)

    t0 = time.time()
    dm = detrend_mat(df, cols)
    t_det = time.time() - t0
    t0 = time.time()
    am = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=SEED * 13, K=100)
    t_ad_decomp = time.time() - t0
    t0 = time.time()
    sm = shape_oracle_mat(df, cols, meta, shape)
    t_sh = time.time() - t0

    rows = []
    for name, data, dt in (("detrend_only", dm, t_det),
                           ("multiharm_adaptive", am, t_ad_decomp),
                           ("shape_oracle", sm, t_sh)):
        t0 = time.time()
        tpr, fdr, shd = metrics(discover(data, cols, "parcorr"), gt)
        t_pcmci = time.time() - t0
        rows.append({"d": d, "method": name, "TPR": round(tpr, 3),
                     "FDR": round(fdr, 3), "SHD": round(shd, 1),
                     "decomp_s": round(dt, 1), "pcmci_s": round(t_pcmci, 1)})
        print(f"{name:18s} TPR={tpr:.3f} FDR={fdr:.3f} SHD={shd:.1f} "
              f"decomp={dt:.1f}s pcmci={t_pcmci:.1f}s", flush=True)
    return rows


def main():
    rows = []
    for d in DIMS:
        rows += run_dim(d)
    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
