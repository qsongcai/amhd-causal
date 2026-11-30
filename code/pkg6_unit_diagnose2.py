"""Full worker-flow diagnosis for the suspected unit d=20, n_latent=2, c=100,
seed=46. Times each residual matrix and each PCMCI discover separately with
RSS after every stage, to decide whether the blow-up is the decomposition or
the PCMCI+ conditional-set search.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np

from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N, R, Q = 1000, 0.5, 2.0


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0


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


def main():
    d, n_latent, seed, client = 20, 2, 46, "100"
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    t0 = time.time()
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    print(f"make_data {time.time()-t0:.1f}s RSS={rss_mb():.0f}MB "
          f"gt_edges={len(gt)}")

    builders = [
        ("detrend", lambda: detrend_mat(df, cols)),
        ("adaptive", lambda: S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100)),
        ("shape", lambda: shape_oracle_mat(df, cols, meta, shape)),
    ]
    for name, build in builders:
        t0 = time.time()
        mat = build()
        print(f"[{name}] build {time.time()-t0:.1f}s RSS={rss_mb():.0f}MB")
        t0 = time.time()
        edges = discover(mat, cols, "parcorr")
        tpr, fdr, shd = metrics(edges, gt)
        print(f"[{name}] discover {time.time()-t0:.1f}s RSS={rss_mb():.0f}MB "
              f"edges={len(edges)} TPR={tpr:.3f} FDR={fdr:.3f} SHD={shd}")


if __name__ == "__main__":
    main()
