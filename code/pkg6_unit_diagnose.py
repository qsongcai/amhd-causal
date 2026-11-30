"""Diagnose one suspected slow unit: d=20, n_latent=2, client=100, seed=46.

Reports stage timings and RSS after each stage, and times the adaptive
decomposition column by column, to locate the data-dependent slow path and the
source of the abnormal memory growth.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np

from scale_dgp import make_scale_data
from adaptive_chirp import _detrend
import semi_synthetic as S


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0


def main():
    d, n_latent, client, seed = 20, 2, "100", 46
    raw = np.load(os.path.join(os.path.dirname(__file__), "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    shape, pool = elec[f"shape{client}"], elec[f"innov{client}"]

    t0 = time.time()
    df, gt, meta = make_scale_data(d, 1000, shape, pool, seed=seed,
                                  r=.5, q=2.0, n_latent=n_latent)
    print(f"make_data: {time.time()-t0:.1f}s RSS={rss_mb():.0f}MB edges={len(gt)}")
    cols = list(df.columns)

    # Column-by-column adaptive timing with cumulative RSS.
    t_start = time.time()
    for j, col in enumerate(cols):
        t0 = time.time()
        r = S.semi_adaptive_residual(df[col], gate_harm=3,
                                     seed=seed * 13 + j, K=100)
        print(f"col {j+1:2d} {col:4s}: {time.time()-t0:6.1f}s "
              f"RSS={rss_mb():7.0f}MB resid_sd={r.std():.2f}")
    print(f"adaptive total: {time.time()-t_start:.1f}s final RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
