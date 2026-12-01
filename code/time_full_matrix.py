"""Time a full 12-variable adaptive matrix, cold start in a fresh process."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np

from scale_dgp import make_scale_data
import semi_synthetic as S

raw = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "elec_components.npz"))
shape, pool = np.asarray(raw["shape100"]), np.asarray(raw["innov100"])
raw.close()

df, gt, meta = make_scale_data(12, 1000, shape, pool, seed=45, r=0.5,
                               q=2.0, n_latent=0)
cols = list(df.columns)
t0 = time.time()
mat = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=45 * 13, K=100)
print(f"full 12-variable adaptive matrix: {time.time()-t0:.1f}s "
      f"(previous cold-start was about 850s)")
print("cache size (grid points):", len(S._BASIS_CACHE))
