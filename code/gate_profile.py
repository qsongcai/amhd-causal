"""Profile one variable's adaptive decomposition, step by step."""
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
# pick a seasonal variable
j = next(iter(meta["periods"]))
col = df.columns[j]
y = df[col].to_numpy(float)
print(f"profiling {col} (seasonal p0={meta['periods'][j]}) n={len(y)}")

t0 = time.time()
_, z = S._detrend(y)
print(f"detrend: {time.time()-t0:.2f}s")

t0 = time.time()
real_expl = S.multi_harmonic_explained(y, 3)
print(f"real explained: {time.time()-t0:.2f}s -> {real_expl:.4f}")

t0 = time.time()
rng = np.random.RandomState(0)
surr = S._phase_surrogates(z, 100, rng)
print(f"build 100 surrogates: {time.time()-t0:.2f}s")

t0 = time.time()
null = [S.multi_harmonic_explained(s, 3) for s in surr]
print(f"100 surrogate explained: {time.time()-t0:.2f}s")

t0 = time.time()
_, phase_params, _ = S.multi_harmonic_fit(y, 3, S.FINE_Q)
print(f"fine fit: {time.time()-t0:.2f}s -> {phase_params}")

t0 = time.time()
H, _ = S.blocked_cv_h(y, phase_params, 5)
print(f"blocked CV: {time.time()-t0:.2f}s -> H={H}")
