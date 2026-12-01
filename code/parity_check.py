"""Parity check: cached (new) vs original lstsq (old) adaptive residual."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import _semi_old as old
import semi_synthetic as new
from scale_dgp import make_scale_data

raw = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "electricity_data", "elec_components.npz"))
shape = np.asarray(raw["shape100"])
pool = np.asarray(raw["innov100"])
raw.close()

configs = [(45, 0.5, 0), (47, 0.0, 2), (49, 1.5, 0)]
worst_resid = 0.0
mismatches = []
total = 0
gate_fail = 0
for seed, r, n_latent in configs:
    df, gt, meta = make_scale_data(12, 1000, shape, pool, seed=seed, r=r,
                                  q=2.0, n_latent=n_latent)
    cols = list(df.columns)
    for j, col in enumerate(cols):
        total += 1
        ro, po = old.semi_adaptive_residual(
            df[col], gate_harm=3, seed=seed * 13 + j, K=100,
            return_params=True)
        rn, pn = new.semi_adaptive_residual(
            df[col], gate_harm=3, seed=seed * 13 + j, K=100,
            return_params=True)
        if po is None:
            gate_fail += 1
        if (po is None) != (pn is None):
            mismatches.append((col, "gate decision", po, pn))
            continue
        if po is not None and (po["phase"] != pn["phase"] or po["H"] != pn["H"]):
            mismatches.append((col, "params", po, pn))
        d = float(np.max(np.abs(ro - rn)))
        worst_resid = max(worst_resid, d)

print(f"compared {total} variables across {len(configs)} configs; "
      f"gate-failed (detrend) variables={gate_fail}")
print(f"parameter/decision mismatches={len(mismatches)}")
for m in mismatches:
    print("  MISMATCH", m)
print(f"worst max-abs residual difference = {worst_resid:.3e}")
print("PARITY:", len(mismatches) == 0 and worst_resid < 1e-9)
