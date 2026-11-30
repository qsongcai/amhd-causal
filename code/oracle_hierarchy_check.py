"""Local validation of the oracle hierarchy (no tigramite).

Compares residual quality across the strictness ladder on the electricity
semi-synthetic series:
  shape_oracle (true shape, true phase)            <- strictest upper bound
  phase_oracle_cvH (true phase, CV picks H)
  phase_oracle_H3 (true phase, fixed H=3)          <- current multiharm_oracle
  adaptive (everything data-driven)
"""
import sys
sys.path.insert(0, "PROJECT_ROOT/dcd_stress_harness")

import numpy as np
import semi_synthetic as S
from stress_dgp import BASE_PERIODS, COLS
from nonlinear_drift_check import lag1_ac, season_band_fraction

NPZ = "PROJECT_ROOT/electricity_data/elec_components.npz"
raw = np.load(NPZ)
shape, pool = np.asarray(raw["shape100"]), np.asarray(raw["innov100"])
raw.close()

n, r, q, seed = 1000, 0.5, 2.0, 45
df = S.make_semi(n, shape, pool, seed, r, q)
seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]

for col in seasonal:
    y = df[col].to_numpy(float)
    p0 = BASE_PERIODS[col]
    r_so = S.shape_oracle_resid(y, shape, p0, r, q)
    r_cv = S.phase_oracle_cvH_resid(y, p0, r, q)
    r_h3 = S.oracle_resid(y, p0, r, q, 3)
    r_ad = S.semi_adaptive_residual(y, gate_harm=3, seed=seed * 13, K=100)
    print("\n=== %s (p0=%d) ===" % (col, p0))
    print("  %-16s %7s %8s %12s" % ("method", "resid_sd", "lag1_ac", "band_frac"))
    for name, rr in [("shape_oracle", r_so), ("phase_oracle_cvH", r_cv),
                     ("phase_oracle_H3", r_h3), ("adaptive", r_ad)]:
        print("  %-16s %7.3f %8.3f %12.4f"
              % (name, rr.std(), lag1_ac(rr), season_band_fraction(rr, p0)))
