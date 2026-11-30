"""Local decomposition check of the multi-harmonic adaptive method on real
PRSA series (no tigramite needed). Uses a contiguous sub-window for speed."""
import sys
sys.path.insert(0, "PROJECT_ROOT/dcd_stress_harness")

import numpy as np
from real_data import load_site
from semi_synthetic import semi_adaptive_residual
from nonlinear_drift_check import lag1_ac, season_band_fraction

ROOT = "PROJECT_ROOT/uci_data/prsa2017/PRSA_Data_20130301-20170228"
PATH = f"{ROOT}/PRSA_Data_Aotizhongxin_20130301-20170228.csv"
CORE = ["PM2.5", "NO2", "O3", "TEMP", "PRES", "WSPM"]

df, station = load_site(PATH)
print("station:", station, "full length:", len(df))
NWIN = 4000
sub = df.iloc[:NWIN]

for col in CORE:
    y = sub[col].to_numpy(float)
    resid, par = semi_adaptive_residual(
        y, gate_harm=3, seed=7, K=100, return_params=True)
    print("\n=== %s ===" % col)
    if par is None:
        print("  gate FAILED (no significant season), only detrended")
    else:
        print("  gate passed; phase (p0,r,q)=%s; CV selected H=%s"
              % (par["phase"], par["H"]))
    print("  resid: sd=%.3f lag1_ac=%.3f band24_fraction=%.4f"
          % (resid.std(), lag1_ac(resid), season_band_fraction(resid, 24)))
    print("  raw  : sd=%.3f lag1_ac=%.3f band24_fraction=%.4f"
          % (y.std(), lag1_ac(y - y.mean()),
             season_band_fraction(y - y.mean(), 24)))
