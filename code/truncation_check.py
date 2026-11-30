"""Decisive truncation control.

Three seasonal shapes through the same causal machinery (Gaussian pool):
  real   : full real shape (higher harmonics h>3 remain after a 3-harm oracle);
  trunc3 : real shape rebuilt from its first 3 harmonics (3-harm oracle exact);
  sin1   : fundamental only (single-harm oracle, equivalent to the original DGP).
If trunc3 clears the false edges, the high-frequency residual is the cause.
"""

import numpy as np

import semi_synthetic as S
from adaptive_chirp import _detrend

comp = np.load("real_components.npz")
shape = comp["shape14"]
gauss = np.random.RandomState(2026).normal(size=7304)


def truncate(s, H):
    C = np.fft.rfft(s)
    C2 = np.zeros_like(C)
    C2[1:H + 1] = C[1:H + 1]
    out = np.fft.irfft(C2, len(s))
    return (out - out.mean()) / out.std()


shape3 = truncate(shape, 3)
sin1 = truncate(shape, 1)

for name, sh, H in [("real", shape, 3), ("trunc3", shape3, 3),
                    ("sin1", sin1, 1)]:
    df = S.make_semi(1000, sh, gauss, 45, .5, 2)
    print(f"--- {name} (oracle H={H}) ---")
    for col in ["x1", "x2", "x3", "x6"]:
        p0 = S.BASE_PERIODS[col]
        y = df[col].to_numpy(float)
        r = S.oracle_resid(y, p0, .5, 2, H)
        print(f"  {col}: sd={r.std():.3f} ac={S.lag1_ac(r):.3f} "
              f"band={S.season_band_fraction(r,p0):.4f}")
