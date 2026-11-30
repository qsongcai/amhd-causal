"""Test the boundary-jump hypothesis for short-period false edges.

1. Residual autocorrelation/band for every variable under the real shape.
2. Average the x6 oracle residual aligned to the within-cycle phase: a spike
   near phase 0 indicates a boundary artifact.
3. Repeat with a periodicized shape whose endpoints are forced to join.
"""

import numpy as np

import semi_synthetic as S
from adaptive_chirp import _detrend

n, r, q, seed = 1000, 0.5, 2.0, 45
comp = np.load("real_components.npz")
shape = comp["shape14"]
gauss = np.random.RandomState(2026).normal(size=7304)


def periodicize(s):
    """Force endpoint continuity by subtracting a linear ramp."""
    m = len(s)
    ramp = np.linspace(0, s[-1] - s[0], m)
    out = s - ramp
    return (out - out.mean()) / out.std()


def all_residuals(shape):
    df = S.make_semi(n, shape, gauss, seed, r, q)
    R = []
    for col in S.COLS:
        y = df[col].to_numpy(float)
        p0 = S.BASE_PERIODS[col]
        if p0 is None:
            R.append(_detrend(y)[1])
        else:
            R.append(S.oracle_resid(y, p0, r, q, 3))
    return np.column_stack(R)


for name, sh in [("raw shape", shape), ("periodic shape", periodicize(shape))]:
    R = all_residuals(sh)
    print(f"--- {name} ---")
    for j, col in enumerate(S.COLS):
        p0 = S.BASE_PERIODS[col]
        band = (S.season_band_fraction(R[:, j], p0)
                if p0 else float("nan"))
        print(f"  {col}: ac={S.lag1_ac(R[:,j]):.3f} band={band:.4f} "
              f"sd={R[:,j].std():.3f}")

# boundary-aligned residual for x6 with the raw shape
df = S.make_semi(n, shape, gauss, seed, r, q)
y = df["x6"].to_numpy(float)
phase = S.chirp_phase(12, r, q, n)
u = np.mod(phase / (2 * np.pi), 1.0)
res = S.oracle_resid(y, 12, r, q, 3)
bins = np.floor(u * 12).astype(int)
profile = np.array([res[bins == b].mean() for b in range(12)])
print("\nx6 residual mean by within-cycle bin (raw shape):",
      np.round(profile, 3))
print("max |bin mean|=%.3f vs overall residual sd=%.3f"
      % (np.abs(profile).max(), res.std()))
