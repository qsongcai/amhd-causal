"""Localize the structural difference that makes the semi-synthetic oracle
produce false edges.

Checks:
  1. boundary continuity of the real shape template (STL cycles may not join);
  2. spectrum of the oracle residual under the real shape, Gaussian pool;
  3. same construction with a clean sinusoidal shape, isolating the season.
"""

import numpy as np

import semi_synthetic as S
from adaptive_chirp import _detrend

ANNUAL = 1461
shape14, _ = S.load_real(14)
print("real shape: first=%.3f last=%.3f boundary jump=%.3f"
      % (shape14[0], shape14[-1], shape14[0] - shape14[-1]))

gauss = np.random.RandomState(2026).normal(size=7304)
sin_shape = np.sin(2 * np.pi * np.arange(ANNUAL) / ANNUAL)
sin_shape = sin_shape / sin_shape.std()


def residual_peaks(shape, col="x1"):
    df = S.make_semi(1000, shape, gauss, 45, .5, 2)
    p0 = S.BASE_PERIODS[col]
    y = df[col].to_numpy(float)
    r = S.oracle_resid(y, p0, .5, 2, 3)
    r = r - r.mean()
    P = np.abs(np.fft.rfft(r)) ** 2
    freqs = np.fft.rfftfreq(len(r))
    top = np.argsort(P)[::-1][:5]
    peaks = [(round(1 / freqs[k], 1), round(P[k] / P.sum(), 3))
             for k in top if freqs[k] > 0]
    return r, peaks


for name, shape in [("real shape", shape14), ("sin shape", sin_shape)]:
    r, peaks = residual_peaks(shape)
    print(f"\n{name}: x1 oracle resid sd={r.std():.3f} ac={S.lag1_ac(r):.3f}")
    print("top periodogram peaks (period, power):", peaks)
