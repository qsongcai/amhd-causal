"""Two-stage nonparametric seasonal decomposition (local pilot).

Stage 1: estimate the instantaneous phase (period, drift, curvature) with a
fundamental chirp grid. The fundamental dominates, so this locates the phase.
Stage 2: fold the detrended series onto the cycle coordinate by that phase and
estimate the cycle shape with a periodic spline, capturing arbitrary harmonics
instead of truncating at a fixed harmonic order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline

from adaptive_chirp import _detrend
import semi_synthetic as S


def estimate_phase(y, n_harm=1):
    _, (p0, r, q), _ = S.multi_harmonic_fit(y, n_harm)
    return S.chirp_phase(p0, r, q, len(y)), (p0, float(r), float(q))


def nonparam_spline(z, u, M):
    """Periodic cubic spline through M cycle-bin means."""
    bin_id = np.minimum(np.floor(u * M), M - 1).astype(int)
    means = np.array([z[bin_id == b].mean() for b in range(M)])
    centers = np.arange(M) / M
    x = np.concatenate([centers, [1.0]])
    yv = np.concatenate([means, [means[0]]])
    return make_interp_spline(x, yv, k=3, bc_type="periodic")


def two_stage_residual(y, M=20, n_harm=1, phase_harm=3):
    _, z = _detrend(y)
    phase, par = estimate_phase(y, phase_harm)
    u = np.mod(phase / (2 * np.pi), 1.0)
    spl = nonparam_spline(z, u, M)
    return z - spl(u), par


def build_real_arm():
    n, r, q = 1000, 0.5, 2.0
    t = np.arange(n)
    comp = np.load("real_components.npz")
    shape = comp["shape14"]
    rng_e = np.random.RandomState(123)
    w = [rng_e.normal(size=n) for _ in range(6)]
    E = S.causal_chain(w, n)
    seasonal = [c for c in S.COLS if S.BASE_PERIODS[c] is not None]
    phase = {c: S.chirp_phase(S.BASE_PERIODS[c], r, q, n) for c in seasonal}
    real_term = {c: S.real_shape_value(shape, phase[c] / (2 * np.pi))
                 for c in seasonal}
    out = {}
    for k, col in enumerate(S.COLS):
        p0 = S.BASE_PERIODS[col]
        if p0 is None:
            trend = 0.15 if col == "x4" else 0.0
            out[col] = 10 + trend * t + E[k]
        else:
            out[col] = 10 + real_term[col] + E[k]
    return pd.DataFrame(out)


def main():
    df = build_real_arm()
    print("two-stage, H=3 phase, M adapted to period:")
    for col in ["x1", "x2", "x3", "x6"]:
        p0 = S.BASE_PERIODS[col]
        y = df[col].to_numpy(float)
        for M in (max(8, p0 // 2), p0, min(20, p0)):
            r, par = two_stage_residual(y, M, phase_harm=3)
            print(f"  {col} M={M}: par={par} sd={r.std():.3f} "
                  f"ac={S.lag1_ac(r):.3f} "
                  f"band={S.season_band_fraction(r,p0):.4f}")
        print()


if __name__ == "__main__":
    main()
