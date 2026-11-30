"""Local STL baseline check (no tigramite needed).

Compares residual quality on the S2 drifting-chirp DGP at the representative
condition n=1000, rate=0.5, seed=45. Five decompositions:
  detrend, fixed harmonic (auto period), STL (auto period),
  adaptive chirp, oracle chirp.
The STL and harmonic variants use the SAME variance-maximization period, so the
contrast isolates the decomposition method rather than period selection.
"""

from __future__ import annotations

import numpy as np
from statsmodels.tsa.seasonal import STL

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import adaptive_chirp_matrix


def detrend(y):
    t = np.arange(len(y))
    D = np.column_stack([np.ones_like(t), t])
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


def harmonic_resid(series, period):
    t = np.arange(len(series))
    cols = [np.ones_like(t), t]
    if period is not None:
        cols += [np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)]
    D = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(D, series, rcond=None)
    return series - D @ b


def auto_period(series, cands=range(4, 61)):
    """Variance-maximization period, the DCD find_optimal_stl_period logic."""
    y = np.asarray(series, float)
    t = np.arange(len(y))
    best, best_v = None, -np.inf
    for p in cands:
        D = np.column_stack([np.sin(2 * np.pi * t / p),
                             np.cos(2 * np.pi * t / p)])
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        v = np.var(D @ b)
        if v > best_v:
            best_v, best = v, p
    return best


def oracle_chirp_resid(y, p0, rate, n):
    t = np.arange(n)
    inst = p0 * (1 + rate * t / n)
    phase = 2 * np.pi * np.cumsum(1.0 / inst)
    D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


def lag1_ac(x):
    x = x - x.mean()
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))


def season_band_fraction(resid, base_period):
    """Fraction of residual power in the base-period band (+-20%)."""
    r = detrend(np.asarray(resid, float))
    n = len(r)
    freqs = np.fft.rfftfreq(n)
    P = np.abs(np.fft.rfft(r)) ** 2
    m = (freqs >= 1.0 / (base_period * 1.2)) & \
        (freqs <= 1.0 / (base_period * 0.8))
    return float(P[m].sum() / P.sum())


def main():
    n, rate, seed = 1000, 0.5, 45
    df, _, _ = STRESS_FUNCS["S2_drifting"](n, seed, strength=rate)

    resids = {k: {} for k in
              ["detrend", "harmonic", "stl", "stl_oracle",
               "adaptive", "oracle"]}
    for col in COLS:
        y = np.asarray(df[col], float)
        p0 = BASE_PERIODS[col]
        p_auto = auto_period(y)

        resids["detrend"][col] = detrend(y)
        resids["harmonic"][col] = harmonic_resid(y, p_auto)
        resids["stl"][col] = np.asarray(
            STL(y, period=p_auto, robust=True).fit().resid)
        if p0 is None:
            resids["stl_oracle"][col] = detrend(y)
        else:
            resids["stl_oracle"][col] = np.asarray(
                STL(y, period=p0, robust=True).fit().resid)
        if p0 is None:
            resids["oracle"][col] = detrend(y)
        else:
            resids["oracle"][col] = oracle_chirp_resid(y, p0, rate, n)

    adaptive_mat = adaptive_chirp_matrix(df, COLS, seed=seed * 13, K=100)
    for j, col in enumerate(COLS):
        resids["adaptive"][col] = adaptive_mat[:, j]

    hdr = f"{'var':>4} {'baseP':>5} {'autoP':>5}  " + \
          " ".join(f"{k:>22}" for k in resids)
    print(hdr)
    print("metrics per method: sd / lag1ac / season-band power")
    seasonal_cols = [c for c in COLS if BASE_PERIODS[c] is not None]
    agg = {k: np.zeros(3) for k in resids}
    for col in COLS:
        p0 = BASE_PERIODS[col]
        line = f"{col:>4} {str(p0):>5} {str(auto_period(df[col])):>5}  "
        for k in resids:
            r = resids[k][col]
            sd = float(r.std())
            ac = lag1_ac(r)
            band = season_band_fraction(r, p0) if p0 is not None else np.nan
            line += f"{sd:7.3f} {ac:6.3f} {band:6.3f}   "
            if p0 is not None:
                agg[k] += np.array([sd, ac, band])
        print(line)

    print("\n=== mean over seasonal variables ===")
    m = len(seasonal_cols)
    for k in resids:
        sd, ac, band = agg[k] / m
        print(f"{k:>9}: sd={sd:.3f}  lag1ac={ac:.3f}  season-band={band:.4f}")


if __name__ == "__main__":
    main()
