"""Feasibility of a phase-randomized surrogate gate for red-noise robustness.

Phase-randomized surrogates preserve the power spectrum (autocorrelation) but
destroy coherent phase structure. A deterministic chirp has coherent phase and
should explain materially more variance than any surrogate; a pure red-noise
process should sit inside the surrogate null distribution.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend

N = 1000
SEEDS = [45, 46]
K = 200


def phase_surrogates(z, K, rng):
    F = np.fft.rfft(z)
    mag = np.abs(F)
    out = []
    for _ in range(K):
        phases = rng.uniform(0, 2 * np.pi, len(F))
        S = mag * np.exp(1j * phases)
        S[0] = F[0]
        if len(z) % 2 == 0:
            S[-1] = F[-1]
        out.append(np.fft.irfft(S, len(z)))
    return out


def explained_coarse(w):
    base_rss = np.sum((w - w.mean()) ** 2)
    best = np.inf
    for p0 in np.arange(4.0, 61.0, 2.0):
        for rate in np.arange(0.0, 1.51, 0.1):
            t = np.arange(len(w))
            phase = 2 * np.pi * np.cumsum(
                1.0 / (p0 * (1.0 + rate * t / len(w))))
            D = np.column_stack([np.ones(len(w)), t,
                                 np.sin(phase), np.cos(phase)])
            beta, _, _, _ = np.linalg.lstsq(D, w, rcond=None)
            best = min(best, np.sum((w - D @ beta) ** 2))
    return (base_rss - best) / base_rss


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    for seed in SEEDS:
        df, _, _ = funcs(N, seed)
        rng = np.random.RandomState(1000 + seed)
        print("==== seed %d ====" % seed)
        print("var  true_p0  real_expl  null_p95  null_p99  p-value  decision")
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            _, z = _detrend(y)
            real = explained_coarse(z)
            null = np.array([explained_coarse(s)
                             for s in phase_surrogates(z, K, rng)])
            pval = (1 + np.sum(null >= real)) / (K + 1)
            decision = "season" if pval < 0.05 else "none"
            print("%s  %6s  %7.3f   %7.3f  %7.3f  %6.3f  %s"
                  % (col, str(BASE_PERIODS[col]), real,
                     np.quantile(null, 0.95), np.quantile(null, 0.99),
                     pval, decision))
        print()


if __name__ == "__main__":
    main()
