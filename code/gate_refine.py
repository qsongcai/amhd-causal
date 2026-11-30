"""Two diagnostics to finalize the gate on strong red noise (seed 46).

Part 1: precise p-values with K=500 surrogates.
Part 2: split-sample parameter stability. A genuine global chirp gives
consistent (p0, rate) across the first and second halves; a red-noise overfit
chases random segments and gives inconsistent local parameters.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _chirp_fit


def fine_search(y):
    base_rss, _ = _detrend(y)
    best_rss, bp, br = np.inf, None, None
    for p0 in np.arange(4.0, 61.0, 2.0):
        for rate in np.arange(0.0, 1.51, 0.1):
            rss, _ = _chirp_fit(y, p0, rate)
            if rss < best_rss:
                best_rss, bp, br = rss, p0, rate
    for p0 in np.arange(max(4.0, bp - 2.0), bp + 2.001, 0.25):
        for rate in np.arange(max(0.0, br - 0.1), br + 0.101, 0.02):
            rss, _ = _chirp_fit(y, p0, rate)
            if rss < best_rss:
                best_rss, bp, br = rss, p0, rate
    expl = (base_rss - best_rss) / base_rss
    return expl, bp, br


def phase_surrogates(z, K, rng):
    F = np.fft.rfft(z)
    mag = np.abs(F)
    out = []
    for _ in range(K):
        ph = rng.uniform(0, 2 * np.pi, len(F))
        S = mag * np.exp(1j * ph)
        S[0] = F[0]
        if len(z) % 2 == 0:
            S[-1] = F[-1]
        out.append(np.fft.irfft(S, len(z)))
    return out


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    N = 1000

    # Part 1: precise p-values
    df46, _, _ = funcs(N, 46)
    rng = np.random.RandomState(3000)
    print("== Part 1: precise p-values, seed 46, K=500 ==")
    for col in ["x3", "x4", "x5"]:
        y = np.asarray(df46[col], dtype=float)
        _, z = _detrend(y)
        real, _, _ = fine_search(y)
        null = np.array([fine_search(s)[0]
                         for s in phase_surrogates(z, 500, rng)])
        pval = (1 + np.sum(null >= real)) / 501
        print("%s true_p0=%s real=%.3f null_p99=%.3f p=%.4f"
              % (col, str(BASE_PERIODS[col]), real,
                 np.quantile(null, .99), pval))

    # Part 2: split-sample parameter stability
    print("\n== Part 2: split-sample (p0, rate), first half vs second half ==")
    for seed in (45, 46):
        df, _, _ = funcs(N, seed)
        print("-- seed %d --" % seed)
        print("var true_p0  full(p0,rate)   first_half      second_half")
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            _, fp0, fr = fine_search(y)
            _, p0a, ra = fine_search(y[:N // 2])
            _, p0b, rb = fine_search(y[N // 2:])
            print("%s %5s  (%5.2f,%4.2f)   (%5.2f,%4.2f)  (%5.2f,%4.2f)"
                  % (col, str(BASE_PERIODS[col]), fp0, fr, p0a, ra, p0b, rb))
        print()


if __name__ == "__main__":
    main()
