"""Inspect the RSS surface around the true parameters to assess identifiability.

For the failing (rate=.25, x3) and the successful (rate=.5, x3) cases we scan
rate with p0 fixed at the true value, and scan p0 with rate fixed, reporting the
RSS relative to the minimum. A flat valley means weak identifiability.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS

N = 1000


def rss_at(y, p0, rate):
    """RSS of the chirp design at fixed (p0, rate)."""
    n = len(y)
    t = np.arange(n)
    inst = p0 * (1.0 + rate * t / n)
    phase = 2.0 * np.pi * np.cumsum(1.0 / inst)
    D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return np.sum((y - D @ beta) ** 2)


def main():
    for true_rate in (0.25, 0.5):
        df, _, _ = STRESS_FUNCS["S2_drifting"](N, 45, strength=true_rate)
        y = np.asarray(df["x3"], dtype=float)
        true_p0 = 15
        print("==== x3, true (p0=15, rate=%.2f) ====" % true_rate)

        print("-- scan rate with p0 fixed at 15 --")
        rss = [(r, rss_at(y, 15, r))
               for r in np.arange(0.0, 0.9, 0.05)]
        rmin = min(v for _, v in rss)
        for r, v in rss:
            mark = " <- TRUE" if abs(r - true_rate) < 0.001 else ""
            print("rate=%.2f  relRSS=%.4f%s" % (r, v - rmin, mark))

        print("-- scan p0 with rate fixed at %.2f --" % true_rate)
        rss = [(p, rss_at(y, p, true_rate))
               for p in np.arange(10.0, 20.0, 0.5)]
        rmin = min(v for _, v in rss)
        for p, v in rss:
            mark = " <- TRUE" if abs(p - 15) < 0.01 else ""
            print("p0=%.1f  relRSS=%.4f%s" % (p, v - rmin, mark))
        print()


if __name__ == "__main__":
    main()
