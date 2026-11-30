"""Feasibility check for a misspecification bias bound (chirp vs fixed basis).

We treat the true drifting season s0(t;r) as a deterministic function and
project it onto the WRONG fixed-period harmonic subspace. The residual is the
irreducible deterministic mismatch d(t); its L2 energy is the projection
distance B_mis(r). We check that B_mis is computable, monotone in the drift
rate, and equals zero exactly when the model class is correctly specified.
"""

from __future__ import annotations

import numpy as np

N = 4000
T = np.arange(N)


def chirp_season(p0, rate):
    inst = p0 * (1.0 + rate * T / N)
    phase = 2.0 * np.pi * np.cumsum(1.0 / inst)
    return np.sin(phase)


def fixed_design(p_fix):
    return np.column_stack([
        np.ones(N), T,
        np.sin(2 * np.pi * T / p_fix), np.cos(2 * np.pi * T / p_fix),
    ])


def project_distance(design, target):
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    return np.sqrt(np.mean(resid ** 2)), resid


def main():
    p0 = 15
    print("True chirp base p0=%d, wrong fixed basis at p_fix=p0" % p0)
    print("%6s %10s %10s" % ("rate", "B_mis", "B_rel_amp"))
    for rate in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        s0 = chirp_season(p0, rate)
        b, _ = project_distance(fixed_design(p0), s0)
        print("%6.2f %10.4f %10.4f" % (rate, b, b / np.sqrt(np.mean(s0 ** 2))))

    # Correct model class: projecting the chirp onto its own true shape gives 0.
    s0 = chirp_season(p0, 0.5)
    dcorrect = np.column_stack([np.ones(N), s0])
    bc, _ = project_distance(dcorrect, s0)
    print("correct-shape projection distance (should be ~0): %.2e" % bc)

    # Wrong basis but with a data-selected period (best single fixed period).
    best = None
    for p_fix in range(8, 30):
        b, _ = project_distance(fixed_design(p_fix), s0)
        if best is None or b < best[0]:
            best = (b, p_fix)
    print("best fixed period=%d gives B_mis=%.4f (still nonzero at r=0.5)"
          % (best[1], best[0]))


if __name__ == "__main__":
    main()
