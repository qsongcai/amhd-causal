"""S2 killer diagnosis: is the chirp gap an optimization problem or a model problem?

For each seed we compare:
  structural_oracle : true innovations (PCMCI upper bound).
  chirp_oracle      : chirp phase built from the TRUE (p0, rate), then a single
                      global linear OLS (best possible fit within the chirp class).
  chirp_auto        : existing curve_fit estimate, whose (p0, rate) we also record.

If chirp_oracle ~ structural_oracle but chirp_auto is worse, the bottleneck is
nonlinear optimization and a stable grid/profile search is the fix. If
chirp_oracle itself is poor, the chirp class absorbs innovation in finite samples
and a different approach is needed.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from stress_dgp import STRESS_FUNCS, COLS, _innovations, BASE_PERIODS
from methods import discover, metrics
from spectral import spectral_period
from chirp import _chirp_phase, _model, _detrend

N = 1000
SEEDS = range(45, 75)
TRUE_RATE = 0.5


def chirp_phase_oracle(n, p0, rate):
    t = np.arange(n)
    inst = p0 * (1.0 + rate * t / n)
    return 2.0 * np.pi * np.cumsum(1.0 / inst)


def chirp_oracle_resid(y, p0, rate):
    n = len(y)
    t = np.arange(n)
    phase = chirp_phase_oracle(n, p0, rate)
    D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ beta


def chirp_auto_params(y, hint):
    n = len(y)
    if hint is None:
        return None
    guess = [hint, 0.5, 1.0, 0.0, float(np.mean(y))]
    try:
        popt, _ = curve_fit(_model, np.arange(n), y, p0=guess, maxfev=20000)
        return popt
    except Exception:
        return None


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    rows = {k: [] for k in ["structural_oracle", "chirp_oracle", "chirp_auto"]}
    param_err = []
    for seed in SEEDS:
        df, gt, true_periods = funcs(N, seed)
        rng = np.random.RandomState(seed)
        E = np.column_stack(_innovations(rng, N))
        rows["structural_oracle"].append(
            metrics(discover(E, COLS, "parcorr"), gt))

        oracle_res = []
        auto_res = []
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            p0_true = BASE_PERIODS[col]
            if p0_true is None:
                # no seasonal component: plain detrending is the oracle
                oracle_res.append(_detrend(y))
                auto_res.append(_detrend(y))
                continue
            oracle_res.append(chirp_oracle_resid(y, p0_true, TRUE_RATE))
            hint = spectral_period(y)
            popt = chirp_auto_params(y, hint)
            if popt is None:
                auto_res.append(_detrend(y))
                param_err.append((col, np.nan, np.nan))
            else:
                p0_hat, rate_hat = popt[0], popt[1]
                resid = y - _model(np.arange(N), *popt)
                auto_res.append(resid)
                param_err.append((col, p0_hat - p0_true,
                                  rate_hat - TRUE_RATE))
        rows["chirp_oracle"].append(
            metrics(discover(np.column_stack(oracle_res), COLS, "parcorr"), gt))
        rows["chirp_auto"].append(
            metrics(discover(np.column_stack(auto_res), COLS, "parcorr"), gt))

    print("==== S2 diagnosis, 30 seeds ====")
    for k, v in rows.items():
        a = np.array(v)
        print("%-18s TPR=%.3f FDR=%.3f FDRp90=%.3f SHD=%.2f"
              % (k, a[:, 0].mean(), a[:, 1].mean(),
                 np.quantile(a[:, 1], 0.9), a[:, 2].mean()))

    errs = np.array([(p, r) for _, p, r in param_err if np.isfinite(p)])
    n_fail = sum(1 for _, p, _ in param_err if not np.isfinite(p))
    print("\n-- curve_fit parameter error (hat - true), seasonal vars --")
    print("converged: %d, failed: %d" % (len(errs), n_fail))
    if len(errs):
        print("p0   bias=%.3f median|.|=%.3f max|.|=%.3f"
              % (errs[:, 0].mean(), np.median(np.abs(errs[:, 0])),
                 np.max(np.abs(errs[:, 0]))))
        print("rate bias=%.3f median|.|=%.3f max|.|=%.3f"
              % (errs[:, 1].mean(), np.median(np.abs(errs[:, 1])),
                 np.max(np.abs(errs[:, 1]))))


if __name__ == "__main__":
    main()
