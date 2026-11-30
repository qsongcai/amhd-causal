"""Verify the fully automatic grid/profile chirp on S2 against the oracle fit."""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, _innovations, BASE_PERIODS
from methods import discover, metrics
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend
from adaptive_chirp import grid_chirp_matrix

N = 1000
SEEDS = range(45, 75)
TRUE_RATE = 0.5


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    rows = {k: [] for k in
            ["structural_oracle", "chirp_oracle", "grid_chirp"]}
    p0_err, rate_err = [], []
    for seed in SEEDS:
        df, gt, _ = funcs(N, seed)
        rng = np.random.RandomState(seed)
        E = np.column_stack(_innovations(rng, N))
        rows["structural_oracle"].append(
            metrics(discover(E, COLS, "parcorr"), gt))

        oracle_res = []
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            p0_true = BASE_PERIODS[col]
            if p0_true is None:
                oracle_res.append(_detrend(y))
            else:
                oracle_res.append(chirp_oracle_resid(y, p0_true, TRUE_RATE))
        rows["chirp_oracle"].append(
            metrics(discover(np.column_stack(oracle_res), COLS, "parcorr"), gt))

        grid_res, params = grid_chirp_matrix(df, COLS, return_params=True)
        rows["grid_chirp"].append(
            metrics(discover(grid_res, COLS, "parcorr"), gt))
        for col in COLS:
            p0_true = BASE_PERIODS[col]
            if p0_true is None:
                continue
            p0_hat, rate_hat = params[col]
            p0_err.append(p0_hat - p0_true)
            rate_err.append(rate_hat - TRUE_RATE)

    print("==== S2 grid chirp, 30 seeds, fully automatic ====")
    for k, v in rows.items():
        a = np.array(v)
        print("%-18s TPR=%.3f FDR=%.3f FDRp90=%.3f SHD=%.2f"
              % (k, a[:, 0].mean(), a[:, 1].mean(),
                 np.quantile(a[:, 1], 0.9), a[:, 2].mean()))

    p0_err, rate_err = np.array(p0_err), np.array(rate_err)
    print("\n-- grid parameter error (hat - true) --")
    print("p0   bias=%.3f median|.|=%.3f max|.|=%.3f"
          % (p0_err.mean(), np.median(np.abs(p0_err)),
             np.max(np.abs(p0_err))))
    print("rate bias=%.3f median|.|=%.3f max|.|=%.3f"
          % (rate_err.mean(), np.median(np.abs(rate_err)),
             np.max(np.abs(rate_err))))


if __name__ == "__main__":
    main()
