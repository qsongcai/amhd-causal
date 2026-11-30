"""Locate why grid_chirp underperforms chirp_oracle despite accurate parameters.

For every seed and variable we compare the grid residual with the oracle
residual and report the gate decision, explained variance, and parameter gap.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend
from adaptive_chirp import grid_chirp_residual, _detrend as g_detrend, _chirp_fit

N = 1000
SEEDS = range(45, 75)
TRUE_RATE = 0.5


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    big = []
    gate_counts = {"season_correct": 0, "season_wrongdetrend": 0,
                   "nonseason_correct": 0, "nonseason_wrongchirp": 0}
    for seed in SEEDS:
        df, _, _ = funcs(N, seed)
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            p0_true = BASE_PERIODS[col]

            # oracle residual
            if p0_true is None:
                ro = _detrend(y)[1]
            else:
                ro = chirp_oracle_resid(y, p0_true, TRUE_RATE)

            rg, par = grid_chirp_residual(y, return_params=True)
            rmse = np.sqrt(np.mean((rg - ro) ** 2))

            # gate bookkeeping
            base_rss, _ = g_detrend(y)
            if par is not None:
                best_rss, _ = _chirp_fit(y, par[0], par[1])
                explained = (base_rss - best_rss) / base_rss
            else:
                explained = 0.0
            if p0_true is None:
                if par is None:
                    gate_counts["nonseason_correct"] += 1
                else:
                    gate_counts["nonseason_wrongchirp"] += 1
            else:
                if par is not None:
                    gate_counts["season_correct"] += 1
                else:
                    gate_counts["season_wrongdetrend"] += 1

            if rmse > 0.05:
                big.append((seed, col, rmse, explained, par, p0_true))

    print("gate decisions:", gate_counts)
    print("variables with grid-vs-oracle RMSE > 0.05: %d / %d\n"
          % (len(big), len(SEEDS) * len(COLS)))
    for seed, col, rmse, expl, par, p0t in big[:25]:
        print("seed=%d %s RMSE=%.3f explained=%.3f grid_par=%s true_p0=%s"
              % (seed, col, rmse, expl,
                 None if par is None else (round(par[0], 2), round(par[1], 2)),
                 p0t))


if __name__ == "__main__":
    main()
