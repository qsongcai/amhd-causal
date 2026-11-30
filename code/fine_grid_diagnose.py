"""Clean fine-grid diagnosis on one seed: parameters, explained, and oracle gap."""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend
from adaptive_chirp import grid_chirp_residual, _detrend as gdt, _chirp_fit

N = 1000


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    for seed in (45, 46):
        df, _, _ = funcs(N, seed)
        print("==== seed %d ====" % seed)
        print("var true_p0  hat_p0  hat_rate  explained  RMSE_to_oracle")
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            p0t = BASE_PERIODS[col]
            ro = _detrend(y)[1] if p0t is None else chirp_oracle_resid(
                y, p0t, 0.5)
            resid, par = grid_chirp_residual(y, return_params=True)
            base_rss, _ = gdt(y)
            if par is not None:
                rss, _ = _chirp_fit(y, par[0], par[1])
                expl = (base_rss - rss) / base_rss
                print("%s  %5s  %6.2f  %6.2f   %7.3f    %.3f"
                      % (col, str(p0t), par[0], par[1], expl,
                         np.sqrt(np.mean((resid - ro) ** 2))))
            else:
                print("%s  %5s  detrend  ---      %7.3f    %.3f"
                      % (col, str(p0t), 0.0,
                         np.sqrt(np.mean((resid - ro) ** 2))))
        print()


if __name__ == "__main__":
    main()
