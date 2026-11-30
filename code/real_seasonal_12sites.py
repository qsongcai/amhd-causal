"""12-site seasonal-peak residual verification (fast, no DAG).

The target of decomposition is removing the deterministic daily and annual
seasons, not whitening the mechanism (which has genuine lagged dependence).
We therefore use spectral prominence at 24 h and one year as the objective
metric, across all 12 sites and three fast methods, and report worst-site.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from real_data import load_site, site_files, NUMERIC
from methods import harmonic_residual
from spectral import spectral_period


def prominence(x, period):
    n = len(x)
    z = x - x.mean()
    power = np.abs(np.fft.rfft(z * np.hanning(n))) ** 2
    idx = int(round(n / period))
    if idx <= 1 or idx >= len(power):
        return np.nan
    lo, hi = max(1, idx - 5), min(len(power), idx + 6)
    neigh = np.concatenate([power[lo:idx], power[idx + 1:hi]])
    bg = np.median(neigh) if len(neigh) else 1.0
    return power[idx] / max(bg, 1e-12)


def multi_resid(x, periods):
    t = np.arange(len(x))
    design = [np.ones_like(t), t]
    for p in periods:
        design += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    design = np.column_stack(design)
    beta, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
    return x - design @ beta


def resid(x, method):
    if method == "raw":
        return x - x.mean()
    if method == "spectral":
        return harmonic_residual(x, spectral_period(x))
    if method == "multi_24_365":
        return multi_resid(x, [24, 8766])
    raise ValueError(method)


METHODS = ["raw", "spectral", "multi_24_365"]


def worker(path):
    df, station = load_site(path)
    out = {"station": station}
    for m in METHODS:
        p24, pyear = [], []
        for col in NUMERIC:
            r = resid(df[col].values.astype(float), m)
            p24.append(prominence(r, 24))
            pyear.append(prominence(r, 8766))
        out[m] = (np.nanmedian(p24), np.nanmedian(pyear),
                  np.nanmax(p24), np.nanmax(pyear))
    return out


def main(root):
    rows = [worker(p) for p in site_files(root)]
    print("%-14s | %-22s | %-22s | %-22s" %
          ("station", "raw (24h/year)", "spectral (24h/year)",
           "multi (24h/year)"))
    for r in rows:
        print("%-14s | %8.1f %8.1f %8s | %8.1f %8.1f %8s | %8.1f %8.1f %8s" % (
            r["station"],
            r["raw"][0], r["raw"][1], "(w%.0f/%.0f)" % (r["raw"][2], r["raw"][3]),
            r["spectral"][0], r["spectral"][1],
            "(w%.0f/%.0f)" % (r["spectral"][2], r["spectral"][3]),
            r["multi_24_365"][0], r["multi_24_365"][1],
            "(w%.0f/%.0f)" % (r["multi_24_365"][2], r["multi_24_365"][3]),
        ))
    print()
    for m in METHODS:
        med24 = np.median([r[m][0] for r in rows])
        medyr = np.median([r[m][1] for r in rows])
        worst = max(max(r[m][2], r[m][3]) for r in rows)
        print("%-14s median 24h=%.2f year=%.2f worst-site peak=%.2f"
              % (m, med24, medyr, worst))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
