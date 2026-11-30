"""Residual-quality verification on real data (no DAG required), cached.

Period selection is performed once per variable and reused across methods, so
the expensive DCD STL selector runs only once. Objective residual properties:
  - stationarity via ADF (fraction of variables with p<0.05)
  - white-noise via Ljung-Box (fraction with minimum p>0.05)
  - 24-hour and annual spectral prominence (median; lower is better)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

from real_data import load_site, site_files, NUMERIC
from dcd.core import find_optimal_stl_period, decompose_series
from methods import harmonic_residual
from spectral import spectral_period

METHODS = ["raw", "stl", "harm_auto", "spectral", "multi_24_365"]


def ljung_min_p(x, lags=48):
    res = acorr_ljungbox(x, lags=list(range(1, lags + 1)), return_df=True)
    return float(res["lb_pvalue"].min())


def peak_prominence(x, period):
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


def multiperiod_resid(series, periods):
    t = np.arange(len(series))
    design = [np.ones_like(t), t]
    for p in periods:
        design += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    design = np.column_stack(design)
    beta, _, _, _ = np.linalg.lstsq(design, series, rcond=None)
    return series - design @ beta


def build_period_cache(df):
    dcd, spec = {}, {}
    for col in NUMERIC:
        x = df[col].values.astype(float)
        spec[col] = spectral_period(x)
        dcd[col] = find_optimal_stl_period(pd.Series(x))
    return dcd, spec


def residual(x, method, col, dcd_period, spec_period):
    if method == "raw":
        return x - x.mean()
    if method == "stl":
        return decompose_series(pd.Series(x), dcd_period)[2]
    if method == "harm_auto":
        return harmonic_residual(x, dcd_period)
    if method == "spectral":
        return harmonic_residual(x, spec_period)
    if method == "multi_24_365":
        return multiperiod_resid(x, [24, 8766])
    raise ValueError(method)


def evaluate(path):
    df, station = load_site(path)
    dcd, spec = build_period_cache(df)
    summary = {m: {"adf": [], "lb": [], "p24": [], "pyear": []}
               for m in METHODS}
    for col in NUMERIC:
        x = df[col].values.astype(float)
        for m in METHODS:
            r = residual(x, m, col, dcd[col], spec[col])
            summary[m]["adf"].append(
                adfuller(r, autolag="AIC", result_object=False)[1])
            summary[m]["lb"].append(ljung_min_p(r))
            summary[m]["p24"].append(peak_prominence(r, 24))
            summary[m]["pyear"].append(peak_prominence(r, 8766))
    rows = []
    for m in METHODS:
        s = summary[m]
        rows.append((
            m,
            np.mean(np.array(s["adf"]) < 0.05),
            np.mean(np.array(s["lb"]) > 0.05),
            np.nanmedian(s["p24"]),
            np.nanmedian(s["pyear"]),
        ))
    return station, rows


def main(root):
    paths = site_files(root)
    for path in paths[:1]:
        station, rows = evaluate(path)
        print("station:", station, "n: 35064")
        print("%-14s %9s %11s %10s %10s" %
              ("method", "ADF<0.05", "LB>0.05", "24h prom", "year prom"))
        for m, a, lb, p24, py in rows:
            print("%-14s %9.2f %11.2f %10.1f %10.1f" % (m, a, lb, p24, py))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
