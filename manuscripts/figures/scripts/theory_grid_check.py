"""Numerical check of the grid-profiling excess-risk bound."""

import os
import sys

import numpy as np

HARNESS = os.path.join(os.path.dirname(__file__), "..", "..",
                       "dcd_stress_harness")
sys.path.insert(0, HARNESS)


def rss_at(y, p0, rate):
    n = len(y)
    t = np.arange(n)
    inst = p0 * (1.0 + rate * t / n)
    phase = 2 * np.pi * np.cumsum(1.0 / inst)
    D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return np.sum((y - D @ beta) ** 2)


rng = np.random.RandomState(1)
n = 1000
p0_true, rate_true = 30.0, 0.52   # deliberately off the coarse rate grid
t = np.arange(n)
inst = p0_true * (1 + rate_true * t / n)
phase = 2 * np.pi * np.cumsum(1 / inst)
y = 10 + np.sin(phase) + 0.15 * rng.normal(size=n)

fine_rates = np.arange(0, 1.501, 0.002)
coarse_rates = np.arange(0, 1.501, 0.05)
fine_rss = np.array([rss_at(y, p0_true, r) for r in fine_rates])
coarse_rss = np.array([rss_at(y, p0_true, r) for r in coarse_rates])

fine_min = fine_rss.min()
coarse_min = coarse_rss.min()
excess = (coarse_min - fine_min) / n

# Empirical Lipschitz slope of the risk over the rate grid.
risk = fine_rss / n
slopes = np.abs(np.diff(risk) / np.diff(fine_rates))
L = slopes.max()
delta_r = 0.025  # coarse-grid covering radius in rate
bound = L * delta_r

print("true rate %.3f (off grid)" % rate_true)
print("fine best rate %.3f, coarse best rate %.2f"
      % (fine_rates[fine_rss.argmin()], coarse_rates[coarse_rss.argmin()]))
print("excess risk (coarse-fine)/n = %.5f" % excess)
print("empirical Lipschitz L=%.4f, covering radius delta=%.3f" % (L, delta_r))
print("bound L*delta = %.5f" % bound)
print("BOUND HOLDS:", excess <= bound + 1e-12)

# Tighter local bound: slope only within the covering radius of the optimum.
r_star = fine_rates[fine_rss.argmin()]
near = np.abs(fine_rates - r_star) <= delta_r
local_slopes = np.abs(np.diff(risk[near]) / np.diff(fine_rates[near]))
L_local = local_slopes.max()
local_bound = L_local * delta_r
print("local Lipschitz L_local=%.4f, local bound=%.5f" % (L_local, local_bound))
print("LOCAL BOUND HOLDS:", excess <= local_bound + 1e-12)

# Quadratic growth is a LOWER bound used to convert excess risk into a
# parameter distance: dist(theta_hat, theta*) <= sqrt(excess / mu).
band = np.abs(fine_rates - r_star) <= 0.06
coef = np.polyfit(fine_rates[band] - r_star, risk[band] - risk.min(), 2)
mu = coef[0]
r_gap = abs(coarse_rates[coarse_rss.argmin()] - r_star)
param_bound = np.sqrt((L * delta_r) / mu)
print("quadratic curvature mu=%.2f, true grid gap=%.3f" % (mu, r_gap))
print("parameter bound sqrt(L*delta/mu) = %.4f vs true gap %.4f"
      % (param_bound, r_gap))
print("PARAMETER BOUND HOLDS:", r_gap <= param_bound + 1e-9)
