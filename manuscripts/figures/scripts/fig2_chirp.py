"""Figure 2: chirp drift and why a fixed-period fit leaves seasonal residue."""

import sys
import os

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "dcd_stress_harness"))
from adaptive_chirp import adaptive_chirp_residual  # noqa: E402
from _style import apply_style, COL_ADAPTIVE, COL_DCD, COL_GRID  # noqa: E402


def fixed_harmonic_residual(series, period):
    """Fixed-period harmonic removal, identical to methods.harmonic_residual."""
    tt = np.arange(len(series))
    design = np.column_stack([
        np.ones_like(tt), tt,
        np.sin(2 * np.pi * tt / period), np.cos(2 * np.pi * tt / period)])
    beta, _, _, _ = np.linalg.lstsq(design, series, rcond=None)
    return series - design @ beta

apply_style()

rng = np.random.RandomState(7)
n = 600
p0_true, rate_true = 30.0, 0.5
t = np.arange(n)
inst_true = p0_true * (1.0 + rate_true * t / n)
phase = 2.0 * np.pi * np.cumsum(1.0 / inst_true)
season = np.sin(phase)
noise = 0.15 * rng.normal(size=n)
y = 10.0 + season + noise

# Fixed-period harmonic fit: it knows the initial period but not the drift.
fixed_resid = fixed_harmonic_residual(y, p0_true)
# Adaptive gated chirp, with parameters recovered for the instantaneous period.
adapt_resid, (p0_est, rate_est) = adaptive_chirp_residual(
    y, alpha=0.01, K=100, seed=3, return_params=True)
inst_est = p0_est * (1.0 + rate_est * t / n)

fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.4))

ax = axes[0, 0]
ax.plot(t, y, color=COL_GRID, lw=1.1, label="observed series")
ax.plot(t, 10.0 + season, color=COL_ADAPTIVE, lw=1.8,
        label="true chirp season")
ax.set_xlim(0, 160)
ax.set_xlabel("time $t$")
ax.set_ylabel("value")
ax.set_title("(a) drifting seasonal signal")
ax.legend(loc="lower left", framealpha=0.9)

ax = axes[0, 1]
ax.plot(t, fixed_resid, color=COL_DCD, lw=1.0)
ax.axhline(0, color="#525252", lw=0.7, ls=":")
ax.set_xlabel("time $t$")
ax.set_ylabel("residual")
ax.set_title("(b) fixed-period fit residual")

ax = axes[1, 0]
ax.plot(t, adapt_resid, color=COL_ADAPTIVE, lw=1.0)
ax.axhline(0, color="#525252", lw=0.7, ls=":")
ax.set_ylim(axes[0, 1].get_ylim())
ax.set_xlabel("time $t$")
ax.set_ylabel("residual")
ax.set_title("(c) adaptive chirp fit residual")

ax = axes[1, 1]
ax.plot(t, inst_true, color="#525252", lw=2.0, label="true $p(t)$")
ax.plot(t, inst_est, color=COL_ADAPTIVE, lw=1.4, ls="--",
        label="estimated $p(t)$")
ax.set_xlabel("time $t$")
ax.set_ylabel("instantaneous period")
ax.set_title("(d) instantaneous period")
ax.legend(loc="upper left", framealpha=0.9)

out = os.path.join(os.path.dirname(__file__), "fig2_chirp.png")
fig.savefig(out)
print("saved", out)
print("estimated p0=%.2f rate=%.3f (true 30, .5)" % (p0_est, rate_est))
print("fixed resid sd=%.3f, adaptive resid sd=%.3f"
      % (np.std(fixed_resid), np.std(adapt_resid)))
