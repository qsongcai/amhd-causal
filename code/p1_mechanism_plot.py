"""Mechanism figure: why the adaptive pipeline preserves the oracle graph.

Left panel: per-test decision flip rate within each evidence band, pooling all
tests across the 25 units. Strongly decisive tests (far from the threshold)
never flip, while flips concentrate near the significance boundary. Right
panel: paired ParCorr statistics (oracle versus adaptive) colored by band,
with the identity line, showing strong tests on the diagonal and only
borderline tests moving.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
tests = pd.read_csv(os.path.join(_HERE, "p1_mechanism_tests.csv"))

bands = ["strong_dependent", "border_dependent",
         "border_independent", "strong_independent"]
band_labels = ["Strong\ndependent", "Border\ndependent",
               "Border\nindependent", "Strong\nindependent"]
colors = ["#66a182", "#edae49", "#9b6a3b", "#2e86ab"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

# Left: flip rate by band.
ax = axes[0]
rates = []
for band in bands:
    sub = tests[tests.band == band]
    rates.append(sub.flipped.mean())
x = np.arange(len(bands))
ax.bar(x, rates, color=colors, alpha=0.85, width=0.66)
for xi, r in zip(x, rates):
    ax.text(xi, r + 0.01, f"{r:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(band_labels)
ax.set_ylabel("Decision flip rate")
ax.set_ylim(0, max(rates) * 1.25 + 0.02)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

# Right: paired statistics.
ax = axes[1]
for band, col in zip(bands, colors):
    sub = tests[tests.band == band]
    ax.scatter(sub.val_oracle, sub.val_adaptive, s=8, alpha=0.45,
               color=col, edgecolors="none", label=band.replace("_", " "))
lim = max(np.abs(tests.val_oracle).max(),
          np.abs(tests.val_adaptive).max()) * 1.05
ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=1, linestyle="--")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("ParCorr statistic, oracle preprocessing")
ax.set_ylabel("ParCorr statistic, adaptive preprocessing")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
ax.set_axisbelow(True)

fig.suptitle("Test-level decision stability across 25 d=12 units", y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.abspath(os.path.join(
    _HERE, "..", "..", "paper", "figures", "p1_mechanism.png"))
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
