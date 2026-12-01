"""Figure 5 (replacement): point estimate with quantile bands and run points."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "..", "..", "pkg5_nonlinear.csv")
OUT = os.path.join(HERE, "..", "pkg5_pointrange.png")

df = pd.read_csv(DATA)

layers = [
    ("detrend_only", "Detrend only"),
    ("multiharm_adaptive", "Multi-harm adaptive"),
    ("shape_oracle", "Shape oracle"),
]
tests = [("parcorr", "ParCorr", "#2166ac"), ("cmiknn", "CMIknn", "#d6604d")]
offsets = {"parcorr": -0.2, "cmiknn": 0.2}

fig, ax = plt.subplots(figsize=(8.2, 4.8))
rng = np.random.default_rng(7)

for ci, (layer, layer_label) in enumerate(layers):
    for test, test_label, color in tests:
        vals = df.loc[(df.matrix == layer) & (df.test == test), "FDR"].dropna().values
        x = ci + offsets[test]

        # Individual run points with small horizontal jitter.
        jitter = rng.uniform(-0.05, 0.05, size=len(vals))
        ax.scatter(np.full(len(vals), x) + jitter, vals,
                   s=14, color=color, alpha=0.35, zorder=2, edgecolors="none")

        q05, q25, q50, q75, q95 = np.percentile(vals, [5, 25, 50, 75, 95])

        # 5-95 thin whiskers with end caps, 25-75 thick band, median marker.
        ax.plot([x, x], [q05, q95], color=color, lw=1.1, zorder=3)
        ax.plot([x - 0.06, x + 0.06], [q05, q05], color=color, lw=1.1)
        ax.plot([x - 0.06, x + 0.06], [q95, q95], color=color, lw=1.1)
        ax.plot([x - 0.09, x + 0.09], [q25, q25], color=color, lw=4,
                solid_capstyle="butt", zorder=4)
        ax.plot([x - 0.09, x + 0.09], [q75, q75], color=color, lw=4,
                solid_capstyle="butt", zorder=4)
        ax.plot([x, x], [q25, q75], color=color, lw=4, solid_capstyle="butt",
                zorder=4)
        ax.scatter([x], [q50], s=46, color="white", edgecolor=color,
                   lw=1.6, zorder=5)

ax.set_xticks(range(len(layers)))
ax.set_xticklabels([lab for _, lab in layers])
ax.set_xlabel("Decomposition level")
ax.set_ylabel("False discovery rate")
ax.set_ylim(0, 1.0)
ax.set_xlim(-0.5, len(layers) - 0.5)

handles = [plt.Line2D([0], [0], color=c, lw=2, marker="o", markersize=6,
                      markerfacecolor="white", markeredgecolor=c, label=l)
           for _, l, c in tests]
ax.legend(handles=handles, loc="upper right", framealpha=0.92,
          title="CI test")

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
