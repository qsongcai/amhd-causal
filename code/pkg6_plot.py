"""Boxplots of FDR and TPR across the 59 converged units, grouped by dimension
and method, to show the full distribution and worst-case tail rather than only
means. English labels avoid CJK font dependencies.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("PROJECT_ROOT/"
                 "pkg6_scale_v2_59units.csv")

methods = ["detrend_only", "multiharm_adaptive", "shape_oracle"]
labels = ["Detrend", "Multi-harm adaptive", "Shape oracle"]
colors = ["#d1495b", "#2e86ab", "#66a182"]
dims = [12, 16, 20]
positions_base = np.arange(len(dims))
width = 0.25

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, metric, title in zip(axes, ["FDR", "TPR"],
                             ["False discovery rate", "True positive rate"]):
    for k, (m, lab, col) in enumerate(zip(methods, labels, colors)):
        data, pos = [], []
        for di, d in enumerate(dims):
            vals = df[(df.d == d) & (df.method == m)][metric].to_numpy()
            data.append(vals)
            pos.append(di + (k - 1) * width)
        bp = ax.boxplot(data, positions=pos, widths=width * 0.9,
                        patch_artist=True, showfliers=True,
                        medianprops=dict(color="black", linewidth=1.2),
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor=col, alpha=0.5))
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
    ax.set_xticks(positions_base)
    ax.set_xticklabels(["d=12", "d=16", "d=20"])
    ax.set_ylabel(title)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", alpha=0.3)

handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.75)
           for c in colors]
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("PCMCI+ performance across 59 converged semi-synthetic units",
             y=1.0)
fig.tight_layout(rect=(0, 0.03, 1, 0.97))
out = "PROJECT_ROOT/pkg6_scale_boxplot.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
