"""Off-grid local refinement paired figure.

Two paired scatter panels compare the coarse adaptive pipeline with the
locally refined pipeline on the same 30 seeds, one for adjacency FDR and one
for seasonal component RMSE. The identity line marks equality: every point
below the line is a seed on which local refinement reduces the error without
changing the gate or the PCMCI+ call.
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
df = pd.read_csv(os.path.join(_HERE, "offgrid_refine.csv"))
coarse = df[df.method == "adaptive"].set_index("seed")
refined = df[df.method == "adaptive_refined"].set_index("seed")
idx = coarse.index.intersection(refined.index)

panels = [
    ("adj_fdr", "Adjacency false discovery rate", "#2e86ab"),
    ("season_rmse", "Seasonal component RMSE", "#66a182"),
]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, (metric, title, color) in zip(axes, panels):
    x = coarse.loc[idx, metric].to_numpy()
    y = refined.loc[idx, metric].to_numpy()
    ax.scatter(x, y, s=42, color=color, alpha=0.85, edgecolor="white",
               linewidth=0.6, zorder=3)
    lim = 0.0, max(x.max(), y.max()) * 1.08
    ax.plot(lim, lim, color="black", lw=1, ls="--", zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Coarse adaptive")
    ax.set_ylabel("Locally refined")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")

fig.tight_layout()
out = os.path.join(_HERE, "offgrid_refine_paired.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
