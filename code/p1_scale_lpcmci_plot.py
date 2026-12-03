"""Regenerate the d=12 grouped-bar figure (FDR and TPR) from the rerun data.

The four conditions are detrend plus PCMCI+, adaptive plus PCMCI+, adaptive
plus LPCMCI (shown only at n_latent=2 and averaged over the 19 converged
units), and shape oracle plus PCMCI+. English labels avoid CJK font
dependencies.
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
d = pd.read_csv(os.path.join(_HERE, "..", "results", "p1", "p1_scale_e8.csv"))

# condition label, discoverer, decomp, color, applies at latent levels
conds = [
    ("detrend + PCMCI+", "pcmciplus", "detrend", "#d1495b", (0, 2)),
    ("adaptive + PCMCI+", "pcmciplus", "adaptive", "#2e86ab", (0, 2)),
    ("adaptive + LPCMCI", "lpcmci", "adaptive", "#e8851e", (2,)),
    ("shape oracle + PCMCI+", "pcmciplus", "shape_oracle", "#50a82e", (0, 2)),
]


def mean_score(condition, n_latent, metric):
    _, discoverer, decomp, _, _ = condition
    sub = d[(d.discoverer == discoverer) & (d.decomp == decomp)
            & (d.n_latent == n_latent)]
    if discoverer == "lpcmci":
        sub = sub[sub.timed_out == 0]
    return sub[metric].mean()


fig, axes = plt.subplots(1, 2, figsize=(13, 5))
latents = (0, 2)
width = 0.2
x = np.arange(len(latents))
for ax, metric, title in zip(axes, ["adj_fdr", "adj_tpr"],
                            ["Adjacency FDR", "Adjacency TPR"]):
    offsets = np.linspace(-1.5 * width, 1.5 * width, 4)
    for condition, off in zip(conds, offsets):
        label, _, _, color, levels = condition
        heights, pos = [], []
        for xi, n_latent in zip(x, latents):
            if n_latent in levels:
                heights.append(mean_score(condition, n_latent, metric))
                pos.append(xi + off)
        ax.bar(pos, heights, width=width, color=color, label=label, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(["$n_{latent}=0$", "$n_{latent}=2$"])
    ax.set_ylabel(title)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.abspath(os.path.join(
    _HERE, "..", "..", "paper", "figures", "p1_scale_lpcmci.png"))
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
