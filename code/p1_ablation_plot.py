"""Component ablation figure on the latent-free d=12 system.

Two grouped-bar panels show the four sequential arms (fixed single harmonic,
fixed three harmonics, adaptive order, full gated pipeline). Bars are means
over the 25 paired units with nonparametric bootstrap 95 percent intervals, so
the progressive reduction in false discoveries and seasonal error is read
directly. English labels avoid CJK font dependencies.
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
df = pd.read_csv(os.path.join(_HERE, "p1_ablation.csv"))

arms = ["fixed_H1", "fixed_H3", "adaptive_order", "full"]
labels = ["Fixed H1", "Fixed H3", "Adaptive order", "Full (gated)"]
colors = ["#d1495b", "#edae49", "#2e86ab", "#66a182"]
rng = np.random.RandomState(0)


def bootstrap_ci(metric, arm, b=2000):
    vals = df[df.arm == arm][metric].to_numpy()
    means = np.empty(b)
    for k in range(b):
        sample = vals[rng.randint(len(vals), size=len(vals))]
        means[k] = sample.mean()
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(arms))
for ax, metric, title in zip(
        axes, ["adj_fdr", "season_rmse"],
        ["Adjacency false discovery rate", "Seasonal component RMSE"]):
    means, lo, hi = [], [], []
    for arm in arms:
        m, l, u = bootstrap_ci(metric, arm)
        means.append(m)
        lo.append(m - l)
        hi.append(u - m)
    ax.bar(x, means, color=colors, alpha=0.85, width=0.66,
           yerr=[lo, hi], capsize=4,
           error_kw=dict(ecolor="black", elinewidth=1, capthick=1))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig.suptitle("Component ablation over 25 paired d=12 units", y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(_HERE, "..", "..", "paper", "figures", "p1_ablation.png")
out = os.path.abspath(out)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
