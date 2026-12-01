"""Figure 3 (replacement): ECDF of FDR across the 20 d=12 units per pipeline."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "..", "..", "baseline_full.csv")
OUT = os.path.join(HERE, "..", "baseline_fdr_ecdf.png")

df = pd.read_csv(DATA)

# Display order and labels match the competitive-baseline section.
order = [
    ("detrend", "detrend"),
    ("stl_auto", "STL (auto)"),
    ("stl_oracle", "STL (oracle)"),
    ("fixed_harmonic", "fixed harmonic"),
    ("statespace", "state-space"),
    ("adaptive", "adaptive (ours)"),
    ("shape_oracle", "shape oracle"),
]
# Baselines use red/gray tones; the proposed estimator and oracle are emphasized.
COLORS = {
    "detrend": "#d6604d",
    "stl_auto": "#969696",
    "stl_oracle": "#737373",
    "fixed_harmonic": "#bdbdbd",
    "statespace": "#9e9e9e",
    "adaptive": "#2166ac",
    "shape_oracle": "#4dac26",
}
EMPH = {"adaptive", "shape_oracle"}

fig, ax = plt.subplots(figsize=(8.2, 4.8))

for key, label in order:
    vals = df.loc[df.method == key, "FDR"].dropna().values
    xs = np.sort(vals)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys, where="post",
            color=COLORS[key],
            lw=2.2 if key in EMPH else 1.4,
            alpha=1.0 if key in EMPH else 0.9,
            label=label)

ax.set_xlabel("False discovery rate")
ax.set_ylabel("Cumulative proportion of units")
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.02)
ax.legend(loc="lower right", framealpha=0.92, ncol=1, title="pipeline")

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
