"""Figure 3: swarm of per-unit FDR values with a median marker."""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "..", "..", "baseline_full.csv")
OUT = os.path.join(HERE, "..", "baseline_fdr_swarm.png")

df = pd.read_csv(DATA)

order = [
    ("detrend", "detrend"),
    ("stl_auto", "STL (auto)"),
    ("stl_oracle", "STL (oracle)"),
    ("fixed_harmonic", "fixed harmonic"),
    ("statespace", "state-space"),
    ("adaptive", "adaptive (ours)"),
    ("shape_oracle", "shape oracle"),
]
palette = {
    "detrend": "#d6604d",
    "stl_auto": "#9e9e9e",
    "stl_oracle": "#7f7f7f",
    "fixed_harmonic": "#bdbdbd",
    "statespace": "#969696",
    "adaptive": "#2166ac",
    "shape_oracle": "#4dac26",
}
keys = [k for k, _ in order]
pretty = [lab for _, lab in order]

fig, ax = plt.subplots(figsize=(8.4, 4.6))
sns.swarmplot(data=df, x="method", y="FDR", hue="method", order=keys,
              hue_order=keys, palette=palette, size=5, legend=False,
              linewidth=0, alpha=0.85, ax=ax)

for i, k in enumerate(keys):
    med = df.loc[df.method == k, "FDR"].median()
    ax.plot([i - 0.32, i + 0.32], [med, med], color="#252525", lw=1.6,
            zorder=5)

ax.set_xticks(range(len(keys)))
ax.set_xticklabels(pretty, rotation=12)
ax.set_xlabel("")
ax.set_ylabel("False discovery rate")
ax.set_ylim(0, 1.0)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
