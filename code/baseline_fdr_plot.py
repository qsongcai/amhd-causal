"""FDR distribution across the seven residual pipelines (20 d=12 units)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "paper", "figures"))
import matplotlib.pyplot as plt
import pandas as pd

from _style import apply_style, COL_ADAPTIVE, COL_ORACLE, COL_DCD, COL_RAW

apply_style()
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "baseline_full.csv"))

order = ["detrend", "stl_auto", "stl_oracle", "fixed_harmonic",
         "statespace", "adaptive", "shape_oracle"]
labels = ["detrend", "STL (auto)", "STL (oracle)", "fixed harmonic",
          "state-space", "adaptive (ours)", "shape oracle"]
data = [df[df["method"] == m]["FDR"].to_numpy() for m in order]

fig, ax = plt.subplots(figsize=(9, 4.6))
bp = ax.boxplot(data, positions=range(len(order)), widths=0.58,
                patch_artist=True, showfliers=False, medianprops={"color": "#252525"})
for i, m in enumerate(order):
    if m == "adaptive":
        col = COL_ADAPTIVE
    elif m == "shape_oracle":
        col = COL_ORACLE
    elif m == "detrend":
        col = COL_DCD
    else:
        col = COL_RAW
    bp["boxes"][i].set_facecolor(col)
    bp["boxes"][i].set_alpha(0.85)
    ax.scatter([i] * len(data[i]), data[i], s=11, color="#252525", alpha=0.5)

ax.set_xticks(range(len(order)))
ax.set_xticklabels(labels, rotation=18, ha="right")
ax.set_ylabel("FDR")
ax.set_ylim(0, 0.85)
ax.set_title("FDR across 20 semi-synthetic units (d=12)")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper",
                   "figures", "baseline_fdr_boxplot.png")
fig.savefig(out)
print("saved", out)
