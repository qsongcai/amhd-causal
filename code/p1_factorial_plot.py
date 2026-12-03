"""Factorial rerun figure: 2x2 effects on FDR and decomposition time.

Left panel: mean adjacency FDR with the gate off and on, grouped by order
policy (fixed three-harmonic versus adaptive selection). Right panel: mean
decomposition time for the same four arms, showing the gate's runtime cost.
Bars are unit means over the 25 paired d=12 units.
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
df = pd.read_csv(os.path.join(_HERE, "p1_factorial.csv"))

gate_states = ["off", "on"]
orders = [("fixed", "#2e86ab"), ("adaptive", "#edae49")]
x = np.arange(len(gate_states))
w = 0.34

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

# Left: mean FDR.
ax = axes[0]
for k, (order, col) in enumerate(orders):
    vals = [df[df.arm == f"{order}_{g}"].adj_fdr.mean() for g in gate_states]
    bars = ax.bar(x + (k - 0.5) * w, vals, w, color=col, alpha=0.9, label=order)
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.004,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(["Gate off", "Gate on"])
ax.set_ylabel("Mean adjacency FDR")
ax.set_ylim(0, 0.22)
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

# Right: mean decomposition time.
ax = axes[1]
for k, (order, col) in enumerate(orders):
    vals = [df[df.arm == f"{order}_{g}"].decomp_s.mean() for g in gate_states]
    bars = ax.bar(x + (k - 0.5) * w, vals, w, color=col, alpha=0.9, label=order)
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6,
                f"{h:.1f}s", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(["Gate off", "Gate on"])
ax.set_ylabel("Mean decomposition time (s)")
ax.set_ylim(0, 42)
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.suptitle("Independent 2x2 factorial rerun across 25 d=12 units", y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.abspath(os.path.join(
    _HERE, "..", "..", "paper", "figures", "p1_factorial.png"))
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
