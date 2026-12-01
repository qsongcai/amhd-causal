"""Figure 6: time-series graph comparison, ground truth versus three methods."""

import os
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from _style import apply_style, COL_ADAPTIVE, COL_DCD, COL_GRID

apply_style()

d = json.load(open(os.path.join(os.path.dirname(__file__),
                                "example_edges.json")))
gt = set(map(tuple, d["gt"]))
COLS = ["x1", "x2", "x3", "x4", "x5", "x6"]
LAGS = [0, 1, 2]


def node_pos(node):
    name, lag = node.split("_lag")
    return COLS.index(name), int(lag)


panels = [
    ("Ground truth", sorted(map(list, gt)), None),
    ("adaptive (SHD 1)", d["methods"]["adaptive"]["edges"],
     d["methods"]["adaptive"]),
    ("oracle (SHD 1)", d["methods"]["oracle"]["edges"],
     d["methods"]["oracle"]),
    ("dcd (SHD 11)", d["methods"]["dcd"]["edges"],
     d["methods"]["dcd"]),
]

fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2))
axes = axes.ravel()

for ax, (title, edges, stats) in zip(axes, panels):
    # Full aligned node grid.
    for c in range(len(COLS)):
        for l in LAGS:
            ax.plot(c, l, "o", color="#bdbdbd", markersize=5, zorder=1)

    for src, tgt in edges:
        x0, y0 = node_pos(src)
        x1, y1 = node_pos(tgt)
        is_true = (src, tgt) in gt
        color = COL_GRID if stats is None else (
            COL_ADAPTIVE if is_true else COL_DCD)
        arrow = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=9, lw=1.3,
            color=color, alpha=0.9,
            shrinkA=4, shrinkB=4, zorder=2)
        ax.add_patch(arrow)

    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COLS)
    ax.set_yticks(LAGS)
    ax.set_yticklabels(["lag 0", "lag 1", "lag 2"])
    ax.set_xlim(-0.6, len(COLS) - 0.4)
    ax.set_ylim(-0.45, 2.45)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.grid(visible=False)
    if stats is not None:
        ax.text(0.03, 0.05, f"FDR {stats['fdr']:.2f}",
                transform=ax.transAxes, fontsize=8.5, color="#525252")

fig.suptitle("Recovered time-series graphs at $n=1000$, $r=0.5$",
             fontsize=10.5)
out = os.path.join(os.path.dirname(__file__), "fig6_graph_compare.png")
fig.savefig(out)
print("saved", out)
