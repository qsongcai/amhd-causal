"""Figure 1: method overview pipeline schematic."""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from _style import apply_style, COL_ADAPTIVE, COL_DCD, COL_GRID

apply_style()

fig, ax = plt.subplots(figsize=(11, 3.4))
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 3.3)
ax.axis("off")

centers = [1.3, 3.9, 6.5, 9.1]
box_w, box_h = 2.2, 2.0
box_y = 1.7
titles = [
    "Observed drifting series",
    "Grid profiling + surrogate gate",
    "Mechanism-preserving residual",
    "PCMCI+ causal graph",
]

for c, title in zip(centers, titles):
    box = FancyBboxPatch(
        (c - box_w / 2, box_y - box_h / 2), box_w, box_h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor="#f7f7f7", edgecolor="#737373", lw=1.1)
    ax.add_patch(box)
    ax.text(c, 0.78, title, ha="center", va="center", fontsize=9.2)

# Arrows between boxes.
for i in range(3):
    x0 = centers[i] + box_w / 2 + 0.06
    x1 = centers[i + 1] - box_w / 2 - 0.06
    ax.annotate("", xy=(x1, box_y), xytext=(x0, box_y),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#404040"))


def clean(axin):
    axin.set_xticks([])
    axin.set_yticks([])
    for s in axin.spines.values():
        s.set_color("#bdbdbd")
        s.set_linewidth(0.7)


def inset(c):
    return ax.inset_axes([(c - 0.95) / 10.4, 1.05 / 3.3,
                         1.9 / 10.4, 1.32 / 3.3])


# 1. drifting chirp.
rng = np.random.RandomState(0)
tt = np.arange(200)
ph = 2 * np.pi * np.cumsum(1.0 / (20 * (1 + 0.6 * tt / 200)))
a = inset(centers[0])
a.plot(tt, np.sin(ph) + 0.12 * rng.normal(size=200), color=COL_GRID, lw=1.0)
clean(a)

# 2. RSS surface over the (p0, rate) grid, optimum marked.
a = inset(centers[1])
grid_p = np.linspace(0, 1, 40)
grid_r = np.linspace(0, 1, 40)
P, R = np.meshgrid(grid_p, grid_r)
rss = (P - 0.45) ** 2 + (R - 0.6) ** 2
a.imshow(rss, cmap="Blues_r", origin="lower", aspect="auto")
a.plot(0.45 * 39, 0.6 * 39, "*", color=COL_DCD, markersize=11)
clean(a)

# 3. flat residual.
a = inset(centers[2])
a.plot(tt, rng.normal(size=200), color=COL_ADAPTIVE, lw=0.9)
a.set_ylim(-3, 3)
clean(a)

# 4. small node-link graph.
a = inset(centers[3])
nodes = [(0.2, 0.75), (0.5, 0.3), (0.8, 0.7), (0.5, 0.85)]
for (x0, y0), (x1, y1) in zip(nodes[:-1], nodes[1:]):
    a.annotate("", xy=(x1, y1), xytext=(x0, y0),
               arrowprops=dict(arrowstyle="-|>", lw=1.2, color=COL_GRID))
for x0, y0 in nodes:
    a.plot(x0, y0, "o", color=COL_ADAPTIVE, markersize=6)
a.set_xlim(0, 1)
a.set_ylim(0, 1)
clean(a)

ax.set_title("Overview of the adaptive chirp decomposition and discovery pipeline",
             fontsize=10.5)
out = os.path.join(os.path.dirname(__file__), "fig1_pipeline.png")
fig.savefig(out)
print("saved", out)
