"""P1 supplementary figure: grid refinement and the approximation floor (E2).

Phase RMSE is plotted against sample length for three grid resolutions. The
coarse-grid error grows with n because the quantization bias does not vanish,
while the ultra grid stays low, the direct numerical evidence for the grid
approximation floor stated in the methodology.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_grid_refine.png")

gr = pd.read_csv(os.path.join(P1, "p1_grid_e2.csv"))
agg = gr.groupby(["n", "grid"], as_index=False).phase_rmse.mean()

grid_style = {
    "coarse": ("#d6604d", "o"),
    "fine": ("#e08214", "s"),
    "ultra": ("#2166ac", "D"),
}

fig, ax = plt.subplots(figsize=(7.6, 4.4))

for gname, (color, marker) in grid_style.items():
    sub = agg[agg.grid == gname].sort_values("n")
    ax.plot(sub.n, sub.phase_rmse, marker=marker, color=color, label=gname)

ax.set_xscale("log")
ax.set_xticks([200, 500, 1000, 2000, 4000])
ax.set_xticklabels(["200", "500", "1000", "2000", "4000"])
ax.minorticks_off()
ax.set_xlabel("Sample length $n$")
ax.set_ylabel("Phase RMSE")
ax.legend(frameon=True, framealpha=0.9)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
