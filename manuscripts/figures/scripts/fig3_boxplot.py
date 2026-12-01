"""Figure 3: FDR and SHD distributions over 100 runs, eight conditions."""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style, METHOD_COLORS, METHOD_LABELS

apply_style()

df = pd.read_csv(os.path.join(os.path.dirname(__file__),
                              "s2_robust_100seed.csv"))
conditions = [(200, 0.5), (500, 0.5), (1000, 0.0), (1000, 0.25),
              (1000, 0.5), (1000, 0.75), (1000, 1.0), (2000, 0.5)]
methods = ["adaptive_chirp", "chirp_oracle", "dcd_harm_auto"]
centers = np.arange(len(conditions))
offsets = [-0.27, 0.0, 0.27]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)

for ax, metric in ((ax1, "FDR"), (ax2, "SHD")):
    for mi, m in enumerate(methods):
        data, pos = [], []
        for ci, (n, r) in enumerate(conditions):
            vals = df[(df.n == n) & (df.rate == r) &
                      (df.method == m)][metric].values
            data.append(vals)
            pos.append(centers[ci] + offsets[mi])
        bp = ax.boxplot(data, positions=pos, widths=0.24,
                        patch_artist=True, showfliers=True,
                        medianprops=dict(color="#252525", lw=1.1),
                        whiskerprops=dict(lw=0.9),
                        capprops=dict(lw=0.9),
                        flierprops=dict(marker="o", markersize=2.2,
                                        markerfacecolor=METHOD_COLORS[m],
                                        markeredgecolor="none", alpha=0.5))
        for patch in bp["boxes"]:
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.75)
            patch.set_edgecolor(METHOD_COLORS[m])
    ax.set_ylabel(metric)

ax1.set_title("FDR and SHD distributions over 100 independent runs")
handles = [plt.Rectangle((0, 0), 1, 1, color=METHOD_COLORS[m], alpha=0.85)
           for m in methods]
ax1.legend(handles, [METHOD_LABELS[m] for m in methods],
           loc="upper left", ncol=3, framealpha=0.9)

labels = [f"{n}\n{r:.2f}" for n, r in conditions]
ax2.set_xticks(centers)
ax2.set_xticklabels(labels)
ax2.set_xlabel("condition: sample size $n$ / drift rate $r$")
ax1.set_ylim(-0.02, 0.85)

out = os.path.join(os.path.dirname(__file__), "fig3_boxplot.png")
fig.savefig(out)
print("saved", out)
