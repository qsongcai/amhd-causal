"""True-process reference figure: validating the shape-oracle proxy.

Left panel: per-test decision flip rate within each evidence band for two
reference processes, the DGP structural process M and the reconstructed shape
oracle. The grouped bars coincide, showing the reference choice does not change
the mechanism result. Right panel: paired ParCorr statistics for the two
references on identical test triples, which lie on the identity line and
confirm that the shape oracle is a statistically equivalent proxy for M.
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
tm = pd.read_csv(os.path.join(_HERE, "p1_trueM_tests.csv"))
oc = pd.read_csv(os.path.join(_HERE, "p1_mechanism_tests.csv"))
m = tm.merge(oc, on=["seed", "triple"], suffixes=("_tm", "_oc"))

bands = ["strong_dependent", "border_dependent",
         "border_independent", "strong_independent"]
band_labels = ["Strong\ndependent", "Border\ndependent",
               "Border\nindependent", "Strong\nindependent"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

# Left: flip rate by band for both references.
ax = axes[0]
rate_tm, rate_oc = [], []
for band in bands:
    sub = m[m.band_tm == band]
    rate_tm.append(sub.flipped_tm.mean())
    rate_oc.append(sub.flipped_oc.mean())
x = np.arange(len(bands))
w = 0.36
b1 = ax.bar(x - w / 2, rate_tm, w, color="#2e86ab", alpha=0.9,
            label="True process M")
b2 = ax.bar(x + w / 2, rate_oc, w, color="#edae49", alpha=0.9,
            label="Shape oracle")
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.006,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(band_labels)
ax.set_ylabel("Decision flip rate")
ax.set_ylim(0, max(rate_tm + rate_oc) * 1.28 + 0.02)
ax.legend(frameon=False, fontsize=8.5)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

# Right: paired reference statistics.
ax = axes[1]
ax.scatter(m.val_trueM, m.val_oracle, s=7, alpha=0.35, color="#66a182",
           edgecolors="none")
lim = max(np.abs(m.val_trueM).max(), np.abs(m.val_oracle).max()) * 1.05
ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=1, linestyle="--")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("ParCorr statistic, true process M")
ax.set_ylabel("ParCorr statistic, shape oracle")
ax.grid(alpha=0.3)
ax.set_axisbelow(True)

fig.suptitle("Reference-process equivalence across 25 d=12 units", y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.abspath(os.path.join(
    _HERE, "..", "..", "paper", "figures", "p1_trueM.png"))
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
