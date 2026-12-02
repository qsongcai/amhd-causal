"""P1 supplementary figure: gate size and power (E6/E10).

Left panel: empirical opening rate on season-free AR series, against the
nominal 0.01 line. Right panel: detection power against seasonal amplitude for
three sample lengths, averaged over the chirp rate settings.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_gate_calib.png")

ga = pd.read_csv(os.path.join(P1, "p1_gate.csv"))
n_colors = {500: "#e08214", 1000: "#2166ac", 2000: "#4dac26"}

fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))

# size
size = ga[ga.kind == "size"]
for n in (500, 1000, 2000):
    sub = size[size.n == n].groupby("ar").opened.mean().reset_index()
    axes[0].plot(sub.ar, sub.opened, marker="o", color=n_colors[n],
                 label="$n=%d$" % n)
axes[0].axhline(0.01, color="#252525", ls="--", lw=1.3, label="nominal 0.01")
axes[0].set_xlabel("AR(1) coefficient")
axes[0].set_ylabel("Gate opening rate")
axes[0].set_ylim(0, 0.05)
axes[0].legend(frameon=True, framealpha=0.9, fontsize=8.5)

# power
power = ga[ga.kind == "power"]
for n in (500, 1000, 2000):
    sub = power[power.n == n].groupby("amp").opened.mean().reset_index()
    axes[1].plot(sub.amp, sub.opened, marker="s", color=n_colors[n],
                 label="$n=%d$" % n)
axes[1].set_xlabel("Seasonal amplitude (relative to mechanism sd)")
axes[1].set_ylabel("Detection power")
axes[1].set_ylim(0, 1.02)
axes[1].legend(frameon=True, framealpha=0.9, fontsize=8.5)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
