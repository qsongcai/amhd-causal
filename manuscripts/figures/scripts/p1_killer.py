"""P1 Figure: killer-check FDR across stress designs (dumbbell).

For each design we connect the detrend and adaptive FDR and mark the shape
oracle, so the gain is read directly as the horizontal gap. Designs where the
gate closes (piecewise, nonmonotone) show the adaptive point on top of detrend.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_killer_fdr.png")

core = pd.read_csv(os.path.join(P1, "p1_core.csv"))
core = core.groupby(["design", "method"], as_index=False).FDR.mean()

order = [
    ("E1_offgrid", "off-grid period"),
    ("E3_piecewise", "piecewise period"),
    ("E3_nonmonotone", "nonmonotone frequency"),
    ("E3_phase_jump", "phase jump"),
    ("E4_amplitude", "amplitude modulation"),
    ("E4_waveform", "waveform evolution"),
    ("E5_near", "near-common periods"),
    ("E5_common", "common period"),
]
gate_closed = {"E3_piecewise", "E3_nonmonotone"}

C_DETREND = "#d6604d"
C_ADAPT = "#2166ac"
C_ORACLE = "#4dac26"

fig, ax = plt.subplots(figsize=(8.6, 5.0))

for y, (design, label) in enumerate(order):
    sub = core[core.design == design].set_index("method")
    f_det = sub.loc["detrend", "FDR"]
    f_ad = sub.loc["adaptive", "FDR"]
    f_or = sub.loc["shape_oracle", "FDR"]
    ax.plot([f_det, f_ad], [y, y], color="#9e9e9e", lw=1.4, zorder=2)
    ax.scatter(f_det, y, color=C_DETREND, s=46, zorder=4,
               label="detrend" if y == 0 else None)
    ax.scatter(f_ad, y, color=C_ADAPT, s=46, zorder=4,
               label="adaptive (ours)" if y == 0 else None)
    ax.scatter(f_or, y, color=C_ORACLE, marker="D", s=34, zorder=4,
               label="shape oracle" if y == 0 else None)
    if design in gate_closed:
        ax.text(1.02, y, "gate closed", va="center", ha="left",
                fontsize=8, color="#525252", style="italic")

ax.set_yticks(range(len(order)))
ax.set_yticklabels([lab for _, lab in order])
ax.set_xlabel("False discovery rate")
ax.set_xlim(0, 1.0)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.legend(loc="lower right", frameon=True, framealpha=0.9)

# group separators
for sep in (0.5, 3.5, 5.5):
    ax.axhline(sep, color="#d9d9d9", lw=0.7, ls=":")

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
