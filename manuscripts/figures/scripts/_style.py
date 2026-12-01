"""Shared journal-style plotting configuration for all paper figures."""

import matplotlib as mpl
from matplotlib import font_manager

# Method colors: adaptive blue, oracle green, baseline red.
COL_ADAPTIVE = "#2166ac"
COL_ORACLE = "#4dac26"
COL_DCD = "#d6604d"
COL_RAW = "#7f7f7f"
COL_SINGLE = "#e08214"
COL_MULTI = "#2166ac"
COL_GRID = "#252525"

# Two-family palette for meteorological vs pollutant variables.
COL_MET = "#2166ac"
COL_POLL = "#d6604d"

METHOD_COLORS = {
    "adaptive": COL_ADAPTIVE,
    "adaptive_chirp": COL_ADAPTIVE,
    "oracle": COL_ORACLE,
    "chirp_oracle": COL_ORACLE,
    "dcd": COL_DCD,
    "dcd_harm_auto": COL_DCD,
}

METHOD_LABELS = {
    "adaptive_chirp": "adaptive",
    "chirp_oracle": "oracle",
    "dcd_harm_auto": "dcd",
}


def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.edgecolor": "#525252",
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.constrained_layout.use": True,
    })
