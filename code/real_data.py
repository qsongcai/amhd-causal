"""Loading and preprocessing for UCI Beijing multi-site (PRSA2017) data."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

NUMERIC = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
           "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def site_files(root):
    return sorted(glob.glob(os.path.join(root, "*.csv")))


def load_site(path, columns=None):
    df = pd.read_csv(path)
    cols = columns if columns is not None else NUMERIC
    out = df[cols].copy()
    # Time-based interpolation for the small missing fraction, then edge fill.
    out = out.interpolate(method="linear", limit_direction="both")
    out = out.bfill().ffill()
    station = df["station"].iloc[0]
    return out, station
