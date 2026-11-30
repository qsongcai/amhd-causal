"""Export electricity daily shapes and prewhitened innovation pools to npz."""

import numpy as np
import pandas as pd

raw = pd.read_csv("electricity.txt", header=None)
n0 = len(raw)
t0 = np.arange(n0)
hour = t0 % 24


def get_shape(c):
    y = raw[c].to_numpy(float)
    b = np.polyfit(t0, y, 1)
    z = y - np.polyval(b, t0)
    sh = np.array([z[hour == h].mean() for h in range(24)])
    return (sh - sh.mean()) / sh.std()


def get_pool(c):
    y = raw[c].to_numpy(float)
    b = np.polyfit(t0, y, 1)
    z = y - np.polyval(b, t0)
    daily = np.array([z[hour == h].mean() for h in range(24)])[hour]
    r = z - daily
    a = np.sum(r[1:] * r[:-1]) / np.sum(r[:-1] ** 2)
    inn = r[1:] - a * r[:-1]
    return (inn - inn.mean()) / inn.std()


out = {}
for c in (100, 200):
    out[f"shape{c}"] = get_shape(c)
    out[f"innov{c}"] = get_pool(c)

np.savez("elec_components.npz", **out)
d = np.load("elec_components.npz")
print("saved:", [(k, d[k].shape) for k in d.files])
