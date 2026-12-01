"""Paired win rates, FDR quantiles, and runtime for the full baseline run."""
import numpy as np
import pandas as pd

df = pd.read_csv("baseline_full.csv")
piv = df.pivot_table(index=["n_latent", "client", "seed"],
                     columns="method", values="FDR")
others = [c for c in piv.columns if c != "adaptive"]

print("=== paired FDR: adaptive vs each baseline across 20 units ===")
for c in others:
    wins = int((piv["adaptive"] < piv[c]).sum())
    ties = int((piv["adaptive"] == piv[c]).sum())
    losses = int((piv["adaptive"] > piv[c]).sum())
    print(f"{c:15s} wins {wins}/20  ties {ties}  losses {losses}")

print("\n=== FDR quantiles across 20 units ===")
rows = []
for m, g in df.groupby("method"):
    rows.append({"method": m, "p50": np.quantile(g["FDR"], .5),
                 "p95": np.quantile(g["FDR"], .95),
                 "max": g["FDR"].max()})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n=== mean runtime, seconds per unit ===")
print(df.groupby("method")["seconds"].mean().round(1).to_string())
