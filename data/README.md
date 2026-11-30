# Data

This directory holds the processed seasonal skeleton and explains how to
obtain the raw source.

## Processed file (included)

- `elec_components.npz`: the empirical daily seasonal shapes and the
  prewhitened innovation pools used by the semi-synthetic generator. The
  arrays are `shape100`, `innov100`, `shape200`, and `innov200`, one pair for
  each source client. This is the only data file required to reproduce the
  semi-synthetic experiments.

## Raw source (not included)

The raw file is about 91 MB and is not stored in the repository. It derives
from the UCI Electricity Load Diagrams 2011-2014 dataset (the hourly
electricity load data also known as the `electricity` benchmark).

To rebuild the processed file from scratch:

1. Download the UCI Electricity Load Diagrams dataset and prepare the hourly
   numeric matrix used by the benchmark, saved as `electricity.txt` with no
   header.
2. Place `electricity.txt` in this directory.
3. Run, from the repository root:

```
python code/export_elec_components.py
```

The script reads `electricity.txt`, extracts the normalized daily shape and
the AR-prewhitened innovation pool for clients 100 and 200, and writes
`elec_components.npz`.

## Real-data checks

The real-data qualitative checks use two public datasets that are likewise
not bundled here: the UCI Beijing Multi-Site Air Quality (PRSA2017) data and
the UCI Bike Sharing hourly data. The loading scripts under `code/`
(`real_prsa_window.py` and `real_bike_window.py`) expect these datasets in
the local working directory.
