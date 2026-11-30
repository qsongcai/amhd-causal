"""Spectral fundamental-period selection.

The DCD variance-maximization selector tends to return an integer multiple of
the true period because STL can absorb the signal at harmonic periods. This
module instead estimates the fundamental frequency from the periodogram.

For every candidate fundamental period, the power at the base frequency and
all of its in-band harmonics is aggregated. Only the true fundamental has
energy at every harmonic, so aggregating harmonic power selects the base
period rather than a harmonic. A noise-floor gate returns ``None`` when no
candidate is clearly significant.
"""

from __future__ import annotations

import numpy as np


def _detrend(y):
    t = np.arange(len(y))
    design = np.column_stack([np.ones_like(t), t])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def _periodogram(y):
    y = _detrend(np.asarray(y, dtype=float))
    n = len(y)
    window = np.hanning(n)
    spectrum = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(n, d=1.0)
    power = np.abs(spectrum) ** 2
    return freqs, power


def _local_prominence(power, idx, half_window=5):
    """Ratio of a bin's power to the median power in its local neighborhood."""
    lo = max(1, idx - half_window)
    hi = min(len(power), idx + half_window + 1)
    neighbors = np.concatenate([power[lo:idx], power[idx + 1:hi]])
    background = np.median(neighbors) if len(neighbors) else 1.0
    return power[idx] / max(background, 1e-12)


def spectral_period(series, max_period=50, prominence_threshold=10.0):
    """Return the estimated fundamental period, or ``None`` if not significant.

    The candidate period is selected by aggregating harmonic power, which
    favors the true fundamental. Significance is decided by the local
    prominence of the base peak so that smooth red-noise spectra are rejected.
    """
    freqs, power = _periodogram(series)
    n = len(series)

    best_period = None
    best_score = -np.inf

    for period in range(2, max_period + 1):
        f0 = 1.0 / period
        harmonic_powers = []
        k = 1
        while k * f0 < 0.5:
            idx = int(round(k * f0 * n))
            if 0 < idx < len(power):
                harmonic_powers.append(power[idx])
            k += 1
        if not harmonic_powers:
            continue
        score = np.mean(harmonic_powers)
        if score > best_score:
            best_score = score
            best_period = period

    base_idx = int(round(n / best_period)) if best_period else 0
    prominence = _local_prominence(power, base_idx) if base_idx else 0.0
    if prominence < prominence_threshold:
        return None
    return best_period
