"""Check the exact level of the phase-randomization gate under the null."""

import numpy as np

rng = np.random.RandomState(3)
n = 500
K = 100
alpha = 0.01

# Fixed chirp basis used as the test statistic carrier.
t = np.arange(n)
inst = 20 * (1 + 0.5 * t / n)
phase = 2 * np.pi * np.cumsum(1 / inst)
basis = np.column_stack([np.sin(phase), np.cos(phase)])
Q = basis @ np.linalg.lstsq(basis, np.eye(n), rcond=None)[0]


def energy(x):
    # Explained energy of x projected onto the fixed chirp basis.
    return np.sum((Q @ x) ** 2)


def phase_surrogates(x, k):
    F = np.fft.rfft(x)
    mag = np.abs(F)
    out = []
    for _ in range(k):
        ph = rng.uniform(0, 2 * np.pi, len(F))
        S = mag * np.exp(1j * ph)
        S[0] = F[0]
        S[-1] = F[-1]
        out.append(np.fft.irfft(S, n))
    return out


reps = 400
pvals = []
for _ in range(reps):
    # Null data: strongly autocorrelated AR(1) red noise, no coherent season.
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.8 * x[i - 1] + e[i]
    x = x - x.mean()
    E = energy(x)
    null_E = [energy(s) for s in phase_surrogates(x, K)]
    p = (1 + sum(ne >= E for ne in null_E)) / (K + 1)
    pvals.append(p)

pvals = np.array(pvals)
rej = np.mean(pvals < alpha)
print("reps=%d, nominal alpha=%.3f" % (reps, alpha))
print("observed rejection rate under H0 = %.4f" % rej)
print("minimum p-value over reps = %.4f" % pvals.min())
print("LEVEL CONTROLLED (rejection <= alpha):", rej <= alpha + 1e-12)
