"""Numerical check of the FWL upper bound on bias-induced partial correlation."""

import numpy as np

rng = np.random.RandomState(11)
n = 3000

# Two independent innovations, no causal edge between them.
eA = rng.normal(size=n)
eB = rng.normal(size=n)

# Distinct drifting seasons, so the two variables co-move only through season.
t = np.arange(n)


def chirp_season(p0, rate):
    inst = p0 * (1 + rate * t / n)
    return np.sin(2 * np.pi * np.cumsum(1 / inst))


# Shared drifting season (same base frequency), the setting that creates lagged
# false edges; only the innovations are independent.
sA = chirp_season(20, 0.5)
sB = chirp_season(20, 0.5)
yA, yB = sA + eA, sB + eB


def fixed_fit(y, period):
    D = np.column_stack([np.ones(n), t,
                         np.sin(2 * np.pi * t / period),
                         np.cos(2 * np.pi * t / period)])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return D @ beta


# Misspecified fixed-period residuals: r = innovation + deterministic bias d.
fitA, fitB = fixed_fit(yA, 20), fixed_fit(yB, 20)
rA, rB = yA - fitA, yB - fitB
dA, dB = rA - eA, rB - eB      # all deterministic residue (season, trend, level)
assert np.allclose(rA, eA + dA)
assert np.allclose(rB, eB + dB)

# Align lag-one test: X = A lag1, Y = B current, Z = B own lag1.
X, Y, Z = rA[:-1], rB[1:], rB[:-1]
m = len(Y)
Zd = np.column_stack([np.ones(m), Z])
Pz = Zd @ np.linalg.lstsq(Zd, np.eye(m), rcond=None)[0]
M = np.eye(m) - Pz
rX, rY = M @ X, M @ Y
rho = rX @ rY / (np.linalg.norm(rX) * np.linalg.norm(rY))

# Project the innovation and the bias with the same FWL operator.
miX, miY = M @ eA[:-1], M @ eB[1:]
mdX, mdY = M @ dA[:-1], M @ dB[1:]
rho_innov = miX @ miY / (np.linalg.norm(miX) * np.linalg.norm(miY))
bound = (np.linalg.norm(mdX) * np.linalg.norm(mdY) /
         (np.linalg.norm(miX) * np.linalg.norm(miY)))

print("observed partial correlation rho = %.4f" % rho)
print("innovation-only partial correlation (should be ~0) = %.4f" % rho_innov)
print("FWL upper bound on bias term = %.4f" % bound)
print("BOUND HOLDS:", abs(rho) <= bound + 1e-12)
print("bias L2: ||dA||=%.3f ||dB||=%.3f"
      % (np.linalg.norm(dA) / np.sqrt(n), np.linalg.norm(dB) / np.sqrt(n)))
