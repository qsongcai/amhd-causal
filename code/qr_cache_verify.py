"""Verify truncated-QR cached RSS matches lstsq, including rank-deficient cases."""
import numpy as np

rng = np.random.RandomState(1)
n = 1000
eps = np.finfo(float).eps


def chirp_phase(p0, r, q):
    return 2 * np.pi * np.cumsum(1.0 / (p0 * (1 + r * (np.arange(n) / n) ** q)))


def multi_design(phase, H):
    t = np.arange(n)
    cols = [np.ones(n), t]
    for h in range(1, H + 1):
        cols += [np.sin(h * phase), np.cos(h * phase)]
    return np.column_stack(cols)


def svd_basis(D):
    """Return truncated-U spanning the effective rank used by lstsq (SVD)."""
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    # lstsq rcond=None cutoff: machine precision times max(m,n), scaled by largest singular value
    cutoff = s[0] * max(D.shape) * eps
    rank = int(np.sum(s > cutoff))
    return U[:, :rank]


points = [(p0, r, q) for p0 in (4, 7, 12, 24, 45, 60)
          for r in (0.0, 0.1, 0.5, 1.5)
          for q in (0.5, 1.0, 2.0, 3.0)]
y = np.cumsum(rng.normal(size=n)) + 3 * np.sin(2 * np.pi * np.arange(n) / 12)

max_err = 0.0
worst = None
for H in (1, 2, 3, 5):
    for (p0, r, q) in points:
        D = multi_design(chirp_phase(p0, r, q), H)
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        rss_lstsq = np.sum((y - D @ b) ** 2)
        Ue = svd_basis(D)
        rss_svd = y @ y - (Ue.T @ y) @ (Ue.T @ y)
        err = abs(rss_lstsq - rss_svd)
        if err > max_err:
            max_err, worst = err, (p0, r, q, H, np.linalg.matrix_rank(D))
print(f"max |RSS_lstsq - RSS_truncSVD| = {max_err:.3e} at {worst}")
print("truncated SVD matches lstsq:", max_err < 1e-8)
