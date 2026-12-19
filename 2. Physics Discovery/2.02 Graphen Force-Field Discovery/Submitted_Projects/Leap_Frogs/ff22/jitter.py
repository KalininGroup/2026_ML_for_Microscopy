"""Localisation error from frame-to-frame jitter of matched atoms.
Centroids in STEM are time averages (dwell >> vibration period), so their spread is noise + distortion, not thermal motion."""
import numpy as np
from scipy.spatial import cKDTree
from common import load, PX

S, F = load()
res_aff, res_loc, n_match = [], [], []
for t in range(len(F) - 1):
    a, b = F[t][:, :2] * PX, F[t + 1][:, :2] * PX
    # drift first: shift that maximises matches, then iterate affine fit + re-match
    tb = cKDTree(b); M = np.vstack([np.eye(2), np.zeros(2)])
    best = max(((dy, dx) for dy in np.arange(-3, 3.01, 0.2) for dx in np.arange(-3, 3.01, 0.2)),
               key=lambda s: (tb.query(a + s)[0] < 0.4).sum())
    M[2] = best
    for _ in range(3):
        ap = np.c_[a, np.ones(len(a))] @ M
        d, j = tb.query(ap); ok = d < 0.5
        A, B = a[ok], b[j[ok]]
        X = np.c_[A, np.ones(len(A))]
        M, *_ = np.linalg.lstsq(X, B, rcond=None)
    r = B - X @ M
    # remove smooth non-linear distortion: subtract mean residual of neighbours within 6 Å (excluding self)
    t2 = cKDTree(A); nb = t2.query_ball_point(A, 6.0)
    rl = np.array([r[i] - r[[k for k in n if k != i]].mean(0) if len(n) > 3 else np.nan * r[i] for i, n in enumerate(nb)])
    rl = rl[~np.isnan(rl[:, 0])]
    res_aff.append(r); res_loc.append(rl); n_match.append(ok.mean())
ra, rl = np.vstack(res_aff), np.vstack(res_loc)
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)
print("matched fraction %.2f" % np.mean(n_match))
print("affine residual  sd(row,col) Å:", ra.std(0).round(3), " robust:", mad(ra).round(3))
print("local residual   sd(row,col) Å:", rl.std(0).round(3), " robust:", mad(rl).round(3))
# per-frame sigma_loc = residual/sqrt(2) (two independent frames); local filter adds ~ (1+1/n) factor, ignore (n~40)
s = mad(rl).mean() / np.sqrt(2)
print("sigma_loc per coordinate ≈ %.3f Å  -> expected bond-length sd from noise ≈ %.3f Å" % (s, np.sqrt(2) * s))
np.save("out_jitter.npy", rl)
