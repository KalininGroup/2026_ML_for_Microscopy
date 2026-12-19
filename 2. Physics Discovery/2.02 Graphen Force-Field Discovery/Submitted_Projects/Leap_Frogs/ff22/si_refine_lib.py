"""Shared pieces of the Si/C position refinement (used by si_refine.py and c_noise.py)."""
import numpy as np
from scipy.optimize import least_squares


def fit_blob(img, rc, h=6):
    """Gaussian fit to the bright blob near pixel rc=(row, col). Returns (refined rc or None, params) or None at the border."""
    r0, c0 = np.round(rc).astype(int)
    if min(r0, c0) < h or max(r0, c0) >= img.shape[0] - h: return None
    p = img[r0 - h:r0 + h + 1, c0 - h:c0 + h + 1]; yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    f = lambda q: (q[0] + q[1] * np.exp(-((yy - q[2]) ** 2 + (xx - q[3]) ** 2) / (2 * q[4] ** 2)) - p).ravel()
    q = least_squares(f, [p.min(), p.max() - p.min(), 0, 0, 2.0], bounds=([-1, 0, -3, -3, 0.8], [2, 5, 3, 3, 5])).x
    return (None, q) if np.hypot(q[2], q[3]) > 2.9 else (np.array([r0 + q[2], c0 + q[3]]), q)


def local_shift(R, cls, trees, t, p, r=8.0):
    """Local registration t -> t+1: median shift of C atoms 2.2-r Å around p (registered Å)."""
    a = R[t]; idx = [i for i in trees[t].query_ball_point(p, r) if cls[t][i] == 0 and np.hypot(*(a[i] - p)) > 2.2]
    if len(idx) < 8: return None
    dd, j = trees[t + 1].query(a[idx]); ok = dd < 1.0
    return None if ok.sum() < 8 else np.median(R[t + 1][j[ok]] - a[idx][ok], 0)
