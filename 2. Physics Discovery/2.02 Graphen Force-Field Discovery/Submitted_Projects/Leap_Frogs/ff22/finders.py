"""Atom finders for bias tests: seeded centroid (no climbing), and joint multi-Gaussian fit (remedy for tail overlap)."""
import numpy as np
from scipy.optimize import least_squares
PX = 0.1587

def _win(img, i, j, w):
    return img.take(range(i - w, i + w + 1), axis=0, mode="wrap").take(range(j - w, j + w + 1), axis=1, mode="wrap")

def centroid(img, xy, win=2):
    out = []
    for x, y in xy:
        i, j = int(round(x / PX)), int(round(y / PX)); sl = _win(img, i, j, win); sl = sl - sl.min(); w = np.arange(-win, win + 1)
        out.append(((i + (sl.sum(1) * w).sum() / sl.sum()) * PX, (j + (sl.sum(0) * w).sum() / sl.sum()) * PX))
    return np.array(out)

def joint_gauss(img, xy, sel, rad=4.0):
    """Fit all atoms within rad of the selected atoms with one Gaussian each (shared width per species pass), background const."""
    n0, n1 = img.shape; L = np.array([n0, n1]) * PX
    c = xy[sel].mean(0); d = (xy - c + L / 2) % L - L / 2; use = np.where(np.hypot(*d.T) < rad + 2.0)[0]
    P = c + d[use]  # unwrapped coordinates near c
    gi = np.arange(int((c[0] - rad) / PX), int((c[0] + rad) / PX) + 1); gj = np.arange(int((c[1] - rad) / PX), int((c[1] + rad) / PX) + 1)
    X, Y = np.meshgrid(gi * PX, gj * PX, indexing="ij"); data = img[np.ix_(gi % n0, gj % n1)]
    amp0 = np.array([img[int(round(p[0] / PX)) % n0, int(round(p[1] / PX)) % n1] for p in P])
    def model(q):
        pos = q[:2 * len(P)].reshape(-1, 2); A = q[2 * len(P):3 * len(P)]; s = q[-2]; b = q[-1]
        m = b + sum(A[k] * np.exp(-((X - pos[k, 0]) ** 2 + (Y - pos[k, 1]) ** 2) / (2 * s * s)) for k in range(len(P)))
        return (m - data).ravel()
    q0 = np.r_[P.ravel(), amp0, 0.35, data.min()]
    r = least_squares(model, q0, method="trf")
    pos = r.x[:2 * len(P)].reshape(-1, 2)
    res = xy.copy(); res[use] = pos; return res
