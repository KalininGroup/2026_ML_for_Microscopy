"""Register all frames to frame 0 (composed frame-to-frame affine maps from matched atoms) and track Si atoms.
Output track.npz: per frame registered coordinates (Å) + class, and Si link table."""
import numpy as np
from scipy.spatial import cKDTree
from common import load, PX

def affine(a, b):
    tb = cKDTree(b); M = np.vstack([np.eye(2), np.zeros(2)])
    best = max(((dy, dx) for dy in np.arange(-4, 4.01, 0.2) for dx in np.arange(-4, 4.01, 0.2)),
               key=lambda s: (tb.query(a + s)[0] < 0.4).sum())
    M[2] = best
    for _ in range(4):
        d, j = tb.query(np.c_[a, np.ones(len(a))] @ M); ok = d < 0.5
        M, *_ = np.linalg.lstsq(np.c_[a[ok], np.ones(ok.sum())], b[j[ok]], rcond=None)
    return M, ok.mean()

S, F = load()
X = [f[:, :2] * PX for f in F]; cls = [f[:, 2].astype(int) for f in F]
# map frame t coords into frame 0: compose inverse maps (t -> t-1 -> ... -> 0)
to0 = [np.vstack([np.eye(2), np.zeros(2)])]; fr = []
for t in range(1, len(F)):
    M, f = affine(X[t], X[t - 1]); fr.append(f)  # maps t -> t-1
    A = np.vstack([np.c_[M[:2], [0, 0]], np.r_[M[2], 1]])  # 3x3 homogeneous (row-vector convention)
    P = np.vstack([np.c_[to0[-1][:2], [0, 0]], np.r_[to0[-1][2], 1]])
    C = A @ P; to0.append(np.vstack([C[:2, :2], C[2, :2]]))
R = [np.c_[x, np.ones(len(x))] @ M for x, M in zip(X, to0)]
print("matched fraction consecutive: mean %.2f min %.2f" % (np.mean(fr), np.min(fr)))
print("total drift of frame 49 origin (Å):", to0[-1][2].round(1), " linear part:", to0[-1][:2].round(3).tolist())
nsi = [int((c == 1).sum()) for c in cls]; nat = [len(c) for c in cls]
print("atoms per frame", min(nat), "-", max(nat), "; Si per frame", min(nsi), "-", max(nsi), "mean %.1f" % np.mean(nsi))
np.savez_compressed("track.npz", R=np.array(R, dtype=object), cls=np.array(cls, dtype=object), to0=np.array(to0), PX=PX)
