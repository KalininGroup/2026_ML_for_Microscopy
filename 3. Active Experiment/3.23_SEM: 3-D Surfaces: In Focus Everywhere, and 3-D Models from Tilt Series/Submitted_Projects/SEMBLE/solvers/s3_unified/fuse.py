"""One fusion for every specimen: triangulate the saved RoMa matches, keep points that 2 pairs agree on.
All sizes follow the task: vote cell = K_VOTE x tau, point cell = tau / 3, height limits -0.3 .. 0.5 x region."""
import numpy as np
from cams import load_series
from sparse import triangulate


def fuse(data, tau, k_vote=0.75, min_votes=2, reproj=1.0, cert=0.1, zlo=-0.5, zhi=1.2, roma="roma", maxdt=10):
    meta, cams, _ = load_series(data)
    idx = {c.name: c for c in cams}
    roi = meta["roi_size_um"]
    half = roi / 2 * 1.02
    P, pid = [], []
    for k, f in enumerate(sorted((data / roma).glob("*.npz"))):
        a, b = f.stem.split("__")
        if abs(int(a[1:3]) - int(b[1:3])) > maxdt:
            continue
        d = np.load(f)
        X, e = triangulate(idx[a], idx[b], d["pA"].astype(np.float64), d["pB"].astype(np.float64))
        ok = (e < reproj) & (d["c"] > cert) & (np.abs(X[:, :2]) < half).all(1) & (X[:, 2] > zlo * roi) & (X[:, 2] < zhi * roi)
        P.append(X[ok])
        pid.append(np.full(ok.sum(), k))
    P, pid = np.concatenate(P), np.concatenate(pid)
    _, inv = np.unique(np.floor(P / (k_vote * tau)).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel().astype(np.int64)
    votes = np.bincount(np.unique(inv * 1000 + pid) // 1000, minlength=inv.max() + 1)
    P = P[votes[inv] >= min_votes]
    _, u = np.unique(np.floor(P / (tau / 3)).astype(np.int64), axis=0, return_index=True)
    return P[u]
