import numpy as np, sys
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
def response(im, px_nm, scales=(2.0, 3.5, 6.0)):
    r = im / ndi.gaussian_filter(im, 60) - 1
    resp = np.full(r.shape, -np.inf)
    for s_nm in scales:
        s = s_nm / px_nm
        resp = np.maximum(resp, ndi.gaussian_laplace(r, s) * s * s)   # dark blob -> positive LoG
    med = np.median(resp); mad = 1.4826 * np.median(np.abs(resp - med))
    return (resp - med) / mad
def peaks(z, px_nm, thr, sep_nm=4.0):
    mx = ndi.maximum_filter(z, size=int(sep_nm / px_nm) | 1)
    return np.argwhere((z == mx) & (z > thr))
def project(P, c, px, n, th):
    dx = (P[:, 0] - c[0]) / px; dy = (P[:, 1] - c[1]) / px
    u = np.cos(th) * dx - np.sin(th) * dy; v = np.sin(th) * dx + np.cos(th) * dy
    return np.c_[n / 2 - v, n / 2 + u]
for seed in (31, 32, 33):
    d = np.load(f"scratch/rc_{seed}.npz"); im = d["im"].astype(float); px = float(d["px"]) * 1e9; c = d["centre"]; P = d["P"]; n = im.shape[0]
    z = response(im, px)
    pk = peaks(z, px, 8.0); tree = cKDTree(pk)
    best = (0, 0)
    for th in np.radians(np.arange(270, 282, 0.25)):
        dd, _ = tree.query(project(P, c, px, n, th)); sc = float((dd < 4).mean())
        if sc > best[0]: best = (sc, th)
    th = best[1]
    T = project(P, c, px, n, th)
    inside = (T[:, 0] > 50) & (T[:, 0] < n - 50) & (T[:, 1] > 50) & (T[:, 1] < n - 50)
    print(seed, "rotation %.2f deg, match at thr 8: %.3f" % (np.degrees(th), best[0]))
    for thr in (5, 6, 7, 8, 10, 12, 15):
        pk = peaks(z, px, thr); pk = pk[(pk[:, 0] > 50) & (pk[:, 0] < n - 50) & (pk[:, 1] > 50) & (pk[:, 1] < n - 50)]
        tp_t = (cKDTree(pk).query(T[inside])[0] < 5).sum() if len(pk) else 0
        tp_d = (cKDTree(T[inside]).query(pk)[0] < 5).sum() if len(pk) else 0
        print("   thr %4.1f detected %5d truth %4d recall %.2f precision %.2f count ratio %.2f" % (thr, len(pk), inside.sum(), tp_t / inside.sum(), tp_d / max(len(pk), 1), len(pk) / inside.sum()))
