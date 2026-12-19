"""Physics measurements from atom coordinates (any source: supplied or found in images).

si_c_ratio: projected Si-C / C-C for 3-fold Si inside the lattice. Each bond is divided by the median C-C
bond of the same direction family in the same frame, far (> 4 a) from any Si, so scan distortion and
calibration errors cancel. Same method as a2.py, written as a function.
"""
import numpy as np
from scipy.spatial import cKDTree


def lattice_rotation(p, c, a):
    t = cKDTree(p); pr = t.query_pairs(1.3 * a, output_type='ndarray')
    pr = pr[(c[pr[:, 0]] == 0) & (c[pr[:, 1]] == 0)]
    v = p[pr[:, 1]] - p[pr[:, 0]]; d = np.linalg.norm(v, axis=1); v = v[(d > 0.8 * a)]
    ang = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 60
    h, _ = np.histogram(ang, bins=60, range=(0, 60)); return np.argmax(h) + 0.5


def si_c_ratio(frames, a, min_local=15):
    """frames: list of arrays [row, col, class]. Returns dict with per-bond ratios and summary."""
    vals, nsites = [], 0
    rot = None
    for A in frames:
        if A is None or len(A) < 50: continue
        p = A[:, :2]; c = A[:, 2].astype(int); si = np.nonzero(c == 1)[0]
        if not len(si): continue
        if rot is None: rot = lattice_rotation(p, c, a)
        t = cKDTree(p); pr = t.query_pairs(1.3 * a, output_type='ndarray'); v = p[pr[:, 1]] - p[pr[:, 0]]; d = np.linalg.norm(v, axis=1)
        ang = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 180; fam = (np.floor(((ang - rot + 30) % 180) / 60)).astype(int)
        dsi = cKDTree(p[si]).query((p[pr[:, 0]] + p[pr[:, 1]]) / 2)[0] / a
        isCC = (c[pr[:, 0]] == 0) & (c[pr[:, 1]] == 0)
        ref = np.array([np.median(d[isCC & (fam == f) & (dsi > 4) & (d > 0.8 * a)]) if np.any(isCC & (fam == f) & (dsi > 4) & (d > 0.8 * a)) else np.nan for f in range(3)])
        for i in si:
            nb = [j for j in t.query_ball_point(p[i], 1.4 * a) if j != i and c[j] == 0 and np.linalg.norm(p[j] - p[i]) > 0.7 * a]
            if len(t.query_ball_point(p[i], 3 * a)) < min_local or len(nb) != 3: continue
            vv = p[nb] - p[i]; dd = np.linalg.norm(vv, axis=1); aa = np.degrees(np.arctan2(vv[:, 0], vv[:, 1])) % 180
            ff = (np.floor(((aa - rot + 30) % 180) / 60)).astype(int); r = dd / ref[ff]
            if np.all(np.isfinite(r)): vals += list(r); nsites += 1
    vals = np.array(vals)
    if not len(vals): return dict(n_sites=0, n_bonds=0)
    return dict(n_sites=nsites, n_bonds=len(vals), median=float(np.median(vals)), sem=float(1.2533 * vals.std() / np.sqrt(len(vals))))
