"""Part B: specimen and cubic lattice parameter from a zone-axis spot pattern.

1. Spots: local maxima of a background-subtracted, lightly smoothed pattern; sub-pixel position from a Gaussian-
   weighted centroid.
2. 2D reciprocal lattice: every candidate pair of short spot vectors is tried as a basis; the one that indexes the
   most spots (integer (m, n) within 0.15) wins; then a weighted least-squares fit of r_i = c + m_i b1 + n_i b2 over
   all indexed spots (the centre is a free parameter, so the direct beam's saturation does not matter).
3. Identification by the reduced basis: Au [110] / Si [110] (two 111 vectors at 70.53 deg; |g111| = sqrt(3)/a) and
   SrTiO3 [001] (two 100 vectors at 90 deg; |g100| = 1/a). The specimen is the one whose predicted basis, at its
   nominal lattice parameter, matches best (relative length error plus angle error); a is then the least-squares
   value from both basis vectors.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

SPEC = {  # nominal a (A), angle between reduced basis vectors (deg), |g| of basis in units of 1/a
    "au": dict(a=4.078, ang=70.5288, gnorm=np.sqrt(3)),
    "si": dict(a=5.431, ang=70.5288, gnorm=np.sqrt(3)),
    "sto": dict(a=3.905, ang=90.0, gnorm=1.0),
}


def find_spots(p, sigma=1.0, nmax=80, rel=None):
    p = np.asarray(p, dtype=np.float64)
    floor = max(np.percentile(p, 50), 1e-6 * p.max())
    Lg = np.log(gaussian_filter(p, sigma) + floor)
    bg = np.log(np.exp(gaussian_filter(Lg, 8)))
    d = Lg - bg
    mx = maximum_filter(d, size=7)
    thr = rel if rel is not None else 1.0
    ys, xs = np.nonzero((d == mx) & (d > thr))
    v = d[ys, xs]; o = np.argsort(-v)[:nmax]
    ys, xs, v = ys[o], xs[o], v[o]
    pts = []
    n = p.shape[0]
    yy, xx = np.mgrid[-3:4, -3:4]
    for y, x, w in zip(ys, xs, v):
        if y < 3 or x < 3 or y >= n - 3 or x >= n - 3:
            continue
        win = np.clip(p[y - 3:y + 4, x - 3:x + 4] - np.median(p[max(0, y - 8):y + 9, max(0, x - 8):x + 9]), 0, None)
        win = win * np.exp(-(yy ** 2 + xx ** 2) / (2 * 2.0 ** 2))
        sw = win.sum()
        if sw <= 0:
            continue
        pts.append((x + (win * xx).sum() / sw, y + (win * yy).sum() / sw, w))
    return np.array(pts)


def lattice_fit(pts, centre_guess):
    xy, w = pts[:, :2], pts[:, 2]
    c0 = np.array(centre_guess, float)
    # the direct beam: brightest spot near the centre guess
    dc = np.hypot(*(xy - c0).T)
    cand = np.nonzero(dc < 12)[0]
    if len(cand):
        c0 = xy[cand[np.argmax(w[cand])]]
    vec = xy - c0
    r = np.hypot(*vec.T)
    ok = r > 3
    vec, wv, r = vec[ok], w[ok], r[ok]
    short = np.argsort(r)[:16]
    best = None
    for i in short:
        for j in short:
            if j <= i:
                continue
            b = np.array([vec[i], vec[j]]).T
            if abs(np.linalg.det(b)) < 4:
                continue
            mn = np.linalg.solve(b, vec.T).T
            err = np.abs(mn - np.round(mn)).max(1)
            idx = err < 0.15
            # prefer: many indexed spots, then small cell (true primitive basis)
            key = (idx.sum(), -abs(np.linalg.det(b)))
            if best is None or key > best[0]:
                best = (key, b, idx, np.round(mn))
    if best is None:
        return None
    _, b, idx, mn = best
    # weighted LS: xy = c + m b1 + n b2 (centre free); include the direct beam as (0,0)
    M = mn[idx]
    X = np.c_[np.ones(len(M)), M]  # [1, m, n]
    Y = xy[ok][idx]
    W = np.sqrt(wv[idx] / wv[idx].max())
    sol, *_ = np.linalg.lstsq(X * W[:, None], Y * W[:, None], rcond=None)
    c, b1, b2 = sol[0], sol[1], sol[2]
    res = Y - X @ sol
    # Gauss (Lagrange) reduction to the shortest basis
    for _ in range(20):
        if b1 @ b1 > b2 @ b2:
            b1, b2 = b2, b1
        mu = np.round((b1 @ b2) / (b1 @ b1))
        if mu == 0:
            break
        b2 = b2 - mu * b1
    return dict(c=c, b1=b1, b2=b2, n=int(idx.sum()), rms=float(np.sqrt((res ** 2).sum(1).mean())))


def analyse(p, kpx):
    p = np.asarray(p, dtype=np.float64)
    pts = find_spots(p)
    n = p.shape[0]
    L = lattice_fit(pts, (n / 2, n / 2))
    if L is None:
        return dict(specimen="au", a_A=SPEC["au"]["a"], note="no lattice")
    g1, g2 = np.hypot(*L["b1"]) * kpx, np.hypot(*L["b2"]) * kpx
    ang = np.degrees(np.arccos(abs(L["b1"] @ L["b2"]) / (np.hypot(*L["b1"]) * np.hypot(*L["b2"]))))
    ang = max(ang, 180 - ang) if ang < 45 else ang  # reduced basis angle in [60, 90]
    scores = {}
    for s, S in SPEC.items():
        gn = S["gnorm"] / S["a"]
        scores[s] = abs(np.log(g1 / gn)) + abs(np.log(g2 / gn)) + abs(ang - S["ang"]) / 30
    spec = min(scores, key=scores.get)
    S = SPEC[spec]
    # a from both basis vectors: |g| = gnorm / a  ->  a = gnorm / |g| (geometric mean of the two)
    a = S["gnorm"] / np.sqrt(g1 * g2)
    return dict(specimen=spec, a_A=float(a), g1=g1, g2=g2, ang=float(ang), nspots=L["n"], rms_px=L["rms"], scores=scores)
