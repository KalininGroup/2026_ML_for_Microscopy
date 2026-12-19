"""Image measurements shared by the two challenges: blobs, circles, edges, periods."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from .column import clean


def blobs(img, scales=(1.2, 1.8, 2.7, 4.0), n=6, sep=12):
    """Bright round spots surrounded on all sides by something darker. Returns [(u, v, scale, strength)]."""
    a = clean(img)
    a = a - np.median(a)
    a = np.clip(a / (1.4826 * np.median(np.abs(a)) + 1e-6), -8, 12)
    h, w = a.shape
    spots = []
    for sg in scales:                                   # the ring is examined only around the local maxima: 20 times faster
        c = ndi.gaussian_filter(a, sg)
        k = int(np.ceil(4 * sg))
        y, x = np.mgrid[-k:k + 1, -k:k + 1]
        r = np.hypot(x, y)
        ry, rx = np.nonzero((r > 1.9 * sg) & (r < 3.6 * sg))
        P = np.argwhere((c == ndi.maximum_filter(c, 5)) & (c > np.percentile(c[::4, ::4], 90)))
        P = P[np.argsort(-c[P[:, 0], P[:, 1]])[:4000]]
        Y, X = np.clip(P[:, :1] + ry - k, 0, h - 1), np.clip(P[:, 1:] + rx - k, 0, w - 1)
        q = c[Y, X]
        n90 = int(.9 * q.shape[1])
        s = (c[P[:, 0], P[:, 1]] - np.partition(q, n90, axis=1)[:, n90]) * sg ** .5
        spots += [(float(s[i]), int(P[i, 1]), int(P[i, 0]), sg) for i in np.argsort(-s)[:40]]
    spots.sort(reverse=True)
    out = []
    for s, u, v, sg in spots:
        if all(max(abs(u - o[0]), abs(v - o[1])) > sep for o in out):
            out.append((u, v, sg, s))
            if len(out) == n:
                break
    return out


def fit_circle(x, y, f=1.5):
    """Robust circle through points. Returns (xc, yc, r, rms of the inliers)."""
    c0 = [np.median(x), np.median(y), np.median(np.hypot(x - np.median(x), y - np.median(y)))]
    r = least_squares(lambda q: np.hypot(x - q[0], y - q[1]) - q[2], c0, loss="cauchy", f_scale=f)
    e = np.abs(np.hypot(x - r.x[0], y - r.x[1]) - r.x[2])
    k = e <= max(3 * np.median(e), 1.0)
    return (*r.x, float(np.sqrt(np.mean(e[k] ** 2))))


def round_outline(img, u, v, rmin, rmax, smooth=1.5, n=240, iters=3):
    """Outline of a bright round body: along each ray, the steepest fall of brightness. Returns circle (u, v, r, rms)."""
    a = ndi.gaussian_filter(clean(img), smooth)
    for _ in range(iters):
        th = np.arange(n) * 2 * np.pi / n
        rr = np.arange(rmin, rmax, .5)
        X, Y = u + np.outer(np.cos(th), rr), v + np.outer(np.sin(th), rr)
        P = ndi.map_coordinates(a, [Y, X], order=1, mode="nearest")
        G = -np.gradient(P, axis=1)
        G[:, :2] = G[:, -2:] = 0
        j = G.argmax(1)
        w = G[np.arange(n), j]
        k = w > .3 * np.median(w)
        r = rr[j]
        u, v, r0, rms = fit_circle(u + np.cos(th[k]) * r[k], v + np.sin(th[k]) * r[k])
        rmin, rmax = max(2., .8 * r0), 1.25 * r0
    return u, v, r0, rms


def cross(im, arm=16):
    """Alignment cross of the chip in the 100x overview: (u, v, strength). All four arms must be brighter than around."""
    a, n = ndi.gaussian_filter(clean(im), .8), arm + 6
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    ax, ay = abs(x), abs(y)
    a = a.astype(np.float32)
    mean = lambda k: cv2.filter2D(a, -1, (k / k.sum()).astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    arms = [mean(k) for k in ((x > 3) & (ay <= 1) & (ax <= arm), (x < -3) & (ay <= 1) & (ax <= arm),
                              (y > 3) & (ax <= 1) & (ay <= arm), (y < -3) & (ax <= 1) & (ay <= arm))]
    M = np.min(arms, 0) - mean(~((ax <= 4) & (ay <= arm + 4)) & ~((ay <= 4) & (ax <= arm + 4)))
    M[:n] = M[-n:] = np.median(M)
    M[:, :n] = M[:, -n:] = np.median(M)
    v, u = np.unravel_index(M.argmax(), M.shape)
    return int(u), int(v), float((M[v, u] - np.median(M)) / (1.4826 * np.median(np.abs(M - np.median(M)))))


def profile(img, axis, lo=0.0, hi=1.0):
    """Median brightness along the stripes. axis 0: vertical stripes (profile over x), 1: horizontal. lo, hi: part of the length used."""
    a = clean(img)
    n = a.shape[axis]
    s = slice(int(lo * n), int(hi * n))
    return np.median(a[s] if axis == 0 else a[:, s], axis=axis)


def bars(P, smooth=1.2, level=0.5, reach=5):
    """Bright bars in a profile: [(left, right)] with sub-pixel edges.

    A bar is where the profile exceeds the level between its dark floor and the typical bright value; each edge is then
    moved to the steepest slope nearby, which does not depend on the bright rim (edge effect) of the bar."""
    p = ndi.gaussian_filter1d(P, smooth)
    lo, hi = np.percentile(p, 4), np.percentile(p, 75)
    t = lo + level * (hi - lo)
    up = p > t
    d = np.diff(up.astype(int))
    L, R = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    g = np.gradient(p)

    def steepest(k, sg):
        a, b = max(k - reach, 1), min(k + reach + 1, len(g) - 2)
        z = sg * g
        j = a + int(z[a:b + 1].argmax())
        if 0 < j < len(g) - 1:
            q = z[j - 1] - 2 * z[j] + z[j + 1]
            if q < 0:
                return j + .5 * (z[j - 1] - z[j + 1]) / q
        return float(j)
    out = []
    for k in L:
        r = R[R > k]
        if len(r):
            out.append((steepest(k, 1), steepest(r[0], -1)))
    # drop slivers (noise, scratches)
    if out:
        w = np.median([b - a for a, b in out])
        out = [(a, b) for a, b in out if b - a > .5 * w]
    return np.array(out).reshape(-1, 2)


def spacing(x):
    """Mean distance of nearly equidistant positions by a straight-line fit (gaps in the series are allowed)."""
    x = np.sort(np.asarray(x))
    d = np.median(np.diff(x))
    k = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(x) / d), 1))])
    c = np.polyfit(k, x, 1)
    return float(c[0]), float(np.sqrt(np.mean((np.polyval(c, k) - x) ** 2)))


def folded(P, pmin=15, smooth=1.0):
    """Period and bar width [pixel] of a periodic profile, all periods together.

    The slope of the profile is folded at the period that makes the edges line up best. A raised bar has the two
    strongest edges: the rise on one side and the fall on the other; rims, halos and the groove floor are weaker.
    When bars and gaps are equally wide, half a period also matches well (0.8 of the true one): hence the 0.88."""
    g = np.gradient(ndi.gaussian_filter1d(P, smooth))
    g = g[4:-4] - g[4:-4].mean()
    n = len(g)
    z = 8                                                # steps of 1/8 pixel: at a whole-pixel shift sharp edges just miss
    F = np.fft.rfft(g, 4 * n)
    ac = np.fft.irfft(np.abs(F) ** 2, 4 * n * z)[:n * z] / (n - np.arange(n * z) / z)
    hi = int(n / 2.2) * z
    ac[:pmin * z] = 0
    top = ac[pmin * z:hi].max()
    k = next(i for i in range(pmin * z + 1, hi) if ac[i] > .88 * top and ac[i] == ac[max(i - 4 * z, 1):i + 4 * z + 1].max()) / z
    x = np.arange(n)

    def fold(p, m=4):
        b = np.floor((x % p) * m).astype(int)
        N = int(np.ceil(p * m))
        c = np.bincount(b, minlength=N)[:N]
        f = np.bincount(b, g, minlength=N)[:N] / np.maximum(c, 1)
        return ndi.gaussian_filter1d(f, 1.5, mode="wrap")
    ps = np.arange(.96 * k, 1.04 * k, .02 * k / n * 4)
    p = float(ps[np.argmax([(fold(q) ** 2).sum() / len(fold(q)) for q in ps])])
    f = fold(p)

    def peak(z):                                         # position of the maximum between the bins
        j = int(z.argmax())
        l, c, r = z[j - 1], z[j], z[(j + 1) % len(z)]
        return j + .5 * (l - r) / (l - 2 * c + r)
    return p, float(((peak(-f) - peak(f)) / 4) % p)
