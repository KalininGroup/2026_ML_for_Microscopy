"""Width of raised lines seen from above: in every row the steepest outer fall of brightness, averaged over rows and lines."""
import numpy as np
from scipy import ndimage as ndi

from semlib.column import clean


def line_widths(im, px, reach=22e-9, smooth=3e-9, level=.35, wmin=90e-9, full=False, near=None):
    """im: image with vertical bright lines on a dark floor. Returns width and period [m], the scatter of the line means [m],
    and the number of lines. The average profile finds the lines, every row (smoothed over 5 rows) gives its own edges:
    near: approximate edges [pixel], if already known. An average over the rows would smear the rough edges and shift the steepest point."""
    a = clean(im)
    h, w = a.shape
    P = ndi.gaussian_filter1d(np.median(a, 0), max(6e-9 / px, 1.))
    lo, hi = np.percentile(P, 6), np.percentile(P, 85)
    m = P > lo + level * (hi - lo)
    n = max(int(.5 * wmin / px), 2)
    m = ndi.binary_opening(ndi.binary_closing(np.pad(m, n, mode="edge"), iterations=n // 2 + 1), iterations=n // 3 + 1)[n:-n]
    e = np.flatnonzero(np.diff(m.astype(int)))
    pairs = [(x, z) for x, z in zip(e, e[1:]) if m[x + 1]] if near is None else [(int(x), int(z)) for x, z in near]
    s = ndi.gaussian_filter(a, (2, max(smooth / px, .8)))
    g = np.gradient(s, axis=1)
    k = max(int(reach / px), 4)
    rows = np.arange(4, h - 4, 3)

    def edge(x, sg):
        lo_, hi_ = max(x - k, 1), min(x + k + 1, w - 1)
        z = sg * g[rows][:, lo_:hi_]
        j = np.clip(z.argmax(1), 1, z.shape[1] - 2)
        q = np.arange(len(rows))
        l, c, r = z[q, j - 1], z[q, j], z[q, j + 1]
        return lo_ + j + np.clip(.5 * (l - r) / np.minimum(l - 2 * c + r, -1e-9), -.5, .5)
    L, R = [], []
    for x, z in pairs:
        if x > k and z < w - k - 1:
            L.append(edge(x, 1)), R.append(edge(z, -1))
    if not L:
        return None
    if full:
        return [(float(np.mean(l) * px), float(np.mean(r) * px)) for l, r in zip(L, R)]
    W = np.array([np.mean(ndi.median_filter(r - l, 5)) for l, r in zip(L, R)])
    ok = np.abs(W / np.median(W) - 1) < .12
    C = np.array([np.mean(l + r) / 2 for l, r in zip(L, R)])[ok]
    T = np.diff(C) if len(C) > 1 else np.array([np.nan])
    return float(W[ok].mean() * px), float(np.median(T) * px), float(W[ok].std() * px), int(ok.sum())


def teeth(P, w, tol=.12):
    """Approximate edges [pixel] of raised lines of about w pixels in a profile: a strong rise and the strong fall w later."""
    g = np.gradient(ndi.gaussian_filter1d(P, 1.5))
    g[:4] = g[-4:] = 0
    pk = lambda z: [i for i in range(6, len(z) - 6) if z[i] > .4 * np.sort(z)[-8] and z[i] == z[i - 6:i + 7].max()]
    L, R = pk(g), pk(-g)
    return [(a, b) for a in L for b in R if abs((b - a) / w - 1) < tol]
