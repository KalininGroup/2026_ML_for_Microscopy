"""Which crystal (au, si, sto) and which cubic lattice parameter, from a spot pattern with a known scale.

Spots are local maxima above the background of their ring, measured together with their opposite. For each crystal the allowed
reflections give 1/d = sqrt(h2+k2+l2)/a : the parameter a is fitted to the spots, and the crystal that places them best wins.
The tabulated a is used only to look near it (+-4 %), never as the answer."""
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter

A0 = dict(au=4.078, si=5.431, sto=3.905)
KINDS = dict(au=lambda h, k, l: h % 2 == k % 2 == l % 2, si=lambda h, k, l: (h % 2 == k % 2 == l % 2) and not (h % 2 == 0 and (h + k + l) % 4), sto=lambda h, k, l: True)


def families(kind, kmax):
    n = {}
    for h in range(0, 9):
        for k in range(0, h + 1):
            for l in range(0, k + 1):
                if h and KINDS[kind](h, k, l) and np.sqrt(h * h + k * k + l * l) / A0[kind] < max(kmax * 1.05, 2 / A0[kind]): n[h * h + k * k + l * l] = 1
    return np.sqrt(np.array(sorted(n), float))[:200] if n else np.array([dict(au=3, si=3, sto=1)[kind]]) ** .5


def spots(p, floor=4.):
    n = p.shape[0]; c = n // 2; l = np.log1p(gaussian_filter(p, .8) / max(p.sum(), 1) * 3e6); y, x = np.indices(p.shape); r = np.hypot(x - c, y - c); k = r.astype(int)
    med = np.array([np.median(l[k == i]) if (k == i).any() else 0 for i in range(k.max() + 1)]); mad = np.array([np.median(np.abs(l[k == i] - med[i])) * 1.48 if (k == i).any() else 1 for i in range(k.max() + 1)])
    z = (l - gaussian_filter(med, 1)[k]) / (gaussian_filter(mad, 2)[k] + .12); out = []
    s = gaussian_filter(p, .8); m = (z > floor) & (s == maximum_filter(s, 9)) & (r > .12 * n) & (np.minimum(np.minimum(x, y), n - 1 - np.maximum(x, y)) > 2)
    for i, j in zip(*np.nonzero(m)):
        q = []
        for a, b in ((i, j), (2 * c - i, 2 * c - j)):                                        # the spot and its opposite: the centre cancels out
            if 3 <= a < n - 3 and 3 <= b < n - 3:
                w = p[a - 3:a + 4, b - 3:b + 4]; w = np.clip(w - np.median(w), 0, None) ** 1.
                if w.sum() > 0: g = np.arange(-3, 4); q.append((a + (w.sum(1) @ g) / w.sum(), b + (w.sum(0) @ g) / w.sum()))
        if len(q) == 2: out.append((np.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) / 2, z[i, j], l[i, j] - med[k[i, j]]))
        elif q: out.append((np.hypot(q[0][0] - c, q[0][1] - c), z[i, j] * .5, l[i, j] - med[k[i, j]]))
    return np.array(out).reshape(-1, 3)


def identify(p, kpx):
    s = spots(p)
    if len(s) < 2: s = spots(p, 2.5)
    g, w = s[:, 0] * kpx, np.sqrt(np.clip(s[:, 2], 0, 6)); best = {}; tol = max(.6 * kpx, .003)
    for kind in A0:
        f = families(kind, g.max()); top = None
        for a in np.arange(.96, 1.0401, .002) * A0[kind]:
            e = np.abs(g[:, None] - f[None] / a).min(1); c = (w * np.minimum((e / tol) ** 2, 1)).sum() / w.sum()
            if top is None or c < top[0]: top = (c, a)
        a = top[1]
        for _ in range(8):
            j = np.abs(g[:, None] - f[None] / a).argmin(1); e = g - f[j] / a; m = np.abs(e) < 1.5 * tol; v = w[m] * g[m] ** 0; a = a if m.sum() == 0 else 1 / ((v * f[j][m] * g[m]).sum() / (v * f[j][m] ** 2).sum())
        dens = len(f) * 2 * tol / g.max()                                                    # share of random spots that would fit anyway
        seen = np.mean([(np.abs(g - q / a) < 1.5 * tol).any() for q in f[:4]])
        best[kind] = (float((w * np.minimum((e / tol) ** 2, 1)).sum() / w.sum() + .6 * dens - .3 * seen + 4 * abs(a / A0[kind] - 1)), a)
    o = sorted(best, key=lambda k: best[k][0]); return o[0], best[o[0]][1], best[o[1]][0] - best[o[0]][0], len(s)


if __name__ == "__main__":
    import csv, sys
    D = "../../ext/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data/"
    for r in csv.DictReader(open(D + "cases.csv")):
        if r["part"] != "ctf": k, a, m, n = identify(np.load(D + r["file"])["pattern"], float(r["k_per_px_invA"])); print(r["case"], r["camera_length_mm"], r["counts_per_px"], k, "a %.3f (table %.3f, %+.3f)" % (a, A0[k], a - A0[k]), "margin %.2f spots %d" % (m, n))
