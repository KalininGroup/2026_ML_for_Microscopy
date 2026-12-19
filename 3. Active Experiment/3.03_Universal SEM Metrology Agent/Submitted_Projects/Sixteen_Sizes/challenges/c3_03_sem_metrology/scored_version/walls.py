"""Height of a vertical wall seen at tilt t from the slices of equal depth in which the image is drawn.

Going down in the image, the upper surface comes nearer to the lens, the wall goes deeper, the lower surface comes nearer
again. Borders between slices lie where the depth is a whole number of slices D: on the surfaces every D / tan(t), seen as a rise
of brightness (the rim of the nearer slice is bright), on the wall every D tan(t), seen as a fall. Upper edge y, height h and
the phase of the slices explain all the lines of the image."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize, nnls

from semlib.column import clean

D = 62.5e-9


def gradient(fr, smooth=1.2):
    a = clean(fr)[:, 100:924]
    return np.gradient(ndi.gaussian_filter1d(a.mean(1), smooth))


def lines(y, h, p, t, px, n, d=D, reach=9):
    """Rows of the borders: rises on the upper surface, falls on the wall, rises on the lower one. y: upper edge [row],
    h: height [m], p: phase (0..1) of the first slice border below the edge."""
    k = np.arange(0, int(h * np.cos(t) / d) + 2)
    L = (p + k) * d
    top = y - (p + np.arange(reach)) * d / np.tan(t) / px
    wall = L[L < h * np.cos(t)]
    f = y + h * np.sin(t) / px
    low = f + (h * np.cos(t) - (wall[-1] if len(wall) else p * d - d) + np.arange(reach) * d) / np.tan(t) / px
    return top, y + wall * np.tan(t) / px, low


def fit_wall(fr, px, t, y0, h0, dy=12., dh=.25, d=D):
    """All readings of the wall near the first guess y0 [row], h0 [m]. Returns {slices more or less:
    (part of the profile explained, upper edge row, height [m], phase, offset)}."""
    g = gradient(fr)
    g = g / (np.std(g) + 1e-9)
    g = np.clip(g, -2.5, 2.5)
    n = len(g)
    r = np.arange(n)

    def score(y, h, p):
        a, b, c = lines(y, h, p, t, px, n, d)
        a, b, c = a[(a > 3) & (a < n - 4)], b[(b > 3) & (b < n - 4)], c[(c > 3) & (c < n - 4)]
        s = np.interp(a, r, g).sum() - np.interp(b, r, g).sum() + np.interp(c, r, g).sum()
        return s / max(len(a) + len(b) + len(c), 6)
    best = (-9, y0, h0, 0.)
    step = min(2., .12 * d / np.tan(t) / px)
    hs = np.arange(h0 * (1 - dh), h0 * (1 + dh), step * px / np.sin(t) * .8)
    for y in np.arange(y0 - dy, y0 + dy + .1, step):
        for p in np.arange(0, 1, .1):
            a = lines(y, h0, p, t, px, n, d)[0]
            if np.interp(a[(a > 3) & (a < n - 4)], r, g).mean() < .35:      # the upper surface alone must fit
                continue
            for h in hs:
                s = score(y, h, p)
                if s > best[0]:
                    best = (s, y, h, p)
    s, y, h, p = best
    for f in (.5, .25, .12, .06):
        for _ in range(3):
            c = [(score(y + i * step * f, h + j * step * f * px, (p + k * .05 * f) % 1), y + i * step * f, h + j * step * f * px, (p + k * .05 * f) % 1)
                 for i in (-1, 0, 1) for j in (-2, -1, 0, 1, 2) for k in (-2, -1, 0, 1, 2)]
            s, y, h, p = max(c)
    # The same lines can be read with the edge or the foot one slice further: h changes by D cos t (46 nm at 0.75 rad). The
    # brightness between the lines decides (see `shape`).
    P = clean(fr)[:, 100:924].mean(1)
    sy, sh = d * np.sin(t) * np.cos(t) / px, d * np.cos(t)
    seen = {}
    for i in range(-2, 3):
        for j in range(-3, 4):
            hh, yy = h + (i + j) * sh, y - i * sy
            if hh < .5 * sh:
                continue
            v = max((shape(P, yy, hh, q, t, px, d, o), yy, hh, q, o) for q in np.arange(0, 1, .07) for o in (0., 6e-9))
            m = int(round((v[2] - h) / sh))
            if m not in seen or v[0] > seen[m][0]:
                seen[m] = v
    for m, v in seen.items():
        if v[0] < max(q[0] for q in seen.values()) - .25:
            continue
        u = np.array([1., 2 * px, .05, 3e-9])
        z = minimize(lambda q: -shape(P, v[1] + q[0] * u[0], v[2] + q[1] * u[1], (v[3] + q[2] * u[2]) % 1, t, px, d, v[4] + q[3] * u[3]) + .002 * q[3] ** 2 / 9,
                     np.zeros(4), method="Nelder-Mead", options=dict(maxfev=160, xatol=.05, fatol=1e-4, initial_simplex=np.vstack([np.zeros(4), 1.5 * np.eye(4)]))).x
        seen[m] = (shape(P, v[1] + z[0] * u[0], v[2] + z[1] * u[1], (v[3] + z[2] * u[2]) % 1, t, px, d, v[4] + z[3] * u[3]),
                   v[1] + z[0] * u[0], v[2] + z[1] * u[1], (v[3] + z[2] * u[2]) % 1, v[4] + z[3] * u[3])
    return seen


def shape(P, y, h, p, t, px, d, off):
    """Part of the brightness profile explained by the slices. Each border has a nearer side with a bright rim and a deeper side
    in its shadow: the nearest slice has two rims, the deepest none. off: distance [m] by which the falls come later."""
    n = len(P)
    a, b, c = lines(y, h, p, t, px, n, d, reach=4)
    b = b + off / px
    f = y + h * np.sin(t) / px
    e = np.concatenate([a, b, c])
    free_after = np.concatenate([np.ones(len(a)), np.zeros(len(b)), np.ones(len(c))]).astype(bool)
    o = np.argsort(e)
    e, fa = e[o], free_after[o]
    x = np.arange(max(int(e[0]) + 1, 2), min(int(e[-1]), n - 2))
    x = x[(x < y + 4.5 * d * np.tan(t) / px) | (x > f - 4.5 * d * np.tan(t) / px)]      # the two ends decide; the middle of a tall wall is all alike
    if len(x) < 30:
        return -1.
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
    u, v = np.maximum(x - e[k], 0) * px, np.maximum(e[k + 1] - x, 0) * px
    s0, s1 = fa[k], ~fa[k + 1]
    M = [x < y, (x >= y) & (x <= f), x > f]
    rim = lambda q: np.exp(-((q - 14e-9) / 13e-9) ** 2)
    dark = lambda q: np.exp(-q / 25e-9)
    M += [rim(u) * s0 + rim(v) * s1, np.exp(-u / 50e-9) * s0 + np.exp(-v / 50e-9) * s1, -(dark(u) * ~s0 + dark(v) * ~s1)]
    M, r = ndi.gaussian_filter1d(np.array(M, float).T, 1.2, axis=0), P[x]
    q = nnls(M, r)[0]                                    # rims only add light, shadows only take it away
    z = r - M @ q
    return float(1 - (z ** 2).sum() / ((r - r.mean()) ** 2).sum())


def height(frames, t, d=D):
    """Height from several images of the same wall: frames is a list of (image, pixel [m], row, height guess). The images vote
    together for the number of slices; the mean of their heights in that reading is the result."""
    S, H = {}, []
    h0 = None
    for fr, px, y0, g in frames:
        up = d / np.tan(t) / px                          # the strongest fall lies up to one long slice below the edge
        seen = fit_wall(fr, px, t, y0 - .25 * up, g, dy=max(1.25 * up, 14), dh=1.3 * d * np.cos(t) / g)          # the edges seen directly are good to about one slice
        for v in seen.values():
            k = round(v[2] / (d * np.cos(t)) - (h0 or v[2]) / (d * np.cos(t)))
            h0 = h0 or v[2]
            S.setdefault(k, []).append((v[0], v[2]))
    full = {k: v for k, v in S.items() if len(v) >= .6 * len(frames)}
    g0 = np.median([f[3] for f in frames])
    r = sorted(((np.mean([q[0] for q in v]) - .01 * ((np.median([q[1] for q in v]) - g0) / (d * np.cos(t))) ** 2, float(np.median([q[1] for q in v])), float(np.std([q[1] for q in v]))) for v in full.values()), reverse=True)
    return r


def rows(fr, px, t, y0, h0, tol=.07, d=D):
    """Height of a rough (scalloped) wall from its two edges, seen in 24 strips of columns. Upper edge: the fall after the bright
    rim. Lower edge: if a bright line shines there, the wall ends free and the edge is the fall after that line; otherwise the wall
    stands on a floor and the edge is the rise from the dark corner to the floor; the slices on the two flat surfaces then give
    the height up to whole steps of D cos(t). Returns (height [m], height by the edges alone [m], kind)."""
    a = clean(fr)[:, 32:-32]
    n = a.shape[0]
    B = ndi.gaussian_filter1d(np.array([b.mean(1) for b in np.array_split(a, 24, axis=1)]), 1.3, axis=1)
    M = B.mean(0)
    dr = h0 * np.sin(t) / px
    w = int(max(.08 * dr, 14))
    k0 = max(int(y0) - w, 4)
    r = k0 + int(M[k0:int(y0) + w].argmax())
    G = np.gradient(B, axis=1)

    def edge(c, reach, sg):
        z = sg * G[:, max(c - reach, 1):min(c + reach + 1, n - 1)]
        return np.array([sub(q) for q in z]) + max(c - reach, 1)

    def sub(q):
        j = int(np.clip(q.argmax(), 1, len(q) - 2))
        c = q[j - 1] - 2 * q[j] + q[j + 1]
        return j + (float(np.clip(.5 * (q[j - 1] - q[j + 1]) / c, -.5, .5)) if c else 0.)
    g = int(12e-9 / px) + 3
    top = edge(r + int(8e-9 / px), g + 4, -1)
    f0 = float(np.median(top)) + dr
    lo, hi = int(max(f0 - tol * dr - 4, r + 10)), int(min(f0 + tol * dr + 4, n - 6))
    p = lo + int(M[lo:hi].argmax())
    inside = np.percentile(M[r + 12:max(lo, r + 30)], 90)
    if M[p] > 1.7 * inside:
        low = edge(p + int(8e-9 / px), g + 4, -1)
        h = float(np.median(low - top)) * px / np.sin(t)
        return h, h, "free"
    S = np.array([ndi.uniform_filter1d(b, max(int(30e-9 / px), 3)) for b in B])
    c = lo + int(np.gradient(ndi.gaussian_filter1d(S.mean(0), 3))[lo:hi].argmax())
    low = edge(c, g + 6, 1)
    h = float(np.median(low - top)) * px / np.sin(t)
    # phase of the slices on the two surfaces
    P, per = M, d / np.tan(t) / px
    if per < 5:
        return h, h, "floor, edges only"
    up, down = np.arange(max(int(np.median(top)) - int(6.2 * per), 4), int(np.median(top)) - int(.6 * per)), np.arange(int(np.median(low)) + int(.8 * per), min(int(np.median(low)) + int(6.4 * per), n - 4))
    gr = np.gradient(P)

    def phase(x):
        z = np.exp(-2j * np.pi * x / per)
        return np.angle((np.clip(gr[x], 0, None) ** 2 * z).sum()) if len(x) > 1.5 * per else None
    a1, a2 = phase(up), phase(down)
    if a1 is None or a2 is None:
        return h, h, "floor, edges only"
    shift = -(a2 - a1) / (2 * np.pi) * per                       # distance of the lines, up to whole periods [rows]
    step = d * np.cos(t)
    h1 = shift * px * np.sin(t)                                  # = h up to whole steps
    k = np.round((h - h1) / step)
    return float(h1 + k * step), h, "floor, slices"


def one_edge(fr, px, y0, kind, reach=150e-9):
    """Row of the upper edge (kind "top": the fall after the bright rim) or of the lower one ("foot": the fall after a bright line if
    the wall ends free, else the rise from the dark corner to the floor) near row y0: 24 strips of columns, their rows."""
    a = clean(fr)[:, 32:-32]
    n = a.shape[0]
    B = ndi.gaussian_filter1d(np.array([b.mean(1) for b in np.array_split(a, 24, axis=1)]), 1.5, axis=1)
    M, G = B.mean(0), np.gradient(B, axis=1)
    lo, hi = int(max(y0 - reach / px, 6)), int(min(y0 + reach / px, n - 6))

    def near(c, w, sg):
        z = sg * G[:, max(c - w, 1):min(c + w + 1, n - 1)]
        return z.argmax(1) + max(c - w, 1) + 0.
    if kind == "top":
        return near(lo + int(M[lo:hi].argmax()) + int(8e-9 / px), int(16e-9 / px) + 5, -1), "rim"
    p = lo + int(M[lo:hi].argmax())
    if M[p] > 1.7 * np.percentile(M[10:lo], 90) and M[p] > 1.3 * np.percentile(M[hi:], 98):
        return near(p + int(8e-9 / px), int(16e-9 / px) + 5, -1), "free"
    # the floor is even along the rows, the wall is streaky: the corner is where the streaks stop; then the rise to the floor
    H = ndi.gaussian_filter1d(a, 2, axis=1)
    s = ndi.gaussian_filter1d((H - ndi.gaussian_filter1d(H, 30, axis=1)).std(1), 2)
    top, low = np.median(s[10:lo]), np.median(s[hi:])
    k = np.flatnonzero(s[lo:hi] > (top + low) / 2)
    c = lo + (int(k[-1]) if len(k) else (hi - lo) // 2)
    w = int(45e-9 / px)
    g = np.gradient(ndi.gaussian_filter1d(M, 2))
    c = max(c - w // 2, 2) + int(g[max(c - w // 2, 2):c + w].argmax())
    return near(c, int(16e-9 / px) + 5, 1), "floor"


def ends(fr, px, t, y0, f0, d=D):
    """Edge, foot (rows) and height [m] from the two special slices: the nearest one stays bright between its two rims (upper edge
    inside it), the deepest one stays dark (foot inside it). y0, f0: first guesses [row]."""
    P = ndi.gaussian_filter1d(clean(fr)[:, 100:924].mean(1), 1.2)
    up, down, n = d / np.tan(t) / px, d * np.tan(t) / px, len(P)

    def run(c, sg):
        lo, hi = int(max(c - 2.6 * up, 3)), int(min(c + 2.6 * up, n - 3))
        z = sg * P[lo:hi]
        g = np.gradient(P)[lo:hi]
        best = None
        for q in (.35, .5, .65):                         # level between dark and bright, relative to this part of the profile
            a, b = np.percentile(z, 4), np.percentile(z, 96)
            lab, k = ndi.label(z > a + q * (b - a) if sg > 0 else z > b - q * .55 * (b - a))
            for i in range(1, k + 1):
                r = np.flatnonzero(lab == i)
                if r[0] == 0 or r[-1] == len(z) - 1:
                    continue
                if best is None or len(r) > best[0]:
                    best = (len(r), r[0], r[-1])
        if best is None:
            return None
        _, i, j = best
        w = max(int(.25 * down), 2)
        a0, b0 = max(i - w, 0), max(j - w, 0)
        i = a0 + int((sg * g[a0:i + w + 1]).argmax())    # steepest change at both ends
        j = b0 + int((-sg * g[b0:j + w + 1]).argmax())
        return lo + i, lo + j
    A, B = run(y0, 1), run(f0, -1)
    if A is None or B is None:
        return None
    s = np.tan(t) + 1 / np.tan(t)
    y = A[0] + (A[1] - A[0]) / s / np.tan(t)
    f = B[0] + (B[1] - B[0]) / s * np.tan(t)
    return y, f, (f - y) * px / np.sin(t), A, B
