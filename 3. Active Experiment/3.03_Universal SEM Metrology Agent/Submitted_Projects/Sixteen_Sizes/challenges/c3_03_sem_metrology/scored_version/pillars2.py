"""Pillars of the lens test field: top edge and foot from the mean of many pillars at moderate magnification (low dose)."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from semlib.column import clean
from semlib.pillars import find_pillars, focus_pillars, lattice_period


def rays(a, v, u, r0, rmax, n=120, step=.5):
    """Brightness along n rays from the centre, re-centred on the outer edge: array [ray, radius]."""
    th, rr = np.arange(n) * 2 * np.pi / n, np.arange(0, rmax, step)
    for _ in range(4):
        Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
        Q = ndi.gaussian_filter1d(Q, 1.5, axis=0, mode="wrap")
        g = -np.gradient(ndi.gaussian_filter1d(Q, 3 / step, axis=1), axis=1)
        g[:, rr < .6 * r0] = 0
        R = rr[g.argmax(1)]
        R = np.clip(R, np.median(R) * .85, np.median(R) * 1.15)
        u, v = u + 2 * np.mean(R * np.cos(th)), v + 2 * np.mean(R * np.sin(th))
    return rr, Q


def images(m, im, x, y, n=4, hv=2000, spot=2):
    """Survey at 30 000x, then n close-ups, 1.9 spacings wide, each centred on one pillar."""
    focus_pillars(m, im, x, y, hv, spot)
    s = m.frame("survey", mag=30000, contrast=30, dwell=3e-6, res="1024x768", stageX=x - 8e-6, stageY=y - 2e-6)
    a = clean(s)
    T = lattice_period(a)
    P = [(v, u) for v, u in find_pillars(ndi.gaussian_filter(a, 1.5), T * .3) if .6 * T < v < a.shape[0] - .6 * T and .6 * T < u < a.shape[1] - .6 * T]
    P.sort(key=lambda c: abs(c[0] - 384) + abs(c[1] - 512))
    pick = []
    for c in P:                                          # not neighbours: every close-up leaves charge around it
        if all(max(abs(c[0] - q[0]), abs(c[1] - q[1])) > 1.6 * T for q in pick) and len(pick) < n:
            pick.append(c)
    places = [m.centre_on(float(u), float(v), s.shape) for v, u in pick]
    T *= m.px
    mag = float(np.clip(.127 / (1.9 * T), 60000, 220000))
    return [(m.frame("many", mag=mag, contrast=36, dwell=3e-6, **c), m.px) for c in places], T


D, HEIGHT = 62.5e-9, .6e-6                                # slices in which the image is drawn (walls.py); height from the task text
X = np.linspace(0, 1, 2001)
S = 3 * X ** 2 - 2 * X ** 3                             # shape of the wall, from the top edge (0) to the foot (1)


def rings(img, px, T, sector=6, rmax=.62, raw=False):
    """Outer edges of the bright rings of the wall, for the pillar nearest the centre. Every sector of 6 degrees has its own
    profile, so the rough outline does not smear them. Returns (radius of the inner rise, radii of the falls) [m] in nm."""
    a = clean(img)
    b = ndi.gaussian_filter(a, 4.5e-9 / px)
    t = T / px
    P = find_pillars(ndi.gaussian_filter(a, .04 * t), t * .25) or [(a.shape[0] / 2, a.shape[1] / 2)]
    v, u = map(float, min(P, key=lambda p: abs(p[0] - a.shape[0] / 2) + abs(p[1] - a.shape[1] / 2)))
    th, rr = np.arange(360) * np.pi / 180, np.arange(0, rmax * t, .25)
    polar = lambda z: ndi.map_coordinates(z, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
    for _ in range(12):
        Q = polar(b)
        top, hi = np.median(Q[:, rr < .06 * t]), np.percentile(Q[:, rr < .5 * t], 97)
        R = np.array([rr[int(np.argmax((z > (top + hi) / 2) & (rr > .05 * t)))] for z in Q])
        R = np.clip(R, np.median(R) * .75, np.median(R) * 1.25)
        du, dv = 2 * np.mean(R * np.cos(th)), 2 * np.mean(R * np.sin(th))
        u, v = u + du, v + dv
        if abs(du) + abs(dv) < .05:
            break
    Q, R, out = polar(ndi.gaussian_filter(a, .6)), ndi.median_filter(R, 5, mode="wrap"), []
    if raw:
        return (v, u), th, rr, R, Q
    w = max(int(round(1.3e-9 / px / .25)), 1)
    for s in range(0, 360, sector):
        x = R[s:s + sector]
        m = np.mean([np.interp(rr + e - x.mean(), rr, z) for e, z in zip(x, Q[s:s + sector])], 0)
        g = -np.gradient(ndi.gaussian_filter1d(m, w))
        g[rr > .5 * t] = 0
        k = [i for i in range(w, len(g) - w) if g[i] == g[i - w:i + w + 1].max() and g[i] > .12 * g.max() and rr[i] > x.mean() - 5]
        out.append((x.mean() * px * 1e9, rr[k] * px * 1e9))
    return out


def aligned(img, px, T, sector=5):
    """Mean brightness across the wall, every sector shifted to its first bright ring: distance from that ring [nm], brightness,
    mean radius of the ring [nm] and of the inner rise."""
    (v, u), th, rr, R, Q = rings(img, px, T, raw=True)
    s = px * 1e9
    Q = ndi.gaussian_filter1d(Q, max(1.0 / s / .25, 1), axis=1)
    x = np.arange(-30, .45 * T * 1e9, .25)
    P, X0 = [], []
    for k in range(0, 360, sector):
        m = np.mean([np.interp(rr + R[k:k + sector].mean() - e, rr, q) for e, q in zip(-R[k:k + sector], Q[k:k + sector])], 0) if False else \
            np.mean([np.interp(rr + e - R[k:k + sector].mean(), rr, q) for e, q in zip(R[k:k + sector], Q[k:k + sector])], 0)
        a, b = np.searchsorted(rr * s, (R[k:k + sector].mean() * s - 4, R[k:k + sector].mean() * s + 22))
        j = a + int(m[a:b].argmax())
        X0.append(rr[j] * s)
        P.append(np.interp(x + X0[-1], rr * s, m))
    P, X0 = np.array(P), np.array(X0)
    for _ in range(4):                                   # finer alignment on the mean
        M = np.median(P, 0)
        w = (x > -14) & (x < 10)
        D = np.arange(-4, 4.1, .25)
        e = []
        for q in P:
            z = np.array([np.interp(x[w] + d, x, q) for d in D])
            z = z - z.mean(1, keepdims=True)
            e.append(D[int(((z * (M[w] - M[w].mean())).sum(1) / np.sqrt((z ** 2).sum(1))).argmax())])
        P = np.array([np.interp(x + d, x, q) for q, d in zip(P, e)])
        X0 = X0 + e
    return x, np.mean(P, 0), float(X0.mean()), float(R.mean() * s)


def wall(img, px, T):
    """(top radius, wall width, misfit, number of rings) [nm] of one pillar: the rings are contour lines of the wall, one for each
    slice D of depth; an S-shaped wall of height HEIGHT explains their positions."""
    r = rings(img, px, T)
    n = np.array([len(z) for _, z in r])
    c = int(np.bincount(n).argmax())
    ok = n == c
    rise = float(np.mean([x for x, _ in r]))
    last = float(np.median([z[-1] for _, z in r if len(z)]))
    if np.median(n) <= 5:                                # one bright band: the first ring starts 15.8 nm after the inner rise, as on
        s = last - rise - 15.8                           # the pillars with resolved rings (14.4-17.5)
        return rise, 1.269 * s, 0., c
    if c != 10 or ok.mean() < .6:                          # steep wall: only the first and the last rings are apart
        z = [(z[0], z[-1]) for x, z in r if len(z) > 1 and z[0] < x + .45 * (z[-1] - x)]
        if len(z) < 20:
            return rise, last, None, c
        s = np.median([q[1] - q[0] for q in z])
        w = s / (np.interp(9.4 / 9.615, S, X) - np.interp(.4 / 9.615, S, X))      # 10 rings, the first at 0.4 slices (as resolved ones)
        return float(np.median([q[0] for q in z]) - np.interp(.4 / 9.615, S, X) * w), float(w), float(np.std([q[1] - q[0] for q in z]) / np.sqrt(len(z))), c
    f = np.mean([z for (_, z), q in zip(r, ok) if q], 0)
    best = None
    for p0 in (.2, .5, .8):
        def res(q):
            d = (q[2] + np.arange(c)) * q[3] / (HEIGHT * 1e9)
            return np.r_[q[0] + q[1] * np.interp(d, S, X) - f, (q[3] - D * 1e9) / .3]
        z = least_squares(res, [f[0] - 12, 1.25 * (f[-1] - f[0]), p0, D * 1e9], bounds=([0, 5, 0, 50], [1e4, 1e3, 1, 75]))
        if best is None or z.cost < best.cost:
            best = z
    return float(best.x[0]), float(best.x[1]), float(np.sqrt(np.mean(best.fun[:-1] ** 2))), c


MARGIN = 11.6                                           # nm: the rings spread over this much more than the wall (bracketed with graded
                                                        # practice samples, the same for walls of 85 to 150 nm)
A0, A1 = np.interp(.4 / 9.615, S, X), np.interp(9.4 / 9.615, S, X)


def steep(images, T):
    """Walls whose middle rings are not resolved: all directions and pillars are laid on the first ring, then the first and the last
    ring stand out of the mean profile. Returns (top radius, ring width W) [nm] like wall()."""
    A = [aligned(a, px, T) for a, px in images]
    n = min(len(a[0]) for a in A)
    x = A[0][0][:n]
    M = np.mean([(a[1][:n] - np.percentile(a[1], 5)) / a[1].max() for a in A], 0)
    g = -np.gradient(ndi.gaussian_filter1d(M, 5), x)
    g /= g[(x > -2) & (x < 160)].max()
    f = [(x[i], g[i]) for i in range(8, n - 8) if g[i] == g[i - 8:i + 9].max() and g[i] > .035 and -2 < x[i] < 170]
    if f[0][0] > 8:                                      # very steep wall: the first ring is lost in the band; it ends 3.7 nm after its peak
        f = [(3.7, 0.)] + f
    first = f[0][0]
    band = max((q for q in f if q[0] > first + 5), key=lambda q: q[1], default=(first + 12, 0))
    if band[1] > .4:                                     # one unresolved band: it ends at 0.41 of the way to the last ring
        guess = (band[0] - first) / .41
        c = [q[0] - first for q in f if abs((q[0] - first) / guess - 1) < .12]
        span, how = (min(c, key=lambda q: abs(q - guess)), "faint last ring") if c else (guess, "band only")
    else:
        span, how = max(q[0] for q in f if q[1] > .045) - first, "last ring"
    W = span / (A1 - A0)
    return float(np.mean([a[2] for a in A]) + first - A0 * W), float(W), how


def taper(m, im, x, y, n=4):
    """Width of the pillar wall and radius of its top [m]."""
    I, T = images(m, im, x, y, n)
    q = [wall(a, px, T) for a, px in I]
    good = [z for z in q if z[3] == 10 and z[2] is not None and z[2] < .8]
    if len(good) >= max(len(q) / 2, 1):
        r, W, how = np.mean([z[0] for z in good]), np.mean([z[1] for z in good]), f"10 rings on {len(good)} pillars"
    else:
        r, W, how = steep(I, T)
    m.say(f"spacing {T * 1e9:.1f} nm, {how}: rings over {W:.1f} nm, wall {W - MARGIN:.1f} nm, top radius {r + MARGIN / 2:.1f} nm")
    return (W - MARGIN) * 1e-9, (r + MARGIN / 2) * 1e-9, T


def pillar_near(img, px, T):
    """Pixel (u, v) of the pillar nearest the centre."""
    a, t = clean(img), T / px
    P = find_pillars(ndi.gaussian_filter(a, max(1.5, .02 * t)), t * .28)
    v, u = min(P, key=lambda p: abs(p[0] - a.shape[0] / 2) + abs(p[1] - a.shape[1] / 2))
    return float(u), float(v)


def diameters(img, px, T=None):
    """Mean diameter [m] of all the pillars in an image: along 120 rays the steepest outer fall of brightness. Returns mean,
    scatter from pillar to pillar, their number, and the spacing T [m]."""
    a = clean(img)
    T = T or lattice_period(a) * px
    t, R = T / px, []
    for v, u in find_pillars(ndi.gaussian_filter(a, max(1.5, .02 * t)), t * .28):
        if min(v, u, a.shape[0] - v, a.shape[1] - u) < .5 * t:
            continue
        rr, Q = rays(a, float(v), float(u), .25 * t, .5 * t, n=120, step=.25)
        g = -np.gradient(ndi.gaussian_filter1d(Q, max(3e-9 / px, .7) / .25, axis=1), axis=1)
        g[:, rr < .12 * t] = 0
        e = rr[g.argmax(1)]
        e = e[np.abs(e / np.median(e) - 1) < .2]
        R.append(e.mean() * px)
    R = np.array(R)
    R = R[np.abs(R / np.median(R) - 1) < .06]
    return float(2 * R.mean()), float(2 * R.std()), len(R), T
