"""Pillars of the metalens test field: find the field, focus on it, positions, outlines and mean radial profile."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from .column import ANGLE, HV, LOG_BLUR, clean, tune_cross, tune_pairs


def test_field(im):
    """Centre (u, v) and side [pixels] of the square test field in the 100x overview: a filled square, 35-55 um."""
    a = ndi.gaussian_filter(clean(im), 2)
    bg = np.median(a)
    lab, n = ndi.label(a > bg + .45 * (np.percentile(a, 97) - bg))
    best = None
    for i, sl in enumerate(ndi.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 25 < h < 80 and 25 < w < 80:
            f = (lab[sl] == i + 1).mean() - abs(h - w) / h
            if best is None or f > best[0]:
                best = (f, (sl[1].start + sl[1].stop - 1) / 2, (sl[0].start + sl[0].stop - 1) / 2, (h + w) / 2)
    return best[1:]


LENS_SURFACE = 82.8e-6   # focus = wd - this on the pillars: the same within 0.3 um on all the samples we focused well
LOG_BLUR_2KV = -9.6      # see LOG_BLUR in column.py; here at 2 kV and spot 2 (well converged runs: -9.3 to -9.9)


def focus_pillars(m, im, x, y, hv=2000, spot=2, mag=30000):
    """Focus and stigmators on the alignment cross, then the focus alone on the pillars (a lattice cannot give both).
    im: the overview; x, y: centre of the pillar field."""
    tune_cross(m, im)
    m.set(stageX=x + 6e-6, stageY=y + 6e-6, focus=m.c["wd"] - LENS_SURFACE)
    e = tune_pairs(m, plan=((12000, 10., "1024x768"), (mag, 4., "1024x768")), sigma=(3., .002, .002), recentre=False)
    m.set(hv=hv, spot=spot)
    return e


def pillar_profile(a, P, rmax, n=180):
    """Mean brightness against radius (step 0.25 pixel) over several pillars, each re-centred on its own symmetry."""
    th = np.arange(n) * 2 * np.pi / n
    rr = np.arange(0, rmax, .25)
    out, cs = [], []
    for v, u in P:
        v, u = float(v), float(u)
        for _ in range(4):
            Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
            # centre: opposite half-profiles must match; use the first moment of the half-level radius
            s = ndi.gaussian_filter1d(Q, 6, axis=1)
            k = int(.3 * len(rr))
            R = rr[k + (-np.gradient(s, axis=1))[:, k:].argmax(1)]
            R = np.clip(R, np.median(R) * .8, np.median(R) * 1.2)
            u, v = u + 2 * np.mean(R * np.cos(th)), v + 2 * np.mean(R * np.sin(th))
        out.append(Q.mean(0))
        cs.append((v, u))
    return rr, np.array(out), cs


def find_pillars(a, r0):
    """Centres (v, u) of the bright round pillars of radius about r0 pixels, away from the frame edge."""
    n = int(r0) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    D = (np.hypot(x, y) <= r0).astype(float)
    b = a - ndi.uniform_filter(a, int(6 * r0) | 1)
    c = fftconvolve(b, D / D.sum(), mode="same")
    P = np.argwhere((c == ndi.maximum_filter(c, int(r0 * 1.6))) & (c > .5 * np.percentile(c, 99.5)))
    k = int(1.8 * r0)
    h, w = a.shape
    return [(v, u) for v, u in P if k < v < h - k and k < u < w - k]


def radial(a, P, r0, n=90):
    """Outer radius of each pillar and the radial profile averaged after aligning every ray on the outer edge.

    Returns radii [pixel], offsets q [pixel] from the outer edge and the mean profile over q."""
    th = np.arange(n) * 2 * np.pi / n
    rr = np.arange(0, 1.9 * r0, .25)
    q = np.arange(-.95 * r0, .6 * r0, .25)
    radii, prof = [], []
    for v, u in P:
        for _ in range(3):
            Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1)
            s = ndi.gaussian_filter1d(ndi.gaussian_filter1d(Q, 1.5, axis=0, mode="wrap"), 1.5 / .25, axis=1)
            g = -np.gradient(s, axis=1)
            g[:, rr < .5 * r0] = 0
            R = rr[g.argmax(1)]
            R = np.clip(R, np.median(R) * .8, np.median(R) * 1.2)
            u, v = u + 2 * np.mean(R * np.cos(th)), v + 2 * np.mean(R * np.sin(th))
        radii.append(R.mean())
        prof.append(np.mean([np.interp(q, rr - R[i], Q[i]) for i in range(n)], 0))
    return np.array(radii), q, np.mean(prof, 0)


def wall(a, v, u, rmax, sectors=24, debug=False):
    """Top and base radius [pixel] of one pillar seen from above at high magnification.

    Along each direction the dark flat top ends with a steep rise (top edge), then the bright side wall ends with a
    steep fall (base edge). Returns median top radius, base radius and wall width over the directions."""
    n = sectors * 12
    th = np.arange(n) * 2 * np.pi / n
    rr = np.arange(0, rmax, .5)
    for it in range(3):
        Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
        S = ndi.gaussian_filter1d(Q.reshape(sectors, 12, -1).mean(1), 4, axis=1)
        F = ndi.gaussian_filter1d(Q.reshape(sectors, 12, -1).mean(1), 2.5, axis=1)
        mid = (np.arange(sectors) * 12 + 5.5) * 2 * np.pi / n
        rt, rb, foot = [], [], []
        for s, f in zip(S, F):
            g = np.gradient(s)
            lim = int(.2 * len(rr))
            top = np.median(s[5:lim])
            peak = s[lim:].max()
            hi = np.flatnonzero(s > (top + peak) / 2)
            hi = hi[hi >= lim]
            i0 = hi[0]
            k0, k1 = max(i0 - 15, 2), min(i0 + 15, len(g) - 1)
            t0 = k0 + int(g[k0:k1].argmax())
            # base edge: the last fall before the dark halo that surrounds the foot of the pillar
            kmin = t0 + 4 + int(s[t0 + 4:].argmin())
            j0 = max(kmin - 44, t0 + 4)
            z = -g[j0:kmin + 1]
            pk = [k for k in range(1, len(z) - 1) if z[k] >= z[k - 1] and z[k] > z[k + 1] and z[k] > .35 * z.max()]
            b0 = j0 + (pk[-1] if pk else int(z.argmax()))
            # the foot often shows as a thin bright line of its own: then its outer side is the base edge
            w0 = t0 + int(s[t0:t0 + 30].argmax())
            line = [k for k in range(w0 + 6, kmin - 3) if f[k] == f[k - 4:k + 5].max() and f[k] - f[w0:k].min() > .02 * (peak - top)]
            if line:
                k = line[-1]
                b0 = k + int((-np.gradient(f)[k:k + 16]).argmax())
            foot.append(bool(line))
            rt.append(rr[t0])
            rb.append(rr[b0])
        rt, rb = np.array(rt), np.array(rb)
        u, v = u + 2 * np.mean(rt * np.cos(mid)), v + 2 * np.mean(rt * np.sin(mid))
    side = np.abs(np.cos(mid)) > .7              # along the scan lines: no blur by vibration between lines
    foot = np.array(foot)
    use = foot if foot.sum() >= 5 else side
    if debug:
        print((rb - rt).round(0), foot.astype(int))
    return float(rt.mean()), float(np.median(rb)), float(np.median((rb - rt)[use]))


def top_profile(a, v, u, rmax, step=.5, sectors=48, sub=6):
    """Mean brightness against the distance from the top edge of one pillar (pixels), for the directions along the scan
    lines, where vibration does not blur. The top edge of every direction is found first, so an irregular outline is fine."""
    n = sectors * sub
    th, rr = np.arange(n) * 2 * np.pi / n, np.arange(0, rmax, step)
    mid = (np.arange(sectors) * sub + (sub - 1) / 2) * 2 * np.pi / n
    for _ in range(4):
        Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
        Q = Q.reshape(sectors, sub, -1).mean(1)
        rt = []
        for q in ndi.gaussian_filter1d(Q, 4, axis=1):
            g, lim = np.gradient(q), int(.2 * len(rr))
            hi = np.flatnonzero(q[lim:] > (np.median(q[5:lim]) + q[lim:].max()) / 2)
            i = lim + (hi[0] if len(hi) else len(rr) // 3)
            k = max(i - 15, 2)
            rt.append(rr[k + int(g[k:min(i + 15, len(g) - 1)].argmax())])
        rt = np.clip(rt, np.median(rt) * .8, np.median(rt) * 1.2)
        u, v = u + 2 * np.mean(rt * np.cos(mid)), v + 2 * np.mean(rt * np.sin(mid))
    x = np.arange(-40, rmax - np.median(rt), step)
    return x, np.mean([np.interp(x, rr - rt[i], Q[i]) for i in np.flatnonzero(np.abs(np.cos(mid)) > .6)], 0)


def true_wall(w):
    """Width of the side wall from the distance w between the inner rise of the top rim and the outer fall at the foot.

    The glow of the top edge widens steep walls, and the microscope draws the wall as a few terraces, so the outermost rim
    is not yet the foot. The straight line was fitted to 25 graded practice answers (w from 44 to 154 nm): it is the
    middle of the rules that agree with all of them (slope 1.20 to 1.30)."""
    return max(1.24 * w - 22e-9, 0.)


def rim(x, y):
    """Edge of the pillar top on the mean profile [m from the inner rise]: three quarters of the way from the crest of the
    bright rim to its steepest fall. On the metal lines the fall is the edge (backscattered electrons agree); if the
    crest were the edge here, the error on a 260 nm pillar would still be 2.6 %."""
    s = ndi.gaussian_filter1d(y, 1e-9 / (x[1] - x[0]))
    i0, i1 = np.searchsorted(x, (1e-9, 14e-9))
    k = i0 + int(s[i0:i1].argmax())
    j = k + int((-np.gradient(s))[k:k + int(9e-9 / (x[1] - x[0]))].argmax())
    return float(x[k] + .75 * (x[j] - x[k]))


def foot(x, y):
    """Width of the side wall [m] from the mean profile y against the distance x [m] from the top edge.

    The wall ends with a fall into the dark ring around the pillar. On steep walls this fall merges with the decay of the
    top edge's glow; then the wall ends 15 nm before the darkest point, the
    mean of the six samples where both are visible (12-21 nm)."""
    dx = x[1] - x[0]
    s = ndi.gaussian_filter1d(y, 2e-9 / dx)
    k0 = int(np.searchsorted(x, 15e-9))
    k = k0 + int(s[k0:].argmin())
    z = -np.gradient(s)
    pk = [j for j in range(max(k - int(30e-9 / dx), k0) + 1, k - int(3e-9 / dx)) if z[j] >= z[j - 1] and z[j] > z[j + 1]]
    return float(x[max(pk, key=lambda j: z[j])] if pk else x[k] - 15e-9)


def measure_pillars(m, im, x, y, n=4, hv=2000, spot=2):
    """Focus on the test field centred at stage (x, y), then image n single pillars large enough to resolve the wall.

    Below about 100 000x the wall is only a few pixels and the edge glow hides it. Returns rows (top radius,
    base radius, wall width) [m] of each pillar and, from the mean profile of all pillars, the wall width and the radius of
    the top [m]."""
    focus_pillars(m, im, x, y, hv, spot)
    im = m.frame("survey", mag=30000, stageX=x - 8e-6, stageY=y - 2e-6, res="1024x768", dwell=3e-6)
    a = clean(im)
    T = lattice_period(a)
    P = find_pillars(a, T * .2)
    rr, Q, cs = pillar_profile(a, P, T * .5)
    R = rr[int(np.gradient(ndi.gaussian_filter1d(Q.mean(0), 4)).argmin())] * m.px
    m.say(f"{len(P)} pillars, spacing {T * m.px * 1e9:.1f} nm, outline radius {R * 1e9:.0f} nm")
    if getattr(m, "study", False):                      # extra images for the study of the edge rules
        for k, (h, g, dw) in enumerate(((2000, 60000, 2e-6), (1500, 60000, 2e-6), (2000, 60000, 1e-6))):
            m.frame(f"many{k}", mag=g, hv=h, dwell=dw, stageX=x - 12e-6 - 2.5e-6 * k, stageY=y - 6e-6)
        m.set(hv=hv)
    cs.sort(key=lambda c: abs(c[0] - 384) + abs(c[1] - 512))
    places = [m.centre_on(u, v, im.shape) for v, u in cs[:n]]
    rows, prof, grid, mag = [], [], np.arange(-20e-9, 260e-9, .5e-9), float(np.clip(.127 * .75 * .5 / (2 * R), 100000, 400000))
    for c in places:
        im = m.frame("pillar", mag=mag, contrast=36, dwell=4e-6, **c)
        a = clean(im)
        q = find_pillars(a, .8 * R / m.px)
        v, u = min(q, key=lambda p: abs(p[0] - 384) + abs(p[1] - 512)) if q else (384, 512)
        rmax = min(1.6 * R / m.px, .62 * T * .127 / 30000 / 1024 / m.px)
        t, b, w = wall(a, float(v), float(u), rmax)
        x, y = top_profile(a, float(v), float(u), rmax)
        prof.append(np.interp(grid, x * m.px, y, right=np.nan))
        rows.append((t * m.px, b * m.px, w * m.px))
        m.say("top radius %.1f, base radius %.1f, wall %.1f nm" % tuple(1e9 * np.array(rows[-1])))
    y = np.mean(prof, 0)
    x, y, rows = grid[~np.isnan(y)], y[~np.isnan(y)], np.array(rows)
    w, e = foot(x, y), rim(x, y)
    m.say(f"mean profile: foot at {w * 1e9:.1f} nm from the inner rise, true wall {true_wall(w) * 1e9:.1f} nm, rim {e * 1e9:.1f} nm")
    return rows, true_wall(w), float(np.median(rows[:, 0]) + e)


def lattice_period(a):
    """Spacing of a square lattice aligned with the image axes, in pixels. The autocorrelation finds the period (the first of
    the equally high peaks); the phase over the whole image of the first or a higher harmonic refines it."""
    b = a - ndi.uniform_filter(a, 201, mode="reflect")
    h, w = b.shape
    F = np.fft.rfft2(b * np.hanning(h)[:, None] * np.hanning(w)[None])
    ac = np.fft.irfft2(np.abs(F) ** 2, (h, w))
    out = []
    for ax, z in ((1, ac[0, :w // 2]), (0, ac[:h // 2, 0])):
        n = (h, w)[ax]
        z = ndi.gaussian_filter1d(z, 2) / np.clip(1 - np.arange(len(z)) / n, .3, 1) ** 2      # the window lowers far peaks
        k = np.flatnonzero(z < .5 * z[0])
        k0 = max(int(k[0]) if len(k) else 8, 8)
        pk = [i for i in range(k0, int(.45 * n)) if z[i] == z[max(i - 6, 0):i + 7].max()]
        top = max(z[i] for i in pk)
        T = next(i for i in pk if z[i] > .7 * top)
        S = (np.abs(np.fft.rfft((b - b.mean(ax, keepdims=True)) * (np.hanning(n)[None] if ax else np.hanning(n)[:, None]), 16 * n, axis=ax)) ** 2).mean(1 - ax)
        best = None
        for q in (1, 2, 3, 4):                           # the strongest harmonic gives the most precise period
            c = 16 * n * q / T
            lo, hi = int(c * .96), int(c * 1.04) + 2
            if hi > .35 * 16 * n or hi >= len(S) - 1:
                break
            j = lo + int(S[lo:hi].argmax())
            if best is None or S[j] * q ** 2 > best[0]:
                d = .5 * (S[j - 1] - S[j + 1]) / (S[j - 1] - 2 * S[j] + S[j + 1])
                best = (S[j] * q ** 2, q * 16 * n / (j + float(np.clip(d, -1, 1))))
        out.append(best[1])
    return float(np.mean(out))
