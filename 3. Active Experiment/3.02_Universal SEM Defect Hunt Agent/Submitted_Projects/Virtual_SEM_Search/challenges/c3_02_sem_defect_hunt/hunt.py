"""Solvers of the nine defect tasks. Each takes an open Scope and returns the answer as keyword arguments."""
import numpy as np
from scipy import ndimage as ndi

from semlib.column import clean, corner_field, focus_stig, prepare, tune
from semlib.pillars import measure_pillars, test_field
from semlib.measure import blobs, cross, round_outline


def particle(m):
    """Large loose particle: bright ball on a flat area. Returns stage x, y, diameter."""
    prepare(m)
    best = None
    for y in (0.0, 260e-6, -260e-6):
        im = m.frame("overview", mag=100, stageX=0.0, stageY=y, res="1024x768")
        b = blobs(im)[0]
        m.say("blob", b)
        if best is None or b[3] > best[0][3]:
            best = (b, m.centre_on(*b[:2], im.shape), im, y)
        if b[3] > 6:
            break
    b, where, im, y = best
    m.set(stageX=0.0, stageY=y)
    tune(m, im)
    im = m.frame("find", mag=1000, res="1024x768", dwell=2e-6, **where)
    u, v, r, rms = particle_outline(im)
    m.say(f"particle r {r * m.px * 1e6:.2f} um, rms {rms:.2f} px")
    mag = min(m.c["mag"] * 150 / r, 20000)
    # the outline seen from above is the ball's equator, one radius above the surface: focus again on the ball itself
    m.set(**m.centre_on(u, v, im.shape, mag=float(mag)), focus=m.c["focus"] - r * m.px)
    focus_stig(m, float(mag), 10e-6, .07, sigma=(6, .08, .08), crop=np.s_[72:312, 96:416])
    im = m.frame("zoom", res="1024x768")
    u, v, r, rms = particle_outline(im)
    m.say(f"particle d {2 * r * m.px * 1e6:.3f} um, offset {(u - 512) * m.px * 1e6:.2f} {(v - 384) * m.px * 1e6:.2f} um, rms {rms:.2f} px")
    im = m.frame("final", **m.centre_on(u, v, im.shape))
    u, v, r, rms = particle_outline(im)
    d = 2 * r * m.px
    c = m.centre_on(u, v, im.shape)
    m.say(f"particle d {d * 1e6:.3f} um, offset {(u - 512) * m.px * 1e6:.2f} {(v - 384) * m.px * 1e6:.2f} um, rms {rms:.2f} px")
    return c["stageX"], c["stageY"], d


def particle_outline(im):
    h, w = im.shape
    a = ndi.gaussian_filter(clean(im), 3)
    lo, hi = np.median(a), np.percentile(a[h // 4:3 * h // 4, w // 4:3 * w // 4], 99.5)
    lab, n = ndi.label(a > lo + .4 * (hi - lo))
    size = ndi.sum_labels(np.ones_like(a), lab, range(1, n + 1))
    cm = np.array(ndi.center_of_mass(lab > 0, lab, range(1, n + 1)))
    far = np.hypot(cm[:, 0] - h / 2, cm[:, 1] - w / 2)
    k = int(np.argmax(size * (far < h / 3)))
    r = np.sqrt(ndi.binary_fill_holes(lab == k + 1).sum() / np.pi)
    return round_outline(im, cm[k, 1], cm[k, 0], max(2., .5 * r), min(1.8 * r, h))


def particle_find(m):
    x, y, _ = particle(m)
    m.set(stageX=x, stageY=y)
    return dict(x=x, y=y)


def particle_size(m):
    return dict(value=particle(m)[2])


def overview(m, mag=100):
    prepare(m)
    return m.frame("overview", mag=mag, stageX=0.0, stageY=0.0, res="1024x768")


# Part of the overview (100x, pixels) used for focusing: flat, textured, at the height of the targets.
FOCUS_AT = dict(asic=(805, 215, 935, 475), soimems=(40, 220, 135, 620))


def tune_chip(m, im, extra=15000, other=FOCUS_AT["asic"]):
    """Focus and stigmator on the chip's alignment cross: edges in both directions. Parallel tracks cannot fix the
    stigmators (answers were refused as not sharp before this rule).
    other: region to use if the cross is not found."""
    u, v, s = cross(im)
    m.say(f"alignment cross at {u} {v}, strength {s:.0f}")
    tune(m, im, (u - 20, v - 20, u + 20, v + 20) if s > 15 else other, extra=extra)


def tracks(m, x0, x1, axis, sign, extra=15000):
    """Scan one band of the chip's stepped window (stage x0..x1, all 400 um long) for a spot that breaks the stripes.

    Stripes are removed by subtracting the median along them; axis 0: vertical tracks, 1: horizontal.
    sign -1: dark spot (a gap in the metal), +1: bright spot (metal in the dark space). Returns candidates, best first.
    """
    im = overview(m)
    tune_chip(m, im, extra)
    out, mag = [], 900
    for k in range(4):
        im = m.frame("scan", mag=mag, res="1024x768", dwell=2e-6, stageX=(x0 + x1) / 2, stageY=50e-6 + (k - 1.5) * 101e-6)
        a = clean(im)
        w = int((x1 - x0) / m.px / 2)
        a = a[:, 512 - w:512 + w]
        R = ndi.gaussian_filter(a - np.median(a, axis, keepdims=True), 1.5) * sign
        R[:, :2] = R[:, -2:] = 0
        ys = m.c["stageY"] - (np.arange(len(R)) - 383.5) * m.px
        R[(ys < -144e-6) | (ys > 243e-6)] = 0             # ends of the window
        n = 1.4826 * np.median(np.abs(R))
        for _ in range(3):
            v, u = np.unravel_index(R.argmax(), R.shape)
            c = m.centre_on(u + 512 - w, v, im.shape)
            out.append((float(R[v, u] / n), c["stageX"], c["stageY"]))
            R[max(0, v - 15):v + 16, max(0, u - 15):u + 16] = 0
    out.sort(reverse=True)
    m.say("candidates", [(round(s, 1), round(x * 1e6, 1), round(y * 1e6, 1)) for s, x, y in out[:4]])
    return out


def track_crack(m):
    """Open M4 track: over the full width of one track the metal is missing."""
    cand = tracks(m, -488e-6, -446e-6, 0, -1)[:6]
    for refocus in (False, True):                        # second pass only if the quick look finds nothing
        for s, x, y in cand:
            m.set(stageX=x, stageY=y)
            if refocus:
                focus_stig(m, 12000, 8e-6, .05, sigma=(8, .004, .004))
            im = m.frame("zoom", mag=9000, res="1024x768")
            r = gap_in_track(im)
            if r is None:
                m.say("not a full break")
                continue
            m.set(**m.centre_on(r[0], r[1], im.shape))
            # M4 lies a little lower than the cross: correct the focus, keep the stigmators (parallel lines)
            focus_stig(m, 12000, 8e-6, .05, sigma=(8, .004, .004))
            im = m.frame("final", mag=9000, res="1024x768")
            q = gap_in_track(im)
            if q is None:
                continue
            m.say(f"gap {q[2] * m.px * 1e6:.2f} um long at offset {(q[0] - 512) * m.px * 1e6:+.2f} {(q[1] - 384) * m.px * 1e6:+.2f} um")
            c = m.centre_on(q[0], q[1], im.shape)
            m.set(**c)
            m.frame("answer")
            return dict(x=c["stageX"], y=c["stageY"])
    raise RuntimeError("no break found")


def gap_in_track(im, near=110):
    """Break in a vertical track within `near` pixels of the centre: (u, v, length, depth) in pixels, or None.

    Each track is rescaled to 0 (trench) .. 1 (metal). In a break nearly the full width is at the level of the trench,
    and the metal is back on both sides: a scratch or a dark grain never covers the width."""
    a = ndi.gaussian_filter(clean(im), 2)
    P = ndi.gaussian_filter1d(np.median(a, 0), 4)
    lo, hi = np.percentile(np.median(a, 0), 5), np.percentile(P, 90)
    lab, n = ndi.label(P > lo + .25 * (hi - lo))
    h, w = a.shape
    best = None
    for k in range(1, n + 1):
        c = np.flatnonzero(lab == k)
        if len(c) < 20 or c[0] == 0 or c[-1] == w - 1:
            continue
        core = a[:, c[0] + len(c) // 6:c[-1] - len(c) // 6 + 1]
        r = (np.percentile(core, 85, axis=1) - lo) / (np.median(core) - lo)
        for s in ndi.find_objects(ndi.label(r < .5)[0]):
            i, j = s[0].start, s[0].stop
            if j - i < 6 or j - i > 260 or i < 20 or j > h - 20:
                continue
            side = min(np.median(r[max(0, i - 35):i - 6]), np.median(r[j + 6:j + 35]))
            u, v, d = (c[0] + c[-1]) / 2, (i + j - 1) / 2, side - r[i:j].min()
            if side > .7 and max(abs(u - w / 2), abs(v - h / 2)) < near and (best is None or d > best[3]):
                best = (u, v, j - i, d)
    return best


def track_short(m):
    """Metal particle bridging two M3 tracks: a bright ball over the dark space."""
    s, x, y = tracks(m, -438e-6, -398e-6, 1, +1)[0]
    c = dict(stageX=x, stageY=y)
    for i in range(2):
        im = m.frame("find", mag=8000, **c)
        u, v, r = ball_on_stripes(im)
        m.say(f"ball d {2 * r * m.px * 1e6:.2f} um, offset {(u - 512) * m.px * 1e6:+.2f} {(v - 384) * m.px * 1e6:+.2f} um")
        c = m.centre_on(u, v, im.shape)
    m.set(**c)
    return dict(x=c["stageX"], y=c["stageY"])


def ball_on_stripes(im, k=4):
    """Disc that best explains the bright pixels in the dark rows between horizontal tracks: (u, v, r)."""
    a = ndi.gaussian_filter(clean(im), 2)[::k, ::k]
    row = np.median(a, 1)
    lo, hi = np.percentile(row, (5, 80))
    dark = row < lo + .35 * (hi - lo)
    B = np.where(dark[:, None], np.where(a > (lo + hi) / 2, 1.0, -1.0), 0.0)
    B[:, :3] = B[:, -3:] = 0
    best = None
    for r in np.arange(8, 60, 2.0):
        n = int(r) + 1
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        D = (np.hypot(x, y) <= r).astype(float)
        s = ndi.correlate(B, D, mode="constant")
        v, u = np.unravel_index(s.argmax(), s.shape)
        if best is None or s[v, u] > best[0]:
            best = (s[v, u], u, v, r)
    _, u, v, r = best
    return u * k + k / 2, v * k + k / 2, r * k


def pads(im):
    """Centres (u, v) [pixel] of the gold contact pads in the MEMS overview: a column at the left and one at the right."""
    a = ndi.gaussian_filter(clean(im), 2)
    out = []
    for u0, u1 in ((76, 112), (912, 948)):
        col = np.median(a[:, u0:u1], 1)
        lab, n = ndi.label(col > (np.percentile(col, 10) + np.percentile(col, 98)) / 2)
        for k in range(1, n + 1):
            r = np.flatnonzero(lab == k)
            if 30 < len(r) < 90:
                out.append(((u0 + u1 - 1) / 2, r.mean()))
    return out


def pad_crack(m):
    """Open crack in one of the gold pads: a dark line with gold on both sides. Every pad is seen whole."""
    im = overview(m)
    px = m.px
    P = [(-(u - 511.5) * px, -(v - 383.5) * px) for u, v in pads(im)]
    m.say("pads", [(round(x * 1e6), round(y * 1e6)) for x, y in P])
    tune(m, im, FOCUS_AT["soimems"], extra=15000)
    left, places = sorted((p for p in P if p[0] > 0), key=lambda p: p[1]), [p for p in P if p[0] < 0]
    while left:                                            # two neighbouring pads of the column fit in one image
        pair = [left.pop(0)]
        if left and left[0][1] - pair[0][1] < 110e-6:
            pair.append(left.pop(0))
        places.append((pair[0][0], np.mean([p[1] for p in pair])))
    found = []
    for x, y in places:
        im = m.frame("pads", mag=490, stageX=x, stageY=y, res="1024x768", dwell=2e-6)
        for s, u, v, n in cracks(im):
            c = m.centre_on(u, v, im.shape)
            found.append((s, c["stageX"], c["stageY"], n * m.px))
    found.sort(reverse=True)
    m.say("cracks", [(round(s, 1), round(x * 1e6, 1), round(y * 1e6, 1), round(L * 1e6, 1)) for s, x, y, L in found[:4]])
    s, x, y, L = found[0]
    c, g, sure = dict(stageX=x, stageY=y), float(np.clip(.127 * .75 / (2.2 * L), 800, 5000)), 0
    for _ in range(5):
        im = m.frame("zoom", mag=g, **c)
        r = slit(im, m.px)
        if r is None:
            m.say(f"no crack seen at {g:.0f}x")
            g = max(g / 1.8, 800.)
            continue
        u, v, n, cut = r
        m.say(f"crack {n * m.px * 1e6:.2f} um long{', cut by the image' if cut else ''}, offset {(u - 512) * m.px * 1e6:+.2f} "
              f"{(v - 384) * m.px * 1e6:+.2f} um")
        c = m.centre_on(u, v, im.shape)
        if cut:
            g = max(g / 1.8, 600.)
        elif np.hypot(u - 511.5, v - 383.5) * m.px < .3e-6:
            break
    m.set(**c)
    return dict(x=c["stageX"], y=c["stageY"])


def slit(im, px):
    """Open crack near the centre of a close-up of the gold: (u, v, length, cut) in pixels, or None.
    cut: the line leaves the image, so a wider view is needed."""
    a = clean(im)
    s = ndi.gaussian_filter(a, max(.15e-6 / px, 1.0))
    h, w = a.shape
    lab, n = ndi.label(s < .62 * np.median(s[h // 4:3 * h // 4, w // 4:3 * w // 4]), np.ones((3, 3)))
    best = None
    for i, sl in enumerate(ndi.find_objects(lab)):
        L = float(np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
        if L * px < 4e-6:
            continue
        mk = np.argwhere(lab[sl] == i + 1)
        if len(mk) / L * px > 3e-6:                        # too thick: the silicon around the pad
            continue
        far = np.hypot(mk[:, 0] + sl[0].start - h / 2, mk[:, 1] + sl[1].start - w / 2).min()
        if best is None or far < best[0]:
            cut = sl[0].start < 3 or sl[1].start < 3 or sl[0].stop > h - 3 or sl[1].stop > w - 3
            best = (far, (sl[1].start + sl[1].stop - 1) / 2, (sl[0].start + sl[0].stop - 1) / 2, L, cut)
    return best[1:] if best else None


def cracks(im, scale=1.5, n=2):
    """Dark thin connected lines on the gold: [(score, u, v, length)], middle of the line and its length in pixels."""
    a = clean(im)
    s = ndi.gaussian_filter(a, scale)
    big = int(8 * scale) | 1
    med = ndi.median_filter(s[::2, ::2], big)
    med = np.kron(med, np.ones((2, 2)))[:a.shape[0], :a.shape[1]]
    R = med - s
    k = 1.4826 * np.median(np.abs(R - np.median(R)))
    # gold only: brighter than the silicon around it, without a margin along the pad's outline
    b = ndi.uniform_filter(s, 15)
    lo, hi = np.percentile(b, (3, 97))
    gold = b > lo + .55 * (hi - lo) if hi - lo > .06 else np.ones(b.shape, bool)
    gold = ndi.binary_erosion(ndi.binary_closing(gold, iterations=12, border_value=0), iterations=9, border_value=1)
    lab, q = ndi.label((R > 4 * k) & gold, np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        L = np.hypot(h, w)
        if L < 12 or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == a.shape[0] or sl[1].stop == a.shape[1]:
            continue
        mk = lab[sl] == i + 1
        # gold on both sides: the surroundings must be at the level of the pad and uniform
        y0, y1, x0, x1 = max(sl[0].start - 25, 0), sl[0].stop + 25, max(sl[1].start - 25, 0), sl[1].stop + 25
        around = med[y0:y1, x0:x1]
        flat = np.ptp(np.percentile(around, (5, 95))) / np.median(around)
        fill = mk.sum() / L / scale
        out.append((L * (R[sl][mk].mean() / k) * np.exp(-(flat / .25) ** 2), (sl[1].start + sl[1].stop - 1) / 2,
                    (sl[0].start + sl[0].stop - 1) / 2, float(L)))
    out.sort(reverse=True)
    return out[:n] or [(0.0, a.shape[1] / 2, a.shape[0] / 2, 20.0)]


def combs(im):
    """The two finger combs in the MEMS overview: [(u0, v0, u1, v1)], left and right of the plate.

    Found from the two tall gold bars that hold the fixed fingers, at the same height on both sides of the plate."""
    a = clean(im)
    s = ndi.gaussian_filter(a, 1.2)
    best = None
    for t in np.linspace(*np.percentile(s, (70, 98)), 12):
        lab, n = ndi.label(ndi.binary_opening(s > t, np.ones((9, 9))))
        bars = []
        for sl in ndi.find_objects(lab):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if 70 < h < 260 and 10 < w < 32:
                bars.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
        for p in bars:
            for q in bars:
                miss = abs(p[1] - q[1]) + abs(p[3] - q[3])
                if 150 < q[0] - p[2] < 520 and miss < 14 and (best is None or miss < best[0]):
                    best = (miss, p, q)
    if best is None:
        raise RuntimeError("finger combs not found")
    _, p, q = best
    E = np.abs(np.diff(ndi.uniform_filter1d(a, 15, axis=1), axis=0, prepend=a[:1]))
    v0, v1 = max(p[1], q[1]), min(p[3], q[3])
    z = ndi.uniform_filter1d(E[v0 + 8:v1 - 8].mean(0), 5)
    L, R = z[p[2] + 10:(p[2] + q[0]) // 2], z[(p[2] + q[0]) // 2:q[0] - 10][::-1]
    w = []
    for y in (L, R):
        t = (np.median(y[:25]) + np.percentile(y, 20)) / 2
        w.append(10 + int(np.argmax(y < t)) if (y < t).any() else 60)
    w = min(w)
    return [(p[2] + 3, v0, p[2] + w, v1), (q[0] - w, v0, q[0] - 3, v1)]


def specks(im, half, n=3):
    """Bright spots on the dark floor between the horizontal fingers: [(strength in noise units, u, v)].

    half: half-width [pixel] of the place where the fingers overlap, centred in the image."""
    a = np.clip(clean(im), 0, 1)
    u0, u1 = max(int(a.shape[1] / 2 - half), 8), min(int(a.shape[1] / 2 + half), a.shape[1] - 8)
    c = a[:, u0:u1]
    row = np.median(c, 1)
    floor = np.percentile(row, 10)
    dark = row < floor + .5 * (np.percentile(row, 95) - floor)
    dark[:4] = dark[-4:] = False
    R = c - ndi.median_filter(c, (1, 41))                # the same row nearby: finger edges disappear
    s = 1.4826 * np.median(np.abs(R[dark]))
    G = ndi.gaussian_filter(np.where(dark[:, None], R, 0), .8) / (.36 * s)
    out = []
    for _ in range(n):
        v, u = np.unravel_index(G.argmax(), G.shape)
        out.append((float(G[v, u]), int(u + u0), int(v)))
        G[max(0, v - 12):v + 13, max(0, u - 12):u + 13] = 0
    return out


def survey_combs(m, boxes, mag):
    found = []
    fov = .127 / mag
    for u0, v0, u1, v1 in boxes:
        x = -((u0 + u1) / 2 - 511.5) * 1.2402e-6
        ya, yb = [-(v - 383.5) * 1.2402e-6 for v in (v0 + 4, v1 - 4)]
        width = .78 * (u1 - u0) * 1.2402e-6              # without the finger tips
        nx, ny = int(np.ceil(width / (.95 * fov))), int(np.ceil((ya - yb) / (.95 * .75 * fov)))
        for i in range(nx):
            for k in range(ny):
                im = m.frame("comb", mag=mag, stageX=x + width * ((i + .5) / nx - .5), stageY=yb + (ya - yb) * (k + .5) / ny,
                             res="1024x768", dwell=3e-6)
                for s, u, v in specks(im, width / nx / 2 / m.px):
                    c = m.centre_on(u, v, im.shape)
                    found.append((s, c["stageX"], c["stageY"]))
    found.sort(reverse=True)
    m.say(f"specks at {mag}x", [(round(s, 1), round(x * 1e6, 1), round(y * 1e6, 1)) for s, x, y in found[:4]])
    return found


def gap_particle(m):
    """Small bright ball in the dark space between two comb fingers."""
    im = overview(m)
    boxes = combs(im)
    m.say("combs", [[int(q) for q in b] for b in boxes])
    tune(m, im, FOCUS_AT["soimems"], extra=15000)
    found = survey_combs(m, boxes, 900)
    rival = next((q[0] for q in found if np.hypot(q[1] - found[0][1], q[2] - found[0][2]) > 2e-6), 0)
    if found[0][0] < 14 or found[0][0] < 1.6 * rival:    # nothing stands out: look again, closer
        found = sorted(found[:2] + survey_combs(m, boxes, 1700)[:3], reverse=True)
    _, x, y = found[0]
    im = m.frame("zoom", mag=12000, stageX=x, stageY=y)
    u, v, r = dot_outline(im)
    m.set(**m.centre_on(u, v, im.shape, mag=20000))
    focus_stig(m, 20000, 6e-6, .04, sigma=(8, .05, .05))
    im = m.frame("final", res="1024x768")
    u, v, r = dot_outline(im)
    m.say(f"ball d {2 * r * m.px * 1e6:.2f} um, offset {(u - 512) * m.px * 1e6:+.2f} {(v - 384) * m.px * 1e6:+.2f} um")
    c = m.centre_on(u, v, im.shape)
    m.set(**c)
    return dict(x=c["stageX"], y=c["stageY"])


def dot_outline(im):
    """The compact bright body nearest the centre of the image, not touching other bright parts: (u, v, r)."""
    a = ndi.gaussian_filter(clean(im), 3)
    h, w = a.shape
    best = None
    for t in np.linspace(np.percentile(a, 30), np.percentile(a, 99), 14):
        lab, n = ndi.label(a > t)
        for k, sl in enumerate(ndi.find_objects(lab)):
            b = lab[sl] == k + 1
            b = ndi.binary_fill_holes(b)
            hh, ww = b.shape
            if b.sum() < 150 or max(hh, ww) > h / 2 or min(hh, ww) < .6 * max(hh, ww) or sl[0].start == 0 or sl[0].stop == h:
                continue
            fill = b.sum() / (np.pi / 4 * hh * ww)
            cy, cx = sl[0].start + hh / 2, sl[1].start + ww / 2
            s = min(fill, 1 / fill) - 1.5 * np.hypot(cx - w / 2, cy - h / 2) / h + .1 * np.log(b.sum() / 150)
            if best is None or s > best[0]:
                best = (s, cx - .5, cy - .5, (hh + ww) / 4)
    return best[1:] if best else (w / 2, h / 2, 10.0)


def lens_disc(im):
    """Centre and radius of the metalens (pixels) in an overview: the largest bright round area."""
    a = ndi.gaussian_filter(clean(im), 3)
    bg = np.median(a)
    hi = np.percentile(a, 97)
    lab, n = ndi.label(a > (bg + hi) / 2)
    k = 1 + int(np.argmax(ndi.sum_labels(np.ones_like(a), lab, range(1, n + 1))))
    f = ndi.binary_fill_holes(lab == k)
    v, u = ndi.center_of_mass(f)
    return u, v, float(np.sqrt(f.sum() / np.pi))


def patch(m, sign):
    """Square on the metalens, darker (sign -1) or brighter (+1) than the pillars. Returns stage x, y and side."""
    im = overview(m)
    u, v, r = lens_disc(im)
    m.say(f"lens radius {r * m.px * 1e6:.1f} um")
    im = m.frame("lens", **m.centre_on(u, v, im.shape, mag=float(.127 * .75 / (2.1 * r * m.px))))
    R = r * .127 / 100 / 1024 / m.px
    a = ndi.uniform_filter(clean(im), 13)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    rad = np.hypot(x - 511.5, y - 383.5)
    inside = rad < R - 14
    # remove the ring pattern of the lens: compare with the median at the same radius
    q = (rad / 2).astype(int)
    prof = ndi.median(a, q, np.arange(q.max() + 1))
    d = np.where(inside & (rad > 8), (a - prof[q]) * sign, -9)
    v, u = np.unravel_index(d.argmax(), d.shape)
    reg = ndi.label(np.where(inside, d, -9) > d.max() / 2)[0]
    reg = reg == reg[v, u]
    v, u = ndi.center_of_mass(reg)
    side = float(np.sqrt(reg.sum())) * m.px
    m.say(f"patch contrast {d.max():.3f}, side about {side * 1e6:.1f} um")
    c = m.centre_on(u, v, im.shape)
    corner = dict(stageX=c["stageX"] - side / 2, stageY=c["stageY"] - side / 2)
    m.set(**corner, mag=2500)
    focus_stig(m, 2500, 40e-6, .25, sigma=(8, .5, .5), around_zero=True)
    focus_stig(m, 7000, 15e-6, .1, sigma=(8, .2, .2))
    g = float(min(.127 * .75 / (1.7 * side), 8000))
    for i in range(2):
        im = m.frame("zoom", **c, mag=g, res="1024x768")
        u, v, sx, sy = square(im, side / m.px)
        m.say(f"square {sx * m.px * 1e6:.3f} x {sy * m.px * 1e6:.3f} um, offset {(u - 512) * m.px * 1e6:+.2f} {(v - 384) * m.px * 1e6:+.2f} um")
        c = m.centre_on(u, v, im.shape)
        side = (sx + sy) / 2 * m.px
    m.set(**c)
    return c["stageX"], c["stageY"], side


def square(im, side):
    """Axis-aligned square near the centre: centre (u, v) and both sides, from the half-level of the averaged edges."""
    a = ndi.gaussian_filter(clean(im), 1.5)
    h, w = a.shape
    c = [w / 2, h / 2]
    s = [side, side]
    for _ in range(3):
        for ax in (0, 1):
            o = 1 - ax
            lo, hi = int(max(c[o] - .35 * s[o], 0)), int(min(c[o] + .35 * s[o], a.shape[ax]))
            P = np.median(a[lo:hi] if ax == 0 else a[:, lo:hi], axis=ax)
            e = []
            for sg in (-1, 1):
                e0 = c[ax] + sg * s[ax] / 2
                t = np.arange(len(P))
                inn = np.median(P[(sg * (t - e0) < -.12 * s[ax]) & (sg * (t - e0) > -.35 * s[ax])])
                out = np.median(P[(sg * (t - e0) > .12 * s[ax]) & (sg * (t - e0) < .3 * s[ax])])
                z = (P - (inn + out) / 2) * np.sign(inn - out)
                j = np.flatnonzero(np.diff(np.sign(z)) != 0)
                j = j[np.abs(j - e0) < .2 * s[ax]]
                j = j[(z[j] > 0) == (sg > 0)]
                if len(j):
                    k = j[np.argmin(np.abs(j - e0))]
                    e.append(k + z[k] / (z[k] - z[k + 1]))
                else:
                    e.append(e0)
            c[ax], s[ax] = (e[0] + e[1]) / 2, e[1] - e[0]
    return c[0], c[1], s[0], s[1]


def patch_etched(m):
    x, y, _ = patch(m, -1)
    return dict(x=x, y=y)


def patch_unetched(m):
    return dict(value=patch(m, +1)[2])


def cone_angle(m, height=0.6e-6):
    """Taper of the pillars: seen from above, the side wall is the bright ring between the top edge and the base edge."""
    im = overview(m)
    u, v, s = test_field(im)
    c = m.centre_on(u, v, im.shape)
    x, y = c["stageX"], c["stageY"]
    _, w, _ = measure_pillars(m, x, y)
    return dict(value=float(np.arctan(w / height)))


SOLVERS = {"hunt-cone-angle": cone_angle, "hunt-particle-find": particle_find, "hunt-particle-size": particle_size,
           "hunt-track-crack": track_crack, "hunt-track-short": track_short,
           "hunt-pad-crack": pad_crack, "hunt-gap-particle": gap_particle,
           "hunt-patch-etched": patch_etched, "hunt-patch-unetched": patch_unetched}
