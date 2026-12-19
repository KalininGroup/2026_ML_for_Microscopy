"""Solvers of the 16 measurement tasks. Each takes an open Scope and returns one number in SI units.

All sizes come from edges placed at the steepest slope of an averaged profile, with the pixel size from the
magnification. Lengths are measured on several repeats of the same structure and the median is kept."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c3_02_sem_defect_hunt"))
from hunt import FOCUS_AT, combs, lens_disc, overview, tune_chip
from lines import line_widths, teeth
from foot import decide, fingers, look, wall_end
from walls import ends, height, one_edge, rows
from semlib.scope import SCALE
from semlib.column import PAIRS, clean, corner_field, focus_stig, prepare, tune, tune_cross, tune_pairs
from semlib.measure import bars, fit_circle, folded, profile, spacing
from pillars2 import diameters, pillar_near, rings, taper
from semlib.pillars import focus_pillars, lattice_period, measure_pillars, test_field

HFW = .127 * SCALE                  # field of view x magnification [m]
PX100 = HFW / 100 / 1024          # pixel of the 100x overview [m]
FOCUS_AT = dict(FOCUS_AT, photonic=(365, 455, 460, 560))


def at(u, v):
    """Stage position that centres pixel (u, v) of the overview."""
    return dict(stageX=-(u - 511.5) * PX100, stageY=-(v - 383.5) * PX100)


def start(m, kind, extra=15000):
    im = overview(m)
    tune_cross(m, im, FOCUS_AT.get(kind))
    m.set(res="1024x768", dwell=2e-6)
    return im


def touch_up(m, mag, df=8e-6, **where):
    """Focus correction at the place to be measured (layers have different heights); the stigmators stay."""
    m.set(**where)
    focus_stig(m, mag, df, 0, sigma=(8, .002, .002), res="1024x768")


# ---------------------------------------------------------------- MEMS comb
def finger_frames(m, im, mag=2200):
    """Edges of the comb fingers in four images (both combs, two heights): list of arrays (top, bottom) [m]."""
    out, m.comb_at, m.comb_px = [], [], HFW / mag / 1024
    for u0, v0, u1, v1 in combs(im):
        c = at((u0 + u1) / 2, (v0 + v1) / 2)
        for dy in (-13e-6, 13e-6):
            fr = m.frame("comb", mag=mag, stageX=c["stageX"], stageY=c["stageY"] + dy)
            a = clean(fr)
            P = np.percentile(a, 30, axis=1)            # low percentile: patches of residue in the trench do not count
            b = bars(P, level=.6)
            w = np.median(b[:, 1] - b[:, 0])
            ok = np.abs(b[:, 1] - b[:, 0] - w) < .12 * w
            b = b[ok & (b[:, 0] > 5) & (b[:, 1] < len(P) - 6)]
            out.append(b * m.px)
            m.comb_at.append((c["stageX"], c["stageY"] + dy))
    return out


def rims(P, w):
    """Fingers in a close-up: a strong rise followed by a strong fall about w pixels later."""
    g = np.gradient(ndi.gaussian_filter1d(P, 1.2))
    g[:4] = g[-4:] = 0
    pk = lambda z: [i for i in range(6, len(z) - 6) if z[i] > .35 * z.max() and z[i] == z[i - 6:i + 7].max()]
    L, R = pk(g), pk(-g)
    out = [(sub(g, a), sub(-g, b)) for a in L for b in R if abs((b - a) / w - 1) < .1]
    return np.array(out).reshape(-1, 2)


def mems(m):
    B = finger_frames(m, start(m, "soimems"))
    W = np.concatenate([b[:, 1] - b[:, 0] for b in B])
    w = float(np.median(W))
    G, two = [], []
    for b in B:
        g = b[1:, 0] - b[:-1, 1]
        G += list(g)
        c = b.mean(1)
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                two.append(c[j] - c[i])
    G, two = np.array(G), np.array(two)
    G = G[G < 8 * G.min()]                                # a missed finger leaves a much larger gap
    # fingers alternate fixed / moving, so gaps alternate narrow / wide: split at the largest step
    s = np.sort(G)
    k = int(np.argmax(np.diff(s))) + 1
    narrow, wide = (np.median(s[:k]), np.median(s[k:])) if len(s) > 1 else (s[0], s[0])
    if wide / narrow < 1.08:
        narrow = wide = float(np.median(s))
    p0 = 2 * w + narrow + wide
    q = two[np.abs(two / p0 - np.round(two / p0)) < .06]
    n = np.round(q / p0)
    q, n = q[n > 0], n[n > 0]
    pitch = float((q * n).sum() / (n * n).sum()) if len(q) else float(p0)
    m.say(f"fingers {len(W)}: width {w * 1e6:.3f}, gaps {narrow * 1e6:.3f} / {wide * 1e6:.3f}, pitch {pitch * 1e6:.3f} um "
          f"(sum of parts {p0 * 1e6:.3f})")
    # close-up of one finger and its narrow gap: 15 nm pixels instead of 56
    W2, G2 = [], []
    for (x, y0), b in zip(m.comb_at, B):
        g = b[1:, 0] - b[:-1, 1]
        k = next((i for i in range(len(g)) if abs(g[i] / narrow - 1) < .12), None)
        if k is None:
            continue
        c = (b[k, 1] + b[k + 1, 0]) / 2
        fr = m.frame("close", mag=float(.127 * .75 / (1.6 * (narrow + 2 * w))), stageX=x, stageY=y0 - (c - 383.5 * m.comb_px))
        q = rims(np.median(clean(fr), 1), w / m.px)
        q = np.array(line_widths(fr.T, m.px, reach=90e-9, smooth=m.px, full=True, near=q) or np.zeros((0, 2)))
        q = q[np.abs(q[:, 1] - q[:, 0] - w) < .1 * w]
        W2 += list(q[:, 1] - q[:, 0])
        G2 += [h for h in q[1:, 0] - q[:-1, 1] if abs(h / narrow - 1) < .12]
    if W2 and G2:
        w, narrow = float(np.median(W2)), float(np.median(G2))
        m.say(f"close-up: width {w * 1e6:.3f} um ({len(W2)}), narrow gap {narrow * 1e6:.3f} um ({len(G2)})")
    return w, float(narrow), pitch


def mems_height(m, tilts=((.4, .6), (.5, .66))):
    """Tilt the sample: the free side wall of the last finger shows with length h sin(t). Two tilts on each comb; if the looks do not agree on
    one height, once more with the tilts exchanged."""
    im = start(m, "soimems")
    f, L = m.c["focus"], []                               # looks at the whole wall (foot.look), both combs
    for again in (0, 1):
        for k, box in enumerate(combs(im)):
            try:
                finger_side(m, box, f, tilts[(k + again) % 2], L)
            except (IndexError, ValueError, ZeroDivisionError) as e:
                m.say(f"one comb not measured: {e!r}")    # the other comb has the same fingers
                m.set(tilt=0.0, focus=f)
        if not L:
            continue
        h, sure = decide(L, m.say)
        if sure:
            break
    if not L:
        raise RuntimeError("no finger wall found")
    return h


def finger_side(m, box, f, tilts, L, t=0.5):
    """Find the side wall of the last finger of one comb, look at it at each of the tilts, add the results to L."""
    c = at((box[0] + box[2]) / 2, box[3] - 4)
    fr = m.frame("flat", mag=2200, **c)
    P = np.percentile(clean(fr), 30, axis=1)
    b = fingers(P, bars(P, level=.6), m.px)
    y = c["stageY"] - (b[-1, 1] - 383.5) * m.px           # lower edge of the last finger to the centre
    mag, v0 = 1500.0, 389.
    for i in range(2):
        v = m.tilted(t, c["stageX"], y, f, mag=mag)
        v["focus"] += 5e-6
        fr = m.frame("tilt", **v)
        r = wall_band(fr, v0, m.px, 12 if i == 0 else 40)
        end, kind = (r[1], "?") if i == 0 else wall_end(fr, m.px, r[0])
        h = max((end - r[0]) * m.px / np.sin(t), .8e-6)
        m.say(f"finger wall from row {r[0]:.1f} to {end:.1f} ({kind}): height {h * 1e6:.3f} um")
        mag = float(np.clip(.127 * .75 * .45 / (h * np.sin(t)), 1600, 15000))
        edge = y - (r[0] - 383.5) * m.px / np.cos(t)      # stage position that centres the upper edge
        y = edge - h * np.tan(t) / 2                      # second image: the middle of the wall to the centre
        v0 = 383.5 - h * np.sin(t) / 2 / (HFW / mag / 1024)
    for tk in tilts:                                      # close-ups of the whole wall with a part of both flat surfaces
        for again in (0, 1):
            g = float(min(.127 * .75 * .58 / (h * np.sin(tk)), 40000))
            v = m.tilted(tk, c["stageX"] + 8e-6, edge - h * np.tan(tk) / 2, f, mag=g)
            v["focus"] += h / np.cos(tk) / 2              # focus half way down the wall
            m.set(**v, dwell=2e-6)
            if not again:
                f0 = m.c["focus"], m.c["stigX"], m.c["stigY"]
                touch_up(m, g, 6e-6)
                if abs(m.c["focus"] - f0[0]) > 3e-6:      # the focus is known to 1-2 um here: a larger step is an error
                    m.set(focus=f0[0], stigX=f0[1], stigY=f0[2])
            seen = []
            for dx in (0., -8e-6):
                fr = m.frame(f"wall{100 * tk:.0f}", stageX=c["stageX"] + dx)
                q = look(fr, m.px, tk)
                seen.append(q)
                m.say(f"tilt {tk}: rows {q['top']:.1f} {q['foot']:.1f} {q['kind']}, edges {q['h'] * 1e9:.0f} nm, slices "
                      + ("-" if q["s"] is None else f"{q['s'] * 1e9:.1f} nm"))
                if not again and not dx and abs(q["h"] / h - 1) > .12:
                    break                                 # the survey was wrong: frame the wall again
            else:
                break
            h = q["h"]
        L += seen
    m.set(tilt=0.0, focus=f)


def wall_band(fr, v0, px, search=40):
    """Rows of the upper and the lower edge of a finger wall seen at tilt; v0: expected row of the upper edge.

    The wall has vertical streaks. Its lower end is where the streaks stop or change: below it there is the floor on some
    specimens and the wall of a deeper cavity on others, so brightness alone is not a safe sign."""
    a = clean(fr)[:, 150:874]
    g = -np.gradient(ndi.gaussian_filter1d(np.median(a, 1), 1.0))
    k0, k1 = int(max(v0 - search, 3)), int(min(v0 + search, len(g) - 4))
    T = max(int(round(.394e-6 / px)), 3)                  # one period of the ripple of tilted surfaces (at tilt 0.5)
    B = ndi.uniform_filter1d(np.median(a, 1), 2 * T)      # the top of the finger is brighter than its wall, rims aside
    step = np.array([B[max(r - T - 2, 0)] - B[min(r + T + 2, len(B) - 1)] for r in range(k0, k1)])
    i = k0 + int(step.argmax())
    k2 = max(i - T // 2 - 2, 3)
    i = k2 + int(g[k2:i + T // 2 + 3].argmax())
    H = ndi.gaussian_filter1d(a, 2, axis=1)
    H = H - ndi.uniform_filter1d(H, 81, axis=1)
    H = ndi.uniform_filter1d(H, T, axis=0)
    H /= H.std(1, keepdims=True) + 1e-6
    n = int(2.4 * T)                                       # rows just below the upper edge: the pattern of this wall
    for _ in range(4):
        c = H @ H[i + 5:i + 5 + n].mean(0)
        c = ndi.median_filter(c, T | 1) / np.median(c[i + 5:i + 5 + n])
        low = np.flatnonzero(c[i + 5:] < .5)
        j = i + 5 + int(low[0]) if len(low) else len(c) - 4
        if .8 * (j - i) < 1.3 * n:
            break
        n = int(.8 * (j - i))                             # use more of the wall and look again
    # a free lower edge shines: then the edge is the fall after the bright line
    P = ndi.gaussian_filter1d(np.median(a, 1), 1.0)
    k0, k1 = max(j - T, i + 4), min(j + T, len(P) - 4)
    k = k0 + int(P[k0:k1].argmax())
    if j > i + 12 and P[k] > 1.8 * np.percentile(P[i + 5:j - 3], 90):
        return sub(g, i), sub(g, k + int(g[k:k + 8].argmax()))
    # otherwise the wall stands on the floor: its last row is the last one that still carries the streaks of the wall.
    # The ripple hides them for part of every period, so gaps up to one period are allowed
    H = ndi.gaussian_filter1d(a, 1.5, axis=1)
    H = H - ndi.uniform_filter1d(H, 61, axis=1)
    p = H[i + 4:max(j - T, i + 4 + T)].mean(0)
    K = ndi.uniform_filter1d(H, 3, axis=0)
    c = (K @ p) / np.sqrt((K ** 2).sum(1) * (p ** 2).sum())
    r = i + T
    while True:
        more = np.flatnonzero(c[r + 1:r + 1 + int(1.2 * T)] > .35)
        if not len(more):
            break
        r += 1 + int(more[-1])
    tail = np.flatnonzero(c[r:r + 6] > .2)
    return sub(g, i), float(r + (tail[-1] if len(tail) else 0) + min(2, T // 5))


def sub(z, j):
    q = z[j - 1] - 2 * z[j] + z[j + 1]
    return j + (.5 * (z[j - 1] - z[j + 1]) / q if q else 0)


# ---------------------------------------------------------------- chip
LAYERS = {1: (-325e-6, 1), 2: (-371.5e-6, 0), 3: (-419e-6, 1), 4: (-467.5e-6, 0)}     # stage x of the band, stripe axis


TRACK_MAG = {1: 90000, 2: 70000, 3: 45000, 4: 22000}


def track_width(m, layer, n=2):
    start(m, "asic")
    x, ax = LAYERS[layer]
    m.set(stageX=x, stageY=28e-6, srot=np.pi / 2 if ax == 1 else 0.0)        # tracks vertical in the image
    # the layers lie 4-6 um away from the cross: 2 um of wrong focus make an M1 track 4 % wider, so two pairs
    m.set(focus=m.c["focus"] + {1: 5.6e-6, 2: 5.2e-6, 3: 4.3e-6, 4: 3.8e-6}[layer])
    tune_pairs(m, plan=((min(TRACK_MAG[layer] / 2, 25000), 8., "1024x768"), (min(TRACK_MAG[layer] * .6, 40000), 4., "1024x768")),
               sigma=(3., .002, .002), recentre=False)
    W = []
    for k in range(n):
        fr = m.frame("tracks", mag=TRACK_MAG[layer], spot=2, dwell=3e-6, contrast=30, stageY=50e-6 + 9e-6 * k)
        r = line_widths(fr, m.px)
        W.append(r[0])
        m.say(f"M{layer}: width {r[0] * 1e9:.1f} nm, pitch {r[1] * 1e9:.1f} nm, scatter of {r[3]} tracks {r[2] * 1e9:.1f} nm")
    return float(np.mean(W))


# ---------------------------------------------------------------- metalens
def lens_diameter(m):
    im = overview(m)
    tune_cross(m, im, plan=PAIRS[:3])
    u, v, r = lens_disc(im)
    g = float(.127 * .75 / (2.15 * r * PX100))
    c = at(u, v)
    D = []
    for k in range(2):
        fr = m.frame("lens", mag=g, res="1024x768", dwell=3e-6, **c)
        R = r * PX100 / m.px
        u1, v1, r1, rms = disc_edge(fr, 512, 384, R)
        c = m.centre_on(u1, v1, fr.shape)
        D.append(2 * r1 * m.px)
        m.say(f"lens diameter {D[-1] * 1e6:.2f} um, rms {rms:.2f} px")
    return D[-1]


def disc_edge(fr, u, v, R, n=360):
    """Circle through the half-level points of the radial brightness between inside and outside."""
    a = ndi.gaussian_filter(clean(fr), 2.0)
    for _ in range(3):
        th = np.arange(n) * 2 * np.pi / n
        rr = np.arange(.85 * R, 1.12 * R, .25)
        Q = ndi.map_coordinates(a, [v + np.outer(np.sin(th), rr), u + np.outer(np.cos(th), rr)], order=1, mode="nearest")
        Q = ndi.uniform_filter1d(Q, 5, axis=0, mode="wrap")
        inn, out = np.median(Q[:, rr < .93 * R]), np.median(Q[:, rr > 1.06 * R])
        k = np.argmax(Q < (inn + out) / 2, axis=1)
        e = rr[k]
        ok = k > 0
        u, v, R, rms = fit_circle(u + e[ok] * np.cos(th[ok]), v + e[ok] * np.sin(th[ok]))
    return u, v, R, rms


def field_place(m):
    im = overview(m)
    u, v, s = test_field(im)
    m.field_half = s * PX100 / 2
    c = at(u, v)
    return im, c["stageX"], c["stageY"]


def lens_period(m):
    im, x, y = field_place(m)
    focus_pillars(m, im, x, y, hv=1500, spot=5, mag=12000)
    T = []
    for k in range(3):
        fr = m.frame("lattice", mag=12000, res="1024x768", dwell=2e-6, stageX=x - 8e-6 + 8e-6 * k, stageY=y - 8e-6)
        T.append(lattice_period(clean(fr)) * m.px)
    m.say("lattice spacing [nm]", [round(t * 1e9, 2) for t in T])
    return float(np.median(T))


def pillar_diameter(m):
    """Outer fall of brightness of all the pillars in two survey images. If the walls are not vertical (several rings), the top edge
    comes from the rings instead (pillars2.taper)."""
    im, x, y = field_place(m)
    focus_pillars(m, im, x, y, 2000, 2, mag=40000)
    D, T = [], None
    for k in range(2):
        fr = m.frame("survey", mag=30000 if k == 0 else 40000, contrast=30, dwell=3e-6, res="1024x768", stageX=x - 8e-6, stageY=y - 2e-6 - 5e-6 * k)
        d, sd, n, T = diameters(fr, m.px, T)
        D.append(d)
        m.say(f"{n} pillars, spacing {T * 1e9:.1f} nm: diameter {d * 1e9:.1f} nm, one pillar varies by {sd * 1e9:.1f}")
    c = m.centre_on(*pillar_near(fr, m.px, T), fr.shape)
    fr = m.frame("close", mag=float(np.clip(.127 / (1.9 * T), 60000, 220000)), contrast=36, **c)
    n = np.median([len(z) for _, z in rings(fr, m.px, T)])
    m.say(f"rings on one pillar: {n:.0f}")
    if n > 3:
        return 2 * taper(m, im, x, y, 4)[1]
    return float(np.mean(D))


# ---------------------------------------------------------------- photonic chip
def grating(m):
    """Raised teeth of the grating coupler (left window): pitch and tooth width from the averaged cross profile."""
    start(m, "photonic")
    m.set(stageX=509e-6, stageY=0.0)
    touch_up(m, 8000)
    fr = m.frame("grating", mag=4500)
    Q = profile(fr, 0, .25, .75)
    p, w = folded(Q[150:880])
    P, D = [p * m.px], []
    mag = float(np.clip(.127 / (6.5 * p * m.px), 4500, 25000))
    for y in (0.0, -4e-6, 4e-6):
        fr = m.frame("teeth", mag=mag, stageX=509e-6, stageY=y)
        Q = profile(fr, 0)
        p, w = folded(Q)
        P.append(p * m.px)
        r = line_widths(fr, m.px, reach=70e-9, smooth=5e-9, full=True, near=teeth(Q, w))          # every row: rough edges are not smeared
        W = np.array([b - a for a, b in r]) if r else np.array([w * m.px])
        W = W[np.abs(W / np.median(W) - 1) < .06]
        D.append(float(W.mean() / (p * m.px)))
    m.say("grating pitch [nm]", [round(q * 1e9, 1) for q in P], "duty", [round(d, 4) for d in D])
    return float(np.median(P)), float(np.median(D))


def spiral_pitch(m):
    """Buried spiral: backscattered electrons at 15 kV come from below the oxide, so the turns show under the heater."""
    start(m, "photonic")
    c = at(528, 325)
    fr = m.frame("bse", mag=300, hv=15000, detector="bse", spot=5, dwell=2e-6, **c)
    a = clean(fr)
    s = ndi.gaussian_filter(a, 1.5)
    # bottom of the heater loops: last rows that still hold long bright metal
    hot = s > (np.median(s) + np.percentile(s, 99.3)) / 2
    rows = np.flatnonzero(hot[:, 300:760].sum(1) > 60)
    cols = np.flatnonzero(hot[300:560].sum(0) > 130)
    vb, uc = rows.max(), (cols.min() + cols.max()) / 2
    m.say(f"heater: bottom row {vb}, centre column {uc:.0f}")
    place = m.centre_on(uc, vb - 25e-6 / m.px, fr.shape)
    out = []
    for dx in (0.0, -14e-6, 14e-6):
        fr = m.frame("turns", mag=1300, stageX=place["stageX"] + dx, stageY=place["stageY"], dwell=2e-6)
        r = turns(clean(fr))
        out += [q * m.px for q in r]
        m.say("turn spacing [um]", [round(q * m.px * 1e6, 3) for q in r])
    return float(np.median(out))


def turns(a):
    """Spacing [pixel] of the curved lines seen between the heater strips, one value for each gap between strips."""
    s = ndi.gaussian_filter(a, 1.2)
    col = np.median(s[:350], 0)
    metal = col > (np.percentile(col, 10) + np.percentile(col, 97)) / 2
    lab, n = ndi.label(~ndi.binary_dilation(metal, iterations=6))
    res = []
    for k in range(1, n + 1):
        c = np.flatnonzero(lab == k)
        if len(c) < 40 or c[0] == 0 or c[-1] == a.shape[1] - 1:
            continue
        z = s[:, c] - np.median(s[:, c], 0)
        z3 = z[:, ::3].astype(np.float32)
        best = None
        for sl in np.arange(-.8, .81, .04):
            sh = cv2.warpAffine(z3, np.float32([[1, 0, 0], [3 * sl, 1, -sl * len(c) / 2]]), (z3.shape[1], z3.shape[0]),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            P = np.median(sh, 1)
            hp = P - ndi.gaussian_filter1d(P, 25)
            if best is None or hp[20:-20].std() > best[0]:
                best = (hp[20:-20].std(), sl, hp)
        _, sl, hp = best
        hp = ndi.gaussian_filter1d(hp, 1.5)
        pk = [i for i in range(12, len(hp) - 12) if hp[i] == hp[i - 9:i + 10].max() and hp[i] > .4 * np.percentile(hp, 98)]
        if len(pk) < 4:
            continue
        x = np.array([sub(hp, i) for i in pk])
        d = np.diff(x)
        d = d[np.abs(d - np.median(d)) < .15 * np.median(d)]
        if len(d) >= 3:
            res.append(float(d.mean() * np.cos(np.arctan(sl))))
    return res


def cladding(m, t=0.75):
    """Two walls seen at the same tilt: the ratio of their projected heights is the ratio of the heights."""
    im = start(m, "photonic")
    f = m.c["focus"]
    c = at(713, 62)
    fr = m.frame("window", mag=1000, **c)
    a = ndi.gaussian_filter(clean(fr), 1.5)
    P = np.median(a[:, 420:600], 1)
    g = np.gradient(P)
    # flat view: lower edge of the block (a fall below the centre), upper edge of the window (first strong edge)
    vb = 384 + 20 + int((-g[404:560]).argmax())
    vw = 40 + int(np.abs(g[40:230]).argmax())
    H = {}
    for name, v, mag, hmax in (("block", vb, 40000, .7e-6), ("oxide", vw, 10000, 3.2e-6)):
        y, x = c["stageY"] - (v - 383.5) * HFW / 1000 / 1024, c["stageX"]
        for g_, near in ((2500, 140), (10000, 200)):
            fr = m.frame("tilt_" + name, **m.tilted(t, x, y, f, mag=g_))
            r = dark_band(fr, m.px, near, hmax, t)
            m.say(f"{name} at {g_}x: wall from row {r[0]:.1f} to {r[1]:.1f}")
            y -= ((r[0] + r[1]) / 2 - 383.5) * m.px / np.cos(t)
        h0 = (r[1] - r[0]) * m.px / np.sin(t)
        mag = float(np.clip(.127 * .75 * .5 / (h0 * np.sin(t)), 12000, 40000))
        m.set(**m.tilted(t, x + 14e-6, y, f))            # focus beside the place to be measured
        touch_up(m, mag, 5e-6)
        seen = []
        for dx in (0, 6e-6, -6e-6, 3e-6)[:4 if name == "block" else 3]:             # the block is 40 um wide
            fr = m.frame("wall_" + name, stageX=x + dx, mag=mag, dwell=2e-6)
            half = h0 * np.sin(t) / m.px / 2
            r = dark_band(fr, m.px, int(half + 60), hmax, t)
            seen.append((fr, m.px, r[0], (r[1] - r[0]) * m.px / np.sin(t)))
        g = float(np.median([q[3] for q in seen]))
        g = g if abs(g / h0 - 1) < .15 else h0
        res = height([(q[0], q[1], q[2], g) for q in seen], t)
        if res[0][0] < .86:                              # the first guess was off by more than a slice: try others
            for k in (-3, -2, 2, 3):
                z = g + k * 46e-9
                if z > 120e-9:
                    res += [(q[0] + .01 * ((q[1] - z) / 46e-9) ** 2, *q[1:]) for q in height([(q[0], q[1], q[2], z) for q in seen], t)]
            res.sort(reverse=True)
        # second opinion: the slice with two bright rims holds the edge, the one that stays dark holds the foot (walls.ends)
        e = [ends(q[0], q[1], t, q[2], q[2] + q[3] * np.sin(t) / q[1]) for q in seen]
        e = [z[2] for z in e if z and min(z[3][1] - z[3][0], z[4][1] - z[4][0]) > .8 * SLICE * np.tan(t) / m.px]
        if len(e) > len(seen) / 2 and np.std(e) < 20e-9:
            near = min(res, key=lambda q: abs(q[1] - np.median(e)))
            if abs(near[1] - np.median(e)) < 15e-9 and near[0] > res[0][0] - .06:
                res = [near]
                m.say(f"{name}: edge and foot slices give {np.median(e) * 1e9:.0f} nm")
        if name == "block" and len(res) > 1 and res[0][0] - res[1][0] < .035:
            # two readings one slice apart fit equally well: at another tilt the slices cut the wall at other places
            t2 = .6
            m.set(**m.tilted(t2, x, y + g / 2 * (np.tan(t) - np.tan(t2)), f, mag=mag))
            more = []
            for dx in (0, 6e-6, -6e-6):
                fr = m.frame("wall2", stageX=x + dx)
                half = g * np.sin(t2) / m.px / 2
                r = dark_band(fr, m.px, int(half + 60), hmax, t2)
                z = (r[1] - r[0]) * m.px / np.sin(t2)
                more.append((fr, m.px, r[0], z if abs(z / g - 1) < .2 else g))
            other = height(more, t2)
            best = max(((a[0] + b[0] - .1 * abs(a[1] - b[1]) / 20e-9, a, b) for a in res[:4] for b in other[:4]), key=lambda q: q[0])
            m.say("at 0.6 rad", "  ".join(f"{q[1] * 1e9:.1f} (fit {q[0]:.3f})" for q in other[:3]), f"-> {best[1][1] * 1e9:.1f} nm")
            res = [best[1]]
        res = [q for q in res if abs(q[1] - g) < max(.08 * g, 110e-9)] or [(0., g, 0.)]
        if res[0][0] < .6:                               # no reading fits: the two edges as they are seen
            m.say(f"{name}: slices not read, edges used")
            res = [(0., g, 0.)]
        H[name] = res[0][1]
        m.say(f"{name}: edges give {g * 1e9:.0f} nm; slices give", "  ".join(f"{q[1] * 1e9:.1f} (fit {q[0]:.3f}, scatter {q[2] * 1e9:.1f})" for q in res[:3]))
        m.set(tilt=0.0)
    return float(H["oxide"] / H["block"])


SLICE = 62.5e-9      # this microscope draws tilted surfaces in slices of equal depth along the beam: fine horizontal ripple


def ripple_step(fr, px, t, r):
    """Jump of the ripple between the surface above the wall and the surface below it, in periods (0..1), and the part of
    the ripple explained by the fit (0..1). Both surfaces are parallel, so the period is the same."""
    P = np.median(clean(fr)[:, 120:904], 1)
    T0, n, k = SLICE / np.tan(t) / px, len(P), np.arange(len(P))
    D = P - ndi.gaussian_filter1d(P, .7 * T0)
    zones = (k > max(r[0] - 7 * T0, 10)) & (k < r[0] - .7 * T0), (k > r[1] + .8 * T0) & (k < min(r[1] + 8 * T0, n - 12))
    best = (np.inf, 0., 0.)
    if min(z.sum() for z in zones) < 1.5 * T0:
        return 0., 0.
    for T in np.linspace(.97, 1.03, 49) * T0:
        cost, th = 0., []
        for z in zones:
            M = np.c_[np.cos(2 * np.pi * k[z] / T), np.sin(2 * np.pi * k[z] / T)]
            q = np.linalg.lstsq(M, D[z], rcond=None)[0]
            cost += ((D[z] - M @ q) ** 2).sum()
            th.append(np.arctan2(q[1], q[0]))
        if cost < best[0]:
            best = (cost, (th[1] - th[0]) / (2 * np.pi) % 1)
    return best[1], 1 - best[0] / sum((D[z] ** 2).sum() for z in zones)


def ripple_height(seen, t):
    """Height of a low wall. The ripple hides its edges (the single values scatter by 10 %), but along the beam the lower
    surface lies h / cos(t) deeper, so the jump of the ripple gives h up to whole periods of SLICE cos(t) = 46 nm.
    The median of the edges chooses the period: a wrong choice means 10 % of error."""
    edge = np.median([q[0] for q in seen])
    good = [q[1] for q in seen if q[2] > .85]
    if not good:
        return float(edge)
    step = np.angle(np.exp(2j * np.pi * np.array(good)).mean()) / (2 * np.pi)
    d = SLICE * np.cos(t)
    return float((np.round(edge / d - step) + step) * d)


def dark_band(fr, px, near=250, hmax=3.2e-6, t=.75):
    """Upper and lower edge [row] of the dark wall between two brighter levels: the strongest fall within `near` rows of
    the centre and the rise after the darkest line. An average over one ripple period removes the ripple."""
    P = np.median(clean(fr)[:, 120:904], 1)
    n = max(int(round(SLICE / np.tan(t) / px)), 1)
    B = ndi.gaussian_filter1d(ndi.uniform_filter1d(P, n), 1.5)
    g = np.gradient(B)
    g[:8] = g[-8:] = 0
    k0 = max(384 - near, 6)
    i = k0 + int((-g[k0:384 + near]).argmax())
    k = i + 3 + int(B[i + 3:i + 3 + int(hmax * np.sin(t) / px)].argmin())         # the foot: shadow of the corner
    j = k + int(g[k:k + max(10, int(1.5 * n))].argmax())
    return sub(-g, i), sub(g, j)


def pad_side(m):
    """Bond pad: backscattered electrons at 15 kV show the rim of the metal that lies under the passivation."""
    start(m, "asic")
    # the number and the spacing of the pads change from chip to chip: find the top row first
    a = ndi.gaussian_filter(clean(m.frame("row", mag=100, stageX=0.0, stageY=590e-6)), 1.5)
    col = np.median(a[426:450], 0)
    lab, n = ndi.label(col[60:970] > (np.percentile(col, 25) + np.percentile(col, 97)) / 2)
    xs = [60 + np.flatnonzero(lab == k).mean() for k in range(1, n + 1) if 30 < (lab == k).sum() < 100]
    xs.sort(key=lambda u: abs(u - 512))
    S = []
    for u in xs[:3]:
        fr = m.frame("pad", mag=1100, hv=15000, detector="bse", spot=5, dwell=2e-6, contrast=36,
                     stageX=-(u - 511.5) * PX100, stageY=522e-6)
        s = pad_edges(clean(fr))
        if s:
            S += [q * m.px for q in s]
            m.say("pad sides [um]", [round(q * m.px * 1e6, 3) for q in s])
    return float(np.median(S))


def pad_edges(a):
    """Width and height [pixel] between the outermost edges of the pad. The lead at the bottom centre is avoided."""
    s = ndi.gaussian_filter(a, 1.0)
    big = ndi.uniform_filter(s, 61)
    v, u = ndi.center_of_mass(big > (np.percentile(big, 5) + big.max()) / 2)
    v, u = int(v), int(u)
    Pu = np.median(s[v - 120:v + 120], 0)
    Pv = np.median(s[:, u - 230:u - 90], 1)
    out = []
    for P in (Pu, Pv):
        g = np.gradient(ndi.gaussian_filter1d(P, 1.5))
        g[:5] = g[-5:] = 0
        e = []
        for z in (g, -g[::-1]):
            t = .3 * np.sort(z[:len(z) // 2])[-3:].mean()
            base = 6 * 1.4826 * np.median(np.abs(g))
            i = next((i for i in range(6, len(z) // 2) if z[i] > max(t, base) and z[i] == z[i - 5:i + 6].max()), None)
            if i is None:
                return None
            e.append(sub(z, i))
        out.append(len(P) - 1 - e[1] - e[0])
    return out if abs(out[0] / out[1] - 1) < .03 else [out[0]]


SOLVERS = {
    "um-mems-width": ("soimems", lambda m: mems(m)[0]), "um-mems-gap": ("soimems", lambda m: mems(m)[1]),
    "um-mems-pitch": ("soimems", lambda m: mems(m)[2]), "um-tilt-height": ("soimems", mems_height),
    "um-asic-pad": ("asic", pad_side), "um-asic-m1-width": ("asic", lambda m: track_width(m, 1)),
    "um-asic-m2-width": ("asic", lambda m: track_width(m, 2)), "um-asic-m3-width": ("asic", lambda m: track_width(m, 3)),
    "um-asic-m4-width": ("asic", lambda m: track_width(m, 4)), "um-lens-diameter": ("metalens", lens_diameter),
    "um-lens-period": ("metalens", lens_period), "um-lens-pillar-diameter": ("metalens", pillar_diameter),
    "um-pic-grating-pitch": ("photonic", lambda m: grating(m)[0]), "um-pic-grating-duty": ("photonic", lambda m: grating(m)[1]),
    "um-pic-spiral-pitch": ("photonic", spiral_pitch), "um-pic-cladding": ("photonic", cladding),
}
