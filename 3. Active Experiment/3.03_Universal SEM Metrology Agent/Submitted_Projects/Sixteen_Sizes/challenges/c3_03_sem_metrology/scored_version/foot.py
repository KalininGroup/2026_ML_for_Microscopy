"""Height of a finger of the comb from tilted images: where its wall ends, and the exact height from the slices.

1. The wall is rough: along a row its brightness varies more than the shot noise. The floor and the finger top are even. The base is the
   row where this texture stops for at least 0.3 um (not the last groove). A wall that ends free has a bright line at its lower edge.
2. This microscope draws surfaces in slices of equal depth D along the beam. On two parallel planes that lie h apart the slice borders are
   shifted by h / sin(t), known up to whole periods D / tan(t): one tilt gives h up to steps of D cos(t) (55 nm at 0.5 rad). Two tilts have
   different steps, and only one height near the two edges fits both."""
import numpy as np
from scipy import ndimage as ndi

from semlib.column import clean
from walls import D, one_edge


def fingers(P, b, px):
    """Of the bright bars b in the profile P of the flat comb keep the fingers: the brightest tops with a bright rim on both sides. The frame
    and patches of floor between shadows are darker or have no rims."""
    if not len(b):
        return b
    top = np.array([np.median(P[int(x) + 4:int(y) - 3]) if y - x > 12 else 0. for x, y in b])
    rim = np.array([min(P[max(int(x) - 4, 0):int(x) + 6].max(), P[int(y) - 5:int(y) + 5].max()) for x, y in b])
    k = (top > .94 * top.max()) & (rim > .75 * rim.max()) & (b[:, 1] - b[:, 0] > 1.2e-6 / px)
    if not k.any():
        return b
    b = b[k]
    W = b[:, 1] - b[:, 0]
    return b[np.abs(W / np.median(W[W < 1.3 * W.min()]) - 1) < .15]


def texture(fr):
    """Variation along each row (2 to 25 pixels) divided by what shot noise alone gives: 1 on an even surface."""
    a = clean(fr)[:, 32:-32].astype(np.float64)
    noise = ((a[:, 1:] - a[:, :-1]) ** 2).mean(1) / 2
    band = lambda z: (lambda q: q - ndi.gaussian_filter1d(q, 25, axis=-1))(ndi.gaussian_filter1d(z, 2., axis=-1))
    unit = np.zeros(801)
    unit[400] = 1
    return (band(a) ** 2).mean(1) / (noise * (band(unit) ** 2).sum() + 1e-12)


def rough_rows(fr, px):
    """(first, last) row of the rough wall that crosses the middle of the image. It ends where the texture stays low for 0.3 um: grooves and single slice
    borders are narrower. Where the slice borders are well apart (fine pixels) the rough third of the rows counts."""
    over, W = (.15, max(3, int(round(.15e-6 / px)) | 1)) if px < 9e-9 else (0., max(3, int(round(.12e-6 / px)) | 1))
    z = ndi.percentile_filter(np.log2(np.maximum(texture(fr), .25)), 50 + 100 * over, W)
    mid, gap, out = len(z) // 2, max(3, int(.3e-6 / px)), []
    level = .45 * np.percentile(z[mid - gap:mid + gap], 75) + .55 * np.percentile(z, 10)
    for sg in (-1, 1):
        r, low = mid, 0
        while 3 < r < len(z) - 4 and low < gap:
            low = low + 1 if z[r] < level else 0
            r += sg
        out.append(r - sg * (low + over * W) if low >= gap else r)         # the percentile reaches over the end
    return out


def wall_end(fr, px, top):
    """Last row of the wall whose upper edge is at row `top`, and "floor" or "free"."""
    P = ndi.gaussian_filter1d(np.median(clean(fr)[:, 64:-64], 1), 1.)
    n, e, s = len(P), rough_rows(fr, px)[1], int(round(top)) + max(3, int(.1e-6 / px))
    w = max(3, int(.15e-6 / px))
    for r in range(s + max(2, int(.2e-6 / px)), min(int(e) + w + 2, n - 4)):
        if P[r] == P[max(r - w, 0):r + w + 1].max() and P[r] > 1.7 * np.percentile(P[s:max(r - w, s + 3)], 90) and P[r] > 1.5 * np.median(P[r + w:r + 3 * w]):
            return float(r + int(np.gradient(-P)[r:r + w + 2].argmax())), "free"
    return float(e), "floor"


def free_end(fr, px, row):
    """Lower edge of a free wall near `row`: for 24 strips of columns the last fall from the bright line to the dark behind it."""
    B = np.array([b.mean(1) for b in np.array_split(clean(fr)[:, 32:-32], 24, axis=1)])
    w = max(4, int(60e-9 / px))
    lo, hi = max(int(row) - w, 2), min(int(row) + w + 1, B.shape[1] - 2)
    out = []
    for b in ndi.gaussian_filter1d(B, .7, axis=1):
        dark, light = np.percentile(b[hi:hi + 2 * w], 50) if hi + 4 < len(b) else b[lo:hi].min(), b[lo:hi].max()
        k = np.flatnonzero(b[lo:hi] > (dark + light) / 2)
        j = lo + int(k[-1])
        out.append(j + (b[j] - (dark + light) / 2) / max(b[j] - b[j + 1], 1e-6) if b[j + 1] < b[j] else j)
    return float(np.median(out))


def wall_top(fr, px, t):
    """Upper edge [row] of the wall that crosses the middle of the image. Going up from the middle the rough wall ends somewhere; above it the finger top
    repeats itself with the period of the slices. The edge is the fall of brightness where this repetition is first broken."""
    P, per = ndi.gaussian_filter1d(np.median(clean(fr)[:, 64:-64], 1), 1.), D / np.tan(t) / px
    s, gap = int(rough_rows(fr, px)[0]), max(3, int(.3e-6 / px))
    if per < 9 or s < 3 * per:                            # slices too fine to follow, or too little of the finger top in the image
        return float(np.median(one_edge(fr, px, s, "top")[0]))
    x = np.arange(len(P))
    a, b = max(4, int(s - 9 * per)), int(max(s - 2 * per, 2.2 * per))
    bins = np.round((x % per) / per * 24).astype(int) % 24                # mean slice of the finger top
    mean = np.array([np.median(P[a:b][bins[a:b] == k]) if (bins[a:b] == k).any() else np.nan for k in range(24)])
    mean = np.where(np.isnan(mean), np.nanmedian(mean), mean)
    d = P - mean[bins]
    off = np.abs(d) > max(5 * 1.4826 * np.median(np.abs(d[a:b])), .25 * np.ptp(mean))
    w = max(3, int(12e-9 / px))
    run = np.flatnonzero(np.convolve(off[b:s + 2 * gap], np.ones(w), "valid") >= w)
    r = b + int(run[0]) if len(run) else s
    k = slice(max(r - 2, 1), r + int(per) + 5)            # a bright rim may come first: the strongest fall within one slice
    return float(k.start + np.gradient(P)[k].argmin())


def look(fr, px, t):
    """One image with the whole wall: dict(top, foot [row], kind, h: height from the two edges [m], s: shift of the slices [m of height] or None)."""
    y = wall_top(fr, px, t)
    e, kind = wall_end(fr, px, y)
    if kind == "free":
        e = free_end(fr, px, e)
        return dict(top=y, foot=e, kind=kind, h=(e - y) * px / np.sin(t), s=None, t=t)
    per, n = D / np.tan(t) / px, len(fr)
    g = np.clip(np.gradient(ndi.gaussian_filter1d(np.median(clean(fr)[:, 64:-64], 1), 1.)), 0, None) ** 2

    def phase(a, b):
        x = np.arange(max(int(a), 4), min(int(b), n - 4))
        if len(x) < 1.8 * per:
            return 0., 0.
        z = (g[x] * np.exp(-2j * np.pi * x / per)).sum() / (g[x].sum() + 1e-12)
        return float(-np.angle(z) * per / 2 / np.pi), abs(z)
    (p1, q1), (p2, q2) = phase(y - 8 * per, y - .8 * per), phase(e + 1.2 * per, e + 9 * per)
    a = min((p2 - e) % per, per) / (np.tan(t) + 1 / np.tan(t))          # the foot lies inside the deepest slice, from the last border on the wall ..
    foot = e + a * np.tan(t)                                            # .. to the first one on the floor
    ok = min(q1, q2) > .5 and per > 4
    return dict(top=y, foot=foot, kind=kind, h=(foot - y) * px / np.sin(t), s=((p2 - p1) % per) * px * np.sin(t) if ok else None, t=t, q=(q1, q2))


def exact(L, h0, reach=400e-9):
    """Height near h0 that fits the slices of all the looks L (two tilts at least): (height, rms misfit [m], misfit of the best height more than
    20 nm away, number of looks that fit), or None."""
    S = [(q["s"], D * np.cos(q["t"])) for q in L if q["s"] is not None]
    if len({round(d * 1e12) for _, d in S}) < 2:
        return None
    H = np.arange(h0 - reach, h0 + reach, .25e-9)
    r = np.abs(np.array([(H - s + d / 2) % d - d / 2 for s, d in S]))
    c = np.sqrt((np.minimum(r, 8e-9) ** 2).mean(0))                       # one wrong look cannot decide
    k = int(np.argmin(c + 1e-9 * ((H - h0) / 300e-9) ** 2))
    return float(H[k]), float(c[k]), float(c[np.abs(H - H[k]) > 20e-9].min()), int((r[:, k] < 3e-9).sum())


def decide(L, say=print):
    """(height, True if sure) from all the looks."""
    H = np.array([q["h"] for q in L])
    near = max((np.abs(H / z - 1) < .05 for z in H), key=sum)                    # the largest group of looks that agree
    h, good = float(np.median(H[near])), near.sum() >= .6 * len(L)
    kinds = [q["kind"] for q, k in zip(L, near) if k]
    say(f"edges: {h * 1e9:.0f} nm, {near.sum()} of {len(L)} looks, {kinds.count('free')} free")
    if kinds.count("free") > len(kinds) / 2:
        return h, bool(good)
    e = exact(L, h)
    if e:
        say(f"slices: {e[0] * 1e9:.1f} nm fits {e[3]} of {len(L)} looks, misfit {e[1] * 1e9:.2f} nm (next best height {e[2] * 1e9:.2f})")
        if e[3] >= .7 * len(L) and e[2] > e[1] + 1.2e-9:
            return e[0], True
    return h, bool(good and h > 6e-6)                     # on a tall wall the two edges are good enough: 100 nm are 1.7 % or less
