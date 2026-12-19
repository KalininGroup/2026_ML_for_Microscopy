"""Shared pieces of the two soimems (SOI MEMS acceleration sensor) solvers: pad-crack and gap-particle.

What the specimen guarantees (the generator ``buildSOI`` of the public simulator page, version 1.15.0):

* Six gold bond pads of side ``pad`` (60 to 80 um) in a column at x = -520 um, z = -250 + 100 i um. A pad crack is a
  slot through the 1 um gold, 15 to 35 um long and 0.5 to 1.5 um wide, along x or z, inside one pad. Only the
  pads' gold is used here; their nominal positions only decide where the survey frames go.
* The sensor (proof mass with release holes, two comb banks, two gold-topped stator backbones) sits in a window
  of the device layer around (cx, cz), |cx|, |cz| <= 60 um. In each bank the moving fingers leave the mass edge
  and the fixed fingers leave the backbone; fingers are horizontal (along x) in the image.

Image conventions: the solvers keep scan rotation, tilt and rotation at zero, so x runs along image columns and z
along image rows; ``Frame.xz`` / ``Frame.uv`` convert.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .. import physics as ph
from ..scope import Frame, Scope, stig_steps

PAD_X = -520.0
PAD_Z = tuple(-250.0 + 100.0 * i for i in range(6))
PAD_CUT_UM = float(__import__("os").environ.get("SEMHUNT_PAD_CUT", "2.5"))   # see find_pads; 0 switches the cut off
WD_SLENDER, SPOT_SLENDER = 0.030, 1.0          # alpha = 0.0011 rad: |A0| = 0.5 blurs by 0.085 um only
Y_MID = 8.0                                     # focus plane for scenes on the device-layer top (thickness 1.5 to 15 um)


def open_square(mask: np.ndarray, k: int) -> np.ndarray:
    """Binary opening with a k x k square (separable min / max filters: fast for large k). k is made odd so that
    the two filters share a centered window and the opening does not shift the mask."""
    k = int(k) | 1
    return ndi.maximum_filter(ndi.minimum_filter(mask, size=k), size=k)


def mag_for_pix(pix_um: float) -> float:
    return ph.DISPLAY_W_M / (pix_um * 1e-6) / ph.IMG_W


def levels(img: np.ndarray, smooth: float = 2.0, gold_may_fill: bool = False) -> tuple[np.ndarray, float, float, float]:
    """Smoothed image, 'gold' level, 'base' level and the threshold half way between them.

    Gold is the brightest material of the specimen; it covers a few percent of a sensor frame and up to half of a
    pad frame."""
    g = ndi.gaussian_filter(img.astype(np.float32), smooth)
    base = float(np.median(g))
    au = float(np.percentile(g, 99.7))
    lo = float(np.percentile(g, 2.0)) if gold_may_fill else base
    if gold_may_fill and au - base < 0.35 * (au - lo):
        # Gold covers more than half of the frame, so the median is the gold itself and nothing is above the
        # threshold: a pad of 96 um or more in the pad-by-pad frames (164 x 123 um), where no pad was then found and
        # a 0.35 um slot that the survey pixel does not show went unseen (local specimens 127036 and 128052, pads
        # and slots outside the generator's ranges). The base is then the median of what is not gold.
        rest = g[g < 0.5 * (au + lo)]
        if rest.size:
            base = float(np.median(rest))
    return g, au, base, 0.5 * (au + base)


def noise_sigma(img: np.ndarray) -> float:
    """Per-pixel noise from horizontal neighbor differences (structure-insensitive)."""
    d = np.diff(img.astype(np.float32), axis=1)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0))


# ---- bond pads and the crack ------------------------------------------------------------------------------------------

def find_pads(f: Frame, size_um: tuple[float, float] = (40.0, 130.0)) -> tuple[list[dict], np.ndarray, float, float]:
    """Gold squares of the pad size in frame ``f``: center (x, z) [um], side, and the interior mask."""
    g, au, base, thr = levels(f.img, gold_may_fill=True)
    mask = ndi.binary_fill_holes(g > thr)
    # The pads sit on a pitch of 100 um (PAD_Z). Pads of 98 um and more leave a gap of under 2 um, which the survey
    # pixel (0.41 um) closes or shows as a dark line the length of a pad: two pads then come out as one piece of
    # gold, not a square, or as a square with the gap inside it, and the gap is the strongest "slot" of the frame
    # (seeds 5114, 5130, 5170 with pads of 99 to 100 um, Dec 16). The gold is cut along the cell boundaries of the
    # layout, 2.5 um either side. A slot lies 8 um or more inside its pad, and pads up to 95 um are not touched.
    if PAD_CUT_UM > 0:
        for zb in (0.5 * (PAD_Z[i] + PAD_Z[i + 1]) for i in range(len(PAD_Z) - 1)):
            vb = float(f.uv(PAD_X, zb)[1])
            v0, v1 = int(np.floor(vb - PAD_CUT_UM / f.pix)), int(np.ceil(vb + PAD_CUT_UM / f.pix)) + 1
            if v1 > 0 and v0 < mask.shape[0]:
                mask[max(0, v0):min(mask.shape[0], v1), :] = False
    k = max(3, int(round(16.0 / f.pix)) | 1)                 # opening removes the 10 um traces
    mask = open_square(mask, k)
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        h, w = (sl[0].stop - sl[0].start) * f.pix, (sl[1].stop - sl[1].start) * f.pix
        touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == f.img.shape[0] or sl[1].stop == f.img.shape[1]
        if not (size_um[0] <= w <= size_um[1] and size_um[0] <= h <= size_um[1]) or abs(w - h) > 0.25 * max(w, h):
            continue
        m = lab[sl] == i
        if m.mean() < 0.85:
            continue
        vv, uu = np.nonzero(m)
        x, z = f.xz(float(uu.mean()) + sl[1].start, float(vv.mean()) + sl[0].start)
        out.append({"x": float(x), "z": float(z), "w": float(w), "h": float(h), "label": i, "touches": bool(touches),
                    "u0": sl[1].start, "u1": sl[1].stop, "v0": sl[0].start, "v1": sl[0].stop})
    return out, lab, au, base


def _line_response(img: np.ndarray, along: int, length_px: int, width_px: float, side_px: float) -> np.ndarray:
    """Mean over a line of ``length_px`` along axis ``along`` (0 = along rows' direction z, 1 = along x) minus the
    mean of the two parallel bands ``side_px`` away. Dark lines give negative values."""
    g = ndi.gaussian_filter(img.astype(np.float32), max(0.5, 0.5 * width_px))
    L = max(3, int(length_px))
    if along == 1:      # line along x: average along columns direction (axis 1)
        a = ndi.uniform_filter1d(g, L, axis=1)
        s = int(round(side_px))
        return a - 0.5 * (np.roll(a, s, axis=0) + np.roll(a, -s, axis=0))
    a = ndi.uniform_filter1d(g, L, axis=0)
    s = int(round(side_px))
    return a - 0.5 * (np.roll(a, s, axis=1) + np.roll(a, -s, axis=1))


def find_crack_in_pads(f: Frame, pads: list[dict], lab: np.ndarray, min_len_um: float = 10.0) -> list[dict]:
    """Dark straight slot (along x or z) inside the gold of a pad. Candidates, most significant first.

    The response is a line average (length ``min_len_um``) minus the parallel side bands; its noise is taken from
    the same response over all pad interiors, so the score is in standard deviations of a crack-free pad."""
    if not pads:
        return []
    Lpx = max(5, int(round(min_len_um / f.pix)))
    wpx = max(1.0, 0.8 / f.pix)
    side = max(2.0, 2.5 / f.pix)
    # crop to the pads plus the filters' support: the statistics and the maxima are taken inside the eroded pads only
    mg = Lpx + int(round(side)) + 12
    H, W = lab.shape
    ca0, ca1 = max(0, min(p["v0"] for p in pads) - mg), min(H, max(p["v1"] for p in pads) + mg)
    cb0, cb1 = max(0, min(p["u0"] for p in pads) - mg), min(W, max(p["u1"] for p in pads) + mg)
    img, lab = f.img[ca0:ca1, cb0:cb1], lab[ca0:ca1, cb0:cb1]
    inner = np.zeros(lab.shape, bool)
    for p in pads:
        inner |= lab == p["label"]
    # keep the whole support of the filter inside the gold: erode by half the line length along it and by the side band
    out = []
    resp = {}
    for along in (1, 0):
        r = _line_response(img, along, Lpx, wpx, side)
        e = (int(round(side)) + 2, Lpx // 2 + 2) if along == 1 else (Lpx // 2 + 2, int(round(side)) + 2)
        ok = ndi.minimum_filter(inner, size=(2 * e[0] + 1, 2 * e[1] + 1))   # odd sizes: centered
        resp[along] = (r, ok)
    vals = np.concatenate([resp[a][0][resp[a][1]] for a in (0, 1)])
    if vals.size < 100:
        return []
    med = float(np.median(vals))
    sd = float(1.4826 * np.median(np.abs(vals - med))) + 1e-6
    for along in (1, 0):
        r, ok = resp[along]
        z = np.where(ok, (r - med) / sd, 0.0)
        for p in pads:
            m = ok & (lab == p["label"])
            if not m.any():
                continue
            zz = np.where(m, z, 0.0)
            k = int(np.argmin(zz))
            v, u = np.unravel_index(k, zz.shape)
            score = float(zz[v, u])
            out.append({"pad": p, "along": "x" if along == 1 else "z", "u": float(u + cb0), "v": float(v + ca0), "score": score})
    out.sort(key=lambda c: c["score"])
    return out


def crack_extent(img: np.ndarray, pix: float, u: float, v: float, along: str, half_len_um: float = 30.0,
                 width_um: float = 3.0, bounds: tuple[float, float, float, float] | None = None,
                 bridge_um: float = 0.0, piece_um: float = 1.5) -> dict | None:
    """Ends and centerline of a dark slot near pixel (u, v). Returns the slot center (u, v) in pixels, its length and
    width [px] and the depth of the trough.

    Across: the trough center of the profile averaged along the slot. Along: the half-depth crossings of the
    trough depth, taken in a band of the slot's width around the centerline.

    ``bridge_um``: a slot interrupted by something bright lying on it (a dust ball as wide as the slot) is seen as
    two dark runs. With ``bridge_um`` > 0 a run of ``piece_um`` or more that follows within ``bridge_um`` is taken
    as part of the slot; ``pieces`` and ``len_main_px`` in the result say what was joined."""
    g = img.astype(np.float32)
    bu0, bu1, bv0, bv1 = bounds if bounds is not None else (0, g.shape[1], 0, g.shape[0])
    if along == "z":              # work on a transposed copy so the slot runs along axis 1
        g = g.T
        u, v = v, u
        bu0, bu1, bv0, bv1 = bv0, bv1, bu0, bu1
    H, W = g.shape
    hl = int(round(half_len_um / pix))
    hw = int(round(width_um / pix)) + 3
    u0, u1 = max(0, int(bu0), int(u) - hl), min(W, int(bu1), int(u) + hl + 1)
    v0, v1 = max(0, int(bv0), int(v) - hw), min(H, int(bv1), int(v) + hw + 1)
    if u1 - u0 < 10 or v1 - v0 < 7:
        return None
    win = g[v0:v1, u0:u1]
    # along-profile of the darkest rows: estimate the trough row first from the whole window
    prof_v = np.median(win, axis=1)
    bg = 0.5 * (np.median(prof_v[:3]) + np.median(prof_v[-3:]))
    # the trough row(s)
    depth_v = bg - ndi.gaussian_filter1d(prof_v, max(0.6, 0.3 / pix))
    vc = int(np.argmax(depth_v))
    sw = max(1, int(round(0.4 / pix)))
    band = win[max(0, vc - sw):vc + sw + 1]
    along_p = ndi.gaussian_filter1d(band.mean(axis=0), max(0.7, 0.3 / pix))
    # gold level along the band ends where there is no slot
    gold = float(np.percentile(along_p, 90))
    low = float(np.min(along_p))
    if gold - low <= 0:
        return None
    half = 0.5 * (gold + low)
    k = int(np.argmin(along_p))
    dark = along_p < half
    # contiguous dark run containing k
    a = k
    while a > 0 and dark[a - 1]:
        a -= 1
    b = k
    while b < len(dark) - 1 and dark[b + 1]:
        b += 1

    def cross(i0, i1):
        y0, y1 = along_p[i0], along_p[i1]
        return i0 + (half - y0) / (y1 - y0) if y1 != y0 else 0.5 * (i0 + i1)

    a_main, b_main = a, b
    pieces = 1
    if bridge_um > 0:
        gap, piece = bridge_um / pix, max(2.0, piece_um / pix)
        while True:                                   # to the right
            j = b + 1
            while j < len(dark) and not dark[j]:
                j += 1
            e = j
            while e < len(dark) - 1 and dark[e + 1]:
                e += 1
            if j < len(dark) and j - b - 1 <= gap and e - j + 1 >= piece:
                b, pieces = e, pieces + 1
            else:
                break
        while True:                                   # to the left
            j = a - 1
            while j >= 0 and not dark[j]:
                j -= 1
            e = j
            while e > 0 and dark[e - 1]:
                e -= 1
            if j >= 0 and a - j - 1 <= gap and j - e + 1 >= piece:
                a, pieces = e, pieces + 1
            else:
                break
    left = cross(a - 1, a) if a > 0 else float(a)
    right = cross(b, b + 1) if b < len(dark) - 1 else float(b)
    open_ends = (a == 0) or (b == len(dark) - 1)
    len_main = right - left
    if pieces > 1:
        lm = cross(a_main - 1, a_main) if a_main > 0 else float(a_main)
        rm = cross(b_main, b_main + 1) if b_main < len(dark) - 1 else float(b_main)
        len_main = rm - lm
        a_in, b_in = a_main, b_main                   # the centerline comes from the main run (nothing lies on it)
    else:
        a_in, b_in = a, b
    # across: trough center from the profile averaged over the inner part of the run
    i0, i1 = int(math.ceil(a_in + 0.15 * (b_in - a_in))), int(math.floor(b_in - 0.15 * (b_in - a_in)))
    if i1 <= i0:
        i0, i1 = a_in, b_in + 1
    cross_p = win[:, i0:i1 + 1].mean(axis=1)
    bgc = 0.5 * (np.median(cross_p[:3]) + np.median(cross_p[-3:]))
    dep = np.clip(bgc - cross_p, 0, None)
    # centroid of the trough around its deepest point (within +- width)
    j = int(np.argmax(ndi.gaussian_filter1d(dep, 0.8)))
    jj = np.arange(max(0, j - hw // 2), min(len(dep), j + hw // 2 + 1))
    wgt = dep[jj]
    vfit = float((jj * wgt).sum() / wgt.sum()) if wgt.sum() > 0 else float(j)
    half_area = float(dep[jj].sum()) / max(bgc - float(np.min(cross_p)), 1e-6)   # equivalent width [px]
    uc = u0 + 0.5 * (left + right)
    vc_abs = v0 + vfit
    res = {"u": uc, "v": vc_abs, "len_px": right - left, "w_px": half_area, "depth": gold - low, "open": open_ends,
           "pieces": pieces, "len_main_px": len_main}
    if along == "z":
        res["u"], res["v"] = vc_abs, uc
    return res


def slot_cross(img: np.ndarray, pix: float, u: float, v: float, along: str, half_len_um: float = 5.0,
               search_um: float = 1.5) -> dict | None:
    """Centerline of a dark slot crossing the frame near pixel (u, v): the trough of the profile across the slot,
    averaged over +- ``half_len_um`` along it. Returns the centerline in pixels (u or v), the trough depth relative
    to the gold on both sides and the equivalent width [px]."""
    g = img.astype(np.float32)
    if along == "z":
        g = g.T
        u, v = v, u
    H, W = g.shape
    hl = max(3, int(round(half_len_um / pix)))
    hs = max(4, int(round(search_um / pix)))
    side = max(6, int(round(2.0 / pix)))
    u0, u1 = max(0, int(u) - hl), min(W, int(u) + hl + 1)
    v0, v1 = max(0, int(v) - hs - side), min(H, int(v) + hs + side + 1)
    if u1 - u0 < 5 or v1 - v0 < 2 * side:
        return None
    p = g[v0:v1, u0:u1].mean(axis=1)
    bg = 0.5 * (float(np.median(p[:side // 2])) + float(np.median(p[-(side // 2):])))
    dep = np.clip(bg - ndi.gaussian_filter1d(p, 0.7), 0, None)
    lo, hi = max(0, int(v) - v0 - hs), min(len(dep), int(v) - v0 + hs + 1)
    if hi - lo < 3:
        return None
    j = lo + int(np.argmax(dep[lo:hi]))
    dmax = float(dep[j])
    if dmax <= 0:
        return None
    # centroid of the part of the trough above a third of its depth, contiguous with the deepest point
    a = j
    while a > 0 and dep[a - 1] > dmax / 3:
        a -= 1
    b = j
    while b < len(dep) - 1 and dep[b + 1] > dmax / 3:
        b += 1
    jj = np.arange(a, b + 1)
    raw = np.clip(bg - p[jj], 0, None)
    c = float((jj * raw).sum() / max(raw.sum(), 1e-6))
    # full width at half depth of the (unsmoothed) trough
    raw_all = bg - p
    half = 0.5 * float(raw_all[j])
    l, r = j, j
    while l > 0 and raw_all[l - 1] > half:
        l -= 1
    while r < len(raw_all) - 1 and raw_all[r + 1] > half:
        r += 1
    fl = l - (raw_all[l] - half) / (raw_all[l] - raw_all[l - 1]) if l > 0 and raw_all[l] != raw_all[l - 1] else float(l)
    fr = r + (raw_all[r] - half) / (raw_all[r] - raw_all[r + 1]) if r < len(raw_all) - 1 and raw_all[r] != raw_all[r + 1] else float(r)
    res = {"c": v0 + c, "depth": dmax, "w_px": float(np.clip(bg - p, 0, None)[a:b + 1].sum()) / dmax, "bg": bg,
           "fwhm_px": float(fr - fl)}
    return res


# ---- the comb sensor --------------------------------------------------------------------------------------------------

def _otsu(vals: np.ndarray, bins: int = 256) -> float:
    h, e = np.histogram(vals, bins=bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    k = int(np.argmax(w0 * w1 * (m0 - m1) ** 2))
    return float(c[k])


def find_sensor(f: Frame) -> dict | None:
    """Comb sensor in an overview frame: the two gold-topped stator backbones and the proof mass between them.

    Returns, per bank (s = -1 left, +1 right): the mass edge x, the backbone x, the finger length L and the
    x-interval in which a gap particle can lie; and the z-interval of the finger array (from the backbone gold)."""
    g, au, base, thr = levels(f.img, smooth=1.5)
    mask = ndi.binary_fill_holes(g > thr)
    k = max(3, int(round(12.0 / f.pix)))
    mask = open_square(mask, k)
    lab, n = ndi.label(mask)
    bars = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        w, h = (sl[1].stop - sl[1].start) * f.pix, (sl[0].stop - sl[0].start) * f.pix
        fill = float((lab[sl] == i).mean())
        if 11.0 <= w <= 26.0 and h >= 60.0 and h >= 3 * w and fill > 0.8:
            uu = np.nonzero((lab[sl] == i).any(axis=0))[0] + sl[1].start
            x0, z0 = f.xz(sl[1].start - 0.5, sl[0].start - 0.5)
            x1, z1 = f.xz(sl[1].stop - 0.5, sl[0].stop - 0.5)
            bars.append({"x": float(f.xz(0.5 * (uu[0] + uu[-1]), 0)[0]), "z0": float(z0), "z1": float(z1), "w": w, "h": h})
    # the pair: similar z-extent, far apart in x
    best, bscore = None, np.inf
    for i in range(len(bars)):
        for j in range(len(bars)):
            a, b = bars[i], bars[j]
            if b["x"] - a["x"] < 120.0:
                continue
            sc_ = abs(a["z0"] - b["z0"]) + abs(a["z1"] - b["z1"])
            if sc_ < bscore:
                best, bscore = (a, b), sc_
    if best is None or bscore > 12.0:
        return None
    bl, br = best
    z0, z1 = 0.5 * (bl["z0"] + br["z0"]), 0.5 * (bl["z1"] + br["z1"])
    # proof mass: the large bright body between the backbones (fingers removed by an opening)
    ua, _ = f.uv(bl["x"] + 14.0, 0)
    ub, _ = f.uv(br["x"] - 14.0, 0)
    _, va = f.uv(0, z0)
    _, vb = f.uv(0, z1)
    ua, ub = int(max(0, ua)), int(min(f.img.shape[1], ub))
    va, vb = int(max(0, va)), int(min(f.img.shape[0], vb))
    if ub - ua < 20 or vb - va < 20:
        return None
    reg = g[va:vb, ua:ub]
    t = _otsu(reg.ravel())
    mm = ndi.binary_fill_holes(reg > t)
    k2 = max(3, int(round(min(14.0, 0.25 * (z1 - z0)) / f.pix)))
    mm = open_square(mm, k2)
    lab2, n2 = ndi.label(mm)
    if n2 == 0:
        return None
    sizes = ndi.sum(mm, lab2, np.arange(1, n2 + 1))
    i = int(np.argmax(sizes)) + 1
    cols = np.nonzero((lab2 == i).sum(axis=0) > 0.5 * (lab2 == i).sum(axis=0).max())[0]
    # sub-pixel edges: half-level crossing of the row-averaged profile at each side of the mass
    rows = np.nonzero((lab2 == i).any(axis=1))[0]
    prof = reg[rows].mean(axis=0)
    inside = float(np.median(prof[cols[0] + 3:cols[-1] - 2])) if cols[-1] - cols[0] > 8 else float(prof[cols].mean())

    def edge(c, step):
        """Half-level crossing walking out of the mass from column c (step -1: left side, +1: right side)."""
        out_lv = float(np.median(prof[max(0, c - 40):max(1, c - 20)] if step < 0 else prof[c + 20:c + 40])) \
            if (c - 20 > 0 if step < 0 else c + 20 < len(prof)) else float(np.min(prof))
        lev = 0.5 * (inside + out_lv)
        j = c
        while 0 < j + step < len(prof) and prof[j + step] > lev:
            j += step
        if not (0 <= j + step < len(prof)):
            return float(j)
        y0, y1 = prof[j], prof[j + step]
        return j + step * ((y0 - lev) / (y0 - y1) if y0 != y1 else 0.5)

    e_l = edge(int(cols[0]) + 2, -1)
    e_r = edge(int(cols[-1]) - 2, +1)
    xl_blob = float(f.xz(ua + e_l, 0)[0])
    xr_blob = float(f.xz(ua + e_r, 0)[0])
    # preferred: the mass edges in the rows just beyond the ends of the backbone gold, where the generator leaves only
    # the mass between the backbones (mass half-height >= n*pitch/2 + 15, gold half-length n*pitch/2 + 8): wide fingers
    # with narrow gaps merge with the mass in the blob above at this pixel size
    band = _mass_edges_in_bands(f, g, bl["x"], br["x"], z0, z1)
    cxm = 0.5 * (bl["x"] + br["x"])                     # the generator centers the mass between the backbones
    if band is not None:
        xl, xr = band
        how = "bands"
    else:
        xl, xr = xl_blob, xr_blob
        how = "blob"
    half = 0.5 * ((cxm - xl) + (xr - cxm))              # symmetric about the backbones' midpoint
    if abs((cxm - xl) - (xr - cxm)) < 6.0:
        xl, xr = cxm - half, cxm + half
    L_l = (xl - bl["x"]) - 18.0
    L_r = (br["x"] - xr) - 18.0
    return {"bb": (bl["x"], br["x"]), "edge": (xl, xr), "L": (L_l, L_r), "z0": z0, "z1": z1, "cz": 0.5 * (z0 + z1),
            "cx": 0.5 * (xl + xr), "bars": len(bars), "pair_mismatch": bscore, "mass_thr": t, "edge_how": how,
            "edge_blob": (xl_blob, xr_blob), "edge_band": band}


def _mass_edges_in_bands(f: Frame, g: np.ndarray, xbl: float, xbr: float, z0: float, z1: float) -> tuple[float, float] | None:
    """Mass edges (x) from the rows 2 to 5 um beyond each end of the backbone gold: walking in from each backbone, the
    first half-level crossing from the dark trench to the bright mass. Both bands must agree within 2 um."""
    H, W = g.shape
    ests = []
    for za, zb in ((z0 - 5.0, z0 - 2.0), (z1 + 2.0, z1 + 5.0)):
        _, va = f.uv(0, za)
        _, vb = f.uv(0, zb)
        va, vb = sorted((va, vb))
        va, vb = int(math.ceil(va)), int(math.floor(vb)) + 1
        if va < 0 or vb > H or vb - va < 2:
            continue
        ua, _ = f.uv(xbl + 14.0, 0)
        ub, _ = f.uv(xbr - 14.0, 0)
        ua, ub = int(max(0, math.ceil(ua))), int(min(W, math.floor(ub)))
        if ub - ua < 40:
            continue
        prof = ndi.gaussian_filter1d(g[va:vb, ua:ub].mean(axis=0), 1.0)
        n = len(prof)
        lo = float(np.percentile(prof, 10))
        hi = float(np.percentile(prof, 90))
        if hi - lo <= 0:
            continue
        lev = 0.5 * (lo + hi)
        res = []
        for start, step in ((0, 1), (n - 1, -1)):
            j = start
            while 0 <= j + step < n and prof[j + step] <= lev:
                j += step
            if not (0 <= j + step < n) or j == start and prof[start] > lev:
                res = None
                break
            y0, y1 = prof[j], prof[j + step]
            res.append(ua + j + step * ((lev - y0) / (y1 - y0) if y1 != y0 else 0.5))
        if res is None:
            continue
        # the bright run must be long (the mass is >= 160 um wide)
        if (res[1] - res[0]) * f.pix < 100.0:
            continue
        ests.append((float(f.xz(res[0], 0)[0]), float(f.xz(res[1], 0)[0])))
    if not ests:
        return None
    if len(ests) == 2 and (abs(ests[0][0] - ests[1][0]) > 2.0 or abs(ests[0][1] - ests[1][1]) > 2.0):
        return None
    return (float(np.mean([e[0] for e in ests])), float(np.mean([e[1] for e in ests])))


# ---- astigmatism: a faster fit than vision.astig_fit (same model), and a stigmate() that uses it ----------------------

def astig_fit_fast(frames: list[np.ndarray], stigs, c_px: float, spot_px: float = 0.0, a_max: float = 1.0,
                   n_modes: int = 2000, k_max: float = 0.45, sel: float = 18.0) -> dict:
    """The probe-transfer-function fit of ``vision.astig_fit`` (identical cost), searched more cheaply: a 0.1 grid,
    a 0.025 grid around its best point, then a parabola through the fine grid's neighbors. About 10x faster."""
    from .. import vision as vi
    n = len(frames)
    h, w = frames[0].shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    P = np.stack([np.abs(np.fft.rfft2((f - f.mean()) * win)) ** 2 for f in frames])
    N = np.array([np.median(p[k > 0.42]) / np.log(2) for p in P])
    band = (k > 0.008) & (k < k_max)
    tot = (P - N[:, None, None]).max(axis=0)
    tot[~band] = 0
    flat = tot.ravel()
    idx = np.argpartition(flat, -n_modes)[-n_modes:]
    idx = idx[flat[idx] > sel * N.max()]
    if len(idx) < 30:
        return {"ok": False, "modes": int(len(idx))}
    kk = 2 * np.pi * k.ravel()[idx]
    D = P.reshape(n, -1)[:, idx] - N[:, None]
    S = np.asarray(stigs, float)
    Nn = N[:, None]

    def cost(a):
        g = c_px * np.hypot(a[0] + S[:, 0], a[1] + S[:, 1])
        g = g * (1 + (g / 48.0) ** 1.5)
        rad = np.hypot(g, spot_px)
        H = vi.disc_otf2(kk[None, :] * rad[:, None])
        S2 = np.maximum((H * D).sum(0) / np.maximum((H * H).sum(0), 1e-12), 0.0)
        for _ in range(2):
            var = Nn * Nn + 2 * S2[None, :] * H * Nn
            S2 = np.maximum((H * D / var).sum(0) / np.maximum((H * H / var).sum(0), 1e-30), 0.0)
        var = Nn * Nn + 2 * S2[None, :] * H * Nn
        return float((((D - S2[None, :] * H) ** 2) / var + np.log(var / (Nn * Nn))).sum() / D.size)

    best = (np.inf, (0.0, 0.0))
    g1 = np.arange(-a_max, a_max + 1e-9, 0.1)
    for ax in g1:
        for ay in g1:
            if ax * ax + ay * ay <= a_max * a_max + 1e-9:
                c = cost((ax, ay))
                if c < best[0]:
                    best = (c, (float(ax), float(ay)))
    for step in (0.025, 0.00625):
        b0 = best[1]
        grid = {}
        for i in (-2, -1, 0, 1, 2) if step == 0.025 else (-1, 0, 1):
            for j in (-2, -1, 0, 1, 2) if step == 0.025 else (-1, 0, 1):
                a = (b0[0] + i * step, b0[1] + j * step)
                grid[(i, j)] = cost(a)
                if grid[(i, j)] < best[0]:
                    best = (grid[(i, j)], a)
    a = np.array(best[1])
    return {"ok": True, "A0": [float(a[0]), float(a[1])], "cost": float(best[0]), "modes": int(len(idx))}


STIG_VERIFY_PX = 2.7       # all three stigmation frames blurred by this much, and fewer than STIG_VERIFY_MODES modes in
STIG_VERIFY_MODES = 600    # the fit: a fourth frame at the estimated setting (see stigmate)
STIG_MODES_MIN = 80        # fits on gold grain use 200 to 2000 modes; 63 came from a server frame at 1 % beam current
T_MIN = 0.5                # gun transmission below this: the source has lost its alignment


def grab(sc: Scope, why: str = "") -> Frame:
    """``sc.grab`` that checks the frame's gun transmission. On the competition server it fell from 1 to 0.0005 in
    the middle of a practice run (an engine wait of 84 s, after which every frame had 1 % of the beam current and
    8 times the noise); when it is below T_MIN the column is re-aligned from read-outs where it stands
    (``sc.prepare``, three writes, nothing else changed) and the frame is taken again."""
    f = sc.grab(why)
    T = f.meta.get("T")
    if T is None or float(T) >= T_MIN:
        return f
    c = dict(sc.t.controls)
    sc.t.trace.decision("soimems", "gun transmission dropped: column re-aligned", T=float(T), why=why)
    sc.prepare(-float(c["stageX"]) * 1e6, -float(c["stageY"]) * 1e6, float(c["mag"]), y=float(getattr(sc, "focus_y", 0.0)),
               detector=str(c.get("detector", "bse")), hv=float(c["hv"]), spot=float(c["spot"]), dwell=float(c["dwell"]),
               contrast=float(c.get("contrast", 22.0)), brightness=float(c.get("brightness", -4.0)), wd=float(c["wd"]),
               res=str(c.get("res", "1024x768")), stig=(float(c.get("stigX", 0.0)), float(c.get("stigY", 0.0))))
    f = sc.grab(why + " (after re-alignment)")
    sc.t.trace.decision("soimems", "after re-alignment", T=f.meta.get("T"))
    return f


def stigmate(sc: Scope, h: float = 0.3, apply: bool = True, why: str = "", dither_px: float = 0.0, verify: bool = True) -> dict:
    """``Scope.stigmate`` with ``astig_fit_fast``: three frames at the present stigmator setting and with X, then Y,
    moved by ``h``. Two writes for the probes, a third for the correction unless ``apply`` is false (then the caller
    adds ``result["set"]`` to its next write).

    ``dither_px``: the stage is moved by this many pixels along both axes with each probe's write (the fit works on
    power spectra and does not see it). The instrument draws an edge that runs along the pixel rows or columns on a
    pixel boundary, so one frame places it within +- half a pixel; frames a third of a pixel apart place their mean
    within a sixth. The stage is NOT moved back: the caller's next move does that.

    ``verify``: when every one of the three frames is blurred by STIG_VERIFY_PX or more according to the estimate
    (the steps happened to lead away from the canceling setting) AND the fit rests on little structure (fewer than
    STIG_VERIFY_MODES modes: gold grain in a backscatter frame gives 120 to 200), one more frame is taken AT the
    estimated setting and all four are fitted. Local page, backscatter frames of gold, 149 runs: with three blurred
    frames the estimate is 0.06 to 0.09 off in the median and up to 0.2 (0.3 in one more run, whose answer view was
    then judged "not sharp" at the right place); with the fourth, 0.03 to 0.04 and 0.09 at most. Frames with much
    structure (secondary-electron frames of the same gold: 800 to 2000 modes) are within 0.08 whatever the blur, and
    a fourth frame does not improve them (60 local runs at 0.6 to 1.0), so they do not get one. Two calls."""
    t = sc.t
    c = t.controls
    s0 = (float(c.get("stigX", 0.0)), float(c.get("stigY", 0.0)))
    hx, hy = stig_steps(s0, h)
    stigs = [s0, (s0[0] + hx, s0[1]), (s0[0], s0[1] + hy)]
    imgs = [grab(sc, why or "astigmatism probe 0")]
    sx0, sy0, step = float(c["stageX"]), float(c["stageY"]), dither_px * imgs[0].pix * 1e-6
    mv = (lambda k: {"stageX": sx0 + k * step, "stageY": sy0 + k * step}) if dither_px else (lambda k: {})
    t.set(why="astigmatism probe 1", stigX=stigs[1][0], stigY=stigs[1][1], **mv(1))
    imgs.append(grab(sc, "astigmatism probe 1"))
    t.set(why="astigmatism probe 2", stigX=stigs[2][0], stigY=stigs[2][1], **mv(2))
    imgs.append(grab(sc, "astigmatism probe 2"))
    c = t.controls
    f0 = imgs[0]
    alpha = ph.alpha_rad(float(c["spot"]), float(c["wd"]))
    c_px = 150.0 * alpha / f0.pix
    spot_px = 0.5 * ph.probe_m(float(c["spot"]), float(c["wd"]), float(c["hv"])) * 1e6 / f0.pix
    r = astig_fit_fast([f.img for f in imgs], stigs, c_px, spot_px)
    r.update(c_px=c_px, stigs=stigs)
    if r.get("ok") and r.get("modes", 0) < STIG_MODES_MIN:
        r["ok"] = False                  # too little structure above the noise to trust the fit (noisy frames)
        r["why_not"] = "few modes"
    if r.get("ok"):
        a = np.clip(np.array(r["A0"]), -1, 1)
        r["set"] = {"stigX": float(-a[0]), "stigY": float(-a[1])}
    else:
        r["set"] = {"stigX": s0[0], "stigY": s0[1]}
    t.trace.decision("stigmate", "astigmatism from three frames (fast fit)", **r)
    for _ in range(2 if STIG_VERIFY_PX > 0 else 0):
        # A fit refused for too few modes is given the same extra frame when its own estimate says why the modes are
        # few: every frame badly blurred (hidden astigmatism near 1: local specimens 48008 and 48016 had 73 and 72
        # modes, estimates within 0.07, and were then measured with no correction at all, 2.4 and 4.1 % off). A frame
        # at the estimated setting is sharp if the estimate is right, and the four-frame fit has its modes; if the
        # frames are merely noisy it is not, and the refusal stands.
        rescue = not r.get("ok") and r.get("why_not") == "few modes" and "A0" in r
        if not ((r.get("ok") and verify) or rescue) or (r.get("ok") and r.get("modes", 0) >= STIG_VERIFY_MODES):
            break
        a = np.clip(np.array(r["A0"]), -1, 1)
        blur = c_px * min(math.hypot(a[0] + q[0], a[1] + q[1]) for q in stigs)      # the sharpest frame so far [px]
        if blur < STIG_VERIFY_PX:
            break
        sv = (float(-a[0]), float(-a[1]))
        t.set(why="every astigmatism frame blurred: one at the estimated setting", stigX=sv[0], stigY=sv[1], **mv(len(stigs)))
        imgs.append(grab(sc, f"astigmatism probe {len(stigs)}"))
        stigs.append(sv)
        r2 = astig_fit_fast([f.img for f in imgs], stigs, c_px, spot_px)
        r2.update(c_px=c_px, stigs=stigs)
        if not r2.get("ok") or r2.get("modes", 0) < STIG_MODES_MIN:
            t.trace.decision("stigmate", "fit with the frame at the estimated setting failed: first estimate kept", **r2)
            break
        a2 = np.clip(np.array(r2["A0"]), -1, 1)
        r2["set"] = {"stigX": float(-a2[0]), "stigY": float(-a2[1])}
        t.trace.decision("stigmate", "astigmatism with a frame at the estimated setting", blur_px=round(float(blur), 2),
                         first=[float(a[0]), float(a[1])], moved=round(float(np.hypot(*(a2 - a))), 3), **r2)
        r = r2
    if apply:
        t.set(why="astigmatism canceled", **r["set"])
    sc.astig = dict(r)
    r["frames"] = imgs
    return r


def subpixel_shift(a: np.ndarray, b: np.ndarray, hp: float = 2.0, max_shift: int = 12) -> tuple[float, float]:
    """Displacement (du, dv) [px] of the scene from frame a to frame b (b(p) ~ a(p - d)), by cross-correlation of the
    band-passed frames, peak refined with a parabola on each axis."""
    def prep(x):
        x = x.astype(np.float64)
        x = ndi.gaussian_filter(x, 0.7) - ndi.gaussian_filter(x, 8.0 * hp)
        h, w = x.shape
        return x * (np.hanning(h)[:, None] * np.hanning(w)[None, :])
    A, B = np.fft.rfft2(prep(a)), np.fft.rfft2(prep(b))
    c = np.fft.irfft2(np.conj(A) * B, s=a.shape)
    c = np.fft.fftshift(c)
    h, w = c.shape
    cy, cx = h // 2, w // 2
    win = c[cy - max_shift:cy + max_shift + 1, cx - max_shift:cx + max_shift + 1]
    j, i = np.unravel_index(int(np.argmax(win)), win.shape)
    j, i = j + cy - max_shift, i + cx - max_shift

    def par(m1, m0, p1):
        den = m1 - 2 * m0 + p1
        return 0.5 * (m1 - p1) / den if den != 0 else 0.0
    du = (i - cx) + par(c[j, i - 1], c[j, i], c[j, i + 1])
    dv = (j - cy) + par(c[j - 1, i], c[j, i], c[j + 1, i])
    return float(du), float(dv)


def slot_outline(f: Frame, x0: float, z0: float, along: str, end_sign: float | None = None, width_um: float = 1.0,
                 search_um: float = 2.5, max_len_um: float = 14.0) -> dict | None:
    """Edge points of a dark slot in gold, in a frame fine enough to show them (pixel 0.02 um): half-level crossings
    between the gold and the slot's floor.

    ``(x0, z0)``: a point on the slot's centerline; with ``end_sign`` (-1 or +1) it is where the slot's end on that
    side is expected, and the end is traced too. Returns specimen coordinates [um]:
    ``lo``, ``hi``: (along, across) of the two long edges, one point for every second pixel along the slot (from the
    end, 0.6 um in from it, when an end is asked for), ``end``: (along, across) of the end, one point per row over the
    inner half of the slot's width, or None."""
    T = along == "z"
    img = f.img.T if T else f.img
    H, W = img.shape
    u0, v0 = (float(q) for q in f.uv(x0, z0))
    a0, c0 = (v0, u0) if T else (u0, v0)
    hs = int(search_um / f.pix)
    C0, C1 = max(0, int(c0) - hs), min(H, int(c0) + hs + 1)
    if C1 - C0 < 2 * hs:
        return None
    hl = int(max_len_um / f.pix)
    if end_sign is None:
        A0, A1 = max(2, int(a0) - hl), min(W - 2, int(a0) + hl + 1)
    elif end_sign < 0:                       # the slot runs from the end toward larger indices
        A0, A1 = max(2, int(a0 + 0.6 / f.pix)), min(W - 2, int(a0) + hl + 1)
    else:
        A0, A1 = max(2, int(a0) - hl), min(W - 2, int(a0 - 0.6 / f.pix) + 1)
    if A1 - A0 < 40:
        return None
    win = ndi.gaussian_filter(img[C0:C1, A0:A1].astype(np.float64), (0.7, 1.5))
    pc = np.median(win, axis=1)
    gold = float(np.percentile(pc, 85))
    j0 = int(np.argmin(ndi.gaussian_filter1d(pc, 2.0)))
    low = float(np.median(win[max(0, j0 - 1): j0 + 2]))
    if gold - low <= 0:
        return None
    half = 0.5 * (gold + low)
    # The edge is not a plain step: the gold is brighter in a rim beside the edge and the floor darker beside the
    # wall. The edge lies where the signal is halfway between those two extremes (measured on the local page: the
    # width at the level between the plain gold and the floor's minimum comes out 0.017 um too small).
    k = max(3, int(0.3 / f.pix))
    dark = np.nonzero(pc < half)[0]
    if len(dark) >= 3:
        e0, e1 = int(dark[0]), int(dark[-1])
        rim = 0.5 * (float(pc[max(0, e0 - k): e0 + 1].max()) + float(pc[e1: e1 + k + 1].max()))
        wall = 0.5 * (float(pc[e0: e0 + k + 1].min()) + float(pc[max(0, e1 - k): e1 + 1].min()))
        if rim > wall:
            half = 0.5 * (rim + wall)
    below = win < half
    lo, hi, aa = [], [], []
    for i in range(0, win.shape[1], 2):
        p = win[:, i]
        if not below[j0, i]:
            continue
        a = j0
        while a > 0 and below[a - 1, i]:
            a -= 1
        b = j0
        while b < len(p) - 1 and below[b + 1, i]:
            b += 1
        if a == 0 or b == len(p) - 1:
            continue
        lo.append(a - 1 + (half - p[a - 1]) / (p[a] - p[a - 1]))
        hi.append(b + (half - p[b]) / (p[b + 1] - p[b]))
        aa.append(i)
    if len(aa) < 20:
        return None
    aa = np.array(aa, float) + A0
    lo, hi = np.array(lo) + C0, np.array(hi) + C0

    def spec(a_idx, c_idx):                  # (along, across) in um
        x, z = f.xz(c_idx, a_idx) if T else f.xz(a_idx, c_idx)
        return (np.asarray(z, float), np.asarray(x, float)) if T else (np.asarray(x, float), np.asarray(z, float))

    out = {"lo": spec(aa, lo), "hi": spec(aa, hi), "end": None, "gold": gold, "floor": low, "c_px": float(np.median(0.5 * (lo + hi))),
           "w_px": float(np.median(hi - lo))}
    if end_sign is not None:
        cm, wpx = out["c_px"], out["w_px"]
        rows = np.arange(int(math.ceil(cm - 0.25 * wpx)), int(math.floor(cm + 0.25 * wpx)) + 1)
        rows = rows[(rows >= 1) & (rows < H - 1)]
        ha = int(1.5 / f.pix)
        B0, B1 = max(2, int(a0) - ha), min(W - 2, int(a0) + ha + 1)
        if len(rows) >= 3 and B1 - B0 > 20:
            seg = ndi.gaussian_filter(img[rows[0] - 1: rows[-1] + 2, B0:B1].astype(np.float64), (1.0, 1.0))[1:-1]
            ea, ec = [], []
            for k, r in enumerate(rows):
                p = seg[k] if end_sign < 0 else seg[k][::-1]       # gold first, then the slot
                dark = p < half
                if dark[0] or not dark.any():
                    continue
                i = int(np.argmax(dark))                           # first sample inside the slot
                if not dark[i: i + int(0.3 / f.pix)].all():
                    continue                                       # a speck, not the slot
                e = i - 1 + (half - p[i - 1]) / (p[i] - p[i - 1])
                ea.append(B0 + e if end_sign < 0 else B1 - 1 - e)
                ec.append(float(r))
            if len(ea) >= 3:
                out["end"] = spec(np.array(ea), np.array(ec))
    return out
