# SKILL
# Rewritten after the first AI-written version, by an agent under human direction (17 Dec 2026): that version looked for
# spots of one fixed size (right for ~8 nm gold only) and placed the region with unturned image axes. The particle
# outlining is copied from find_particles.py. Later the same day: image angle and handedness are measured in every run.
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from scipy.spatial import ConvexHull, cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType, FixedReadoutArea
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, StagePosition

SKILL = {
    "task": "raster_count", "instrument": "TEM",
    "name": "count_particles_in_region",
    "description": "Counts the particles in a stage region of about 2 x 2 um. Two stage moves measure how the image is "
                   "turned and mirrored against the stage; if the region is not in the start view, a second frame is "
                   "taken near it and registered against the start view. Every particle is then outlined "
                   "(segmentation, not spots of one fixed size), so size and shape may vary.",
    "parameters": {"region_nm": "[x0, y0, x1, y1] in nm, stage read-out frame of the start view"},
}

WIDTHS = (2, 3, 4, 6, 8, 11, 15)
ASP_CUT = 2.2
OUTLINE = 0.96         # true / measured size of cubes seen as outlines
NEEDLE_MIN = 15.0      # nm, measured; smaller bars are rims of larger particles
WEAK = 0.035               # centre contrast of the faintest small particle
STEP = 1500.0              # nm, stage moves that measure the image axes (half-width frames stay inside the start view)
LAST_RESORT = (-96.26, -1)  # angle (deg) and handedness, used only if both measurements fail (reported in the result)
HALF = 1.0e9               # the frame is cropped to the region before it is segmented
DEFOCUS = -4.0e-6          # m, relative to the start focus: particles dark
MAG = 8300                 # 7 um field: holds the region and enough of the start view to register
EDGE = 60.0                # nm kept around the region


def absorb(a):
    n = a.shape[0]
    k = n // 64
    b = np.median(a.reshape(64, k, 64, k).transpose(0, 2, 1, 3).reshape(64, 64, -1), axis=2)
    b = ndi.gaussian_filter(ndi.median_filter(b, 7), 1.5)
    b = np.maximum(b, 0.05 * max(float(np.median(b)), 1.0))
    q = a / ndi.zoom(b, k, order=1, mode="nearest", grid_mode=True)
    q = -np.log(np.clip(q, 0.02, None))
    return (q - np.median(q[::4, ::4])).astype(np.float32)


def mad(a):
    q = a[::3, ::3]
    return 1.4826 * float(np.median(np.abs(q - np.median(q))))


def spec(A, inner=None):
    """Spectrum of a frame with a soft edge; inner: size of the image inside a zero-padded frame."""
    n = A.shape[0]
    w = np.hanning(n if inner is None else inner).astype(np.float32)
    w = np.pad(w, (n - len(w)) // 2)
    B = np.clip(A, -0.2, 0.3)
    return sfft.rfft2((B - B.mean()) * w[:, None] * w[None, :], workers=-1)


def subpixel(c, iy, ix):
    n = c.shape[0]
    v = c[np.ix_([(iy + q) % n for q in (-1, 0, 1)], [(ix + q) % n for q in (-1, 0, 1)])]
    dx = v[1, 0] - 2 * v[1, 1] + v[1, 2]
    dy = v[0, 1] - 2 * v[1, 1] + v[2, 1]
    sx = 0.5 * (v[1, 0] - v[1, 2]) / dx if dx else 0.0
    sy = 0.5 * (v[0, 1] - v[2, 1]) / dy if dy else 0.0
    return (np.array([ix + sx, iy + sy]) + n / 2) % n - n / 2


def displacement(Fa, Fb, n):
    """Displacement (x, y) in pixels of the features from frame a to frame b, and peak height."""
    r = Fb * np.conj(Fa)
    c = sfft.irfft2(r / (np.sqrt(np.abs(r)) + 1e-9), s=(n, n), workers=-1)
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    return subpixel(c, iy, ix), float((c.max() - c.mean()) / (c.std() + 1e-12))


def shape(m):
    """x, y, area, L, w, angle, solidity of a mask (pixels)."""
    y, x = np.nonzero(m)
    n = len(x)
    cx, cy = x.mean(), y.mean()
    dx, dy = x - cx, y - cy
    sxx, syy = (dx * dx).mean() + 1 / 12.0, (dy * dy).mean() + 1 / 12.0
    sxy = (dx * dy).mean()
    th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    h = np.hypot(0.5 * (sxx - syy), sxy)
    l1, l2 = 0.5 * (sxx + syy) + h, max(0.5 * (sxx + syy) - h, 1 / 12.0)
    sol = 1.0
    rows = np.nonzero(m.any(1))[0]
    if len(rows) > 2 and n > 6:
        lo = m[rows].argmax(1)
        hi = m.shape[1] - 1 - m[rows][:, ::-1].argmax(1)
        pts = np.r_[np.c_[lo, rows], np.c_[hi, rows]]
        try:
            hull = ConvexHull(pts)
            v = pts[hull.vertices]
            e = np.abs(np.roll(v, -1, axis=0) - v)
            sol = min(1.0, n / (hull.volume + 0.5 * np.gcd(e[:, 0], e[:, 1]).sum() + 1.0))
        except Exception:
            sol = 1.0
    return cx, cy, float(n), np.sqrt(12 * l1), np.sqrt(12 * l2), th, sol


def fill(m, g, lv):
    """Close the rim and fill holes, but not the empty space enclosed by several particles."""
    c = ndi.binary_closing(m, np.ones((3, 3), bool)) | m
    hol = ndi.binary_fill_holes(c) & ~c
    if hol.any():
        lab, n = ndi.label(hol)
        mean = np.atleast_1d(ndi.mean(g, lab, np.arange(1, n + 1)))
        keep = np.r_[False, mean > -0.3 * lv]
        c = c | keep[lab]
    return c


def needles_in(m):
    """Straight bars in a mask by directional runs. Rows: x, y, L, w, angle."""
    f = 1
    while max(m.shape) / f > 260:
        f += 1
    q = m[::f, ::f]
    H, W = q.shape
    D = int(np.ceil(np.hypot(H, W))) + 8
    t = np.arange(D) - (D - 1) / 2.0
    ang = np.arange(48) * np.pi / 48
    c, s = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    U, V = t[None, None, :], t[None, :, None]
    ix = np.rint((W - 1) / 2.0 + U * c - V * s).astype(np.int32)
    iy = np.rint((H - 1) / 2.0 + U * s + V * c).astype(np.int32)
    ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
    R = q[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)] & ok
    CV = np.concatenate([np.zeros((48, 1, D), np.int32), np.cumsum(R, axis=1, dtype=np.int32)], axis=1)
    CU = np.concatenate([np.zeros((48, D, 1), np.int32), np.cumsum(R, axis=2, dtype=np.int32)], axis=2)
    idx = np.arange(D, dtype=np.int32)
    cand = []
    for w in WIDTHS:
        if w + 6 >= D:
            break
        occ = (CV[:, w:] - CV[:, :-w]) >= 0.8 * w
        last = np.maximum.accumulate(np.where(occ, -1, idx), axis=2)
        run_ = np.where(occ, idx - last, 0)
        end = run_.argmax(2)
        L = np.take_along_axis(run_, end[..., None], 2)[..., 0]
        a, v = np.nonzero(L >= max(2.5 * w, 6))
        sel = (v >= 2) & (v + w + 1 < D)
        a, v = a[sel], v[sel]
        if not len(a):
            continue
        e = end[a, v] + 1
        b = e - L[a, v]
        ln = (e - b).astype(float)
        f1 = (CU[a, v - 2, e] - CU[a, v - 2, b]) / ln
        f2 = (CU[a, v + w + 1, e] - CU[a, v + w + 1, b]) / ln
        g = np.maximum(f1, f2) < 0.4
        for i in np.nonzero(g)[0]:
            cand.append((ln[i] * w * (1 - 0.5 * (f1[i] + f2[i])), a[i], v[i], w, b[i], e[i]))
    cand.sort(key=lambda z: -z[0])
    claimed = np.zeros(q.shape, bool)
    yy, xx = np.mgrid[:H, :W]
    out = []
    for sc, a, v, w, b, e in cand[:400]:
        ca, sa = np.cos(ang[a]), np.sin(ang[a])
        vc = t[v] + (w - 1) / 2.0
        uu = t[b:e]
        px = np.clip(np.rint((W - 1) / 2.0 + uu * ca - vc * sa).astype(int), 0, W - 1)
        py = np.clip(np.rint((H - 1) / 2.0 + uu * sa + vc * ca).astype(int), 0, H - 1)
        if claimed[py, px].mean() > 0.4:
            continue
        band = R[a, v - 2:v + w + 2, b:e].sum(0)
        we = float(np.median(band))
        L = float(e - b)
        uc = 0.5 * (t[b] + t[e - 1])
        x0 = (W - 1) / 2.0 + uc * ca - vc * sa
        y0 = (H - 1) / 2.0 + uc * sa + vc * ca
        du = (xx - x0) * ca + (yy - y0) * sa
        dv = -(xx - x0) * sa + (yy - y0) * ca
        claimed |= (np.abs(du) < L / 2 + 1.5) & (np.abs(dv) < we / 2 + 1.5)
        out.append((x0 * f, y0 * f, L * f, max(we, 1.0) * f, ang[a]))
        if len(out) >= 8:
            break
    return out


def decompose(m, whole):
    """Split a merged outline into bars and compact bodies. Rows: x, y, area, L, w, angle."""
    bars = needles_in(m)
    d = ndi.distance_transform_edt(m)
    ds = ndi.gaussian_filter(d, 0.8)
    pk = peak_local_max(ds, min_distance=2, threshold_abs=1.9, exclude_border=False)
    pk = sorted([(float(d[y, x]), int(y), int(x)) for y, x in pk], reverse=True)
    keep = []
    for r, y, x in pk:
        bad = any(np.hypot(y - b, x - a) < 0.8 * max(r, q) for q, b, a in keep)
        for bx, by, L, w, th in bars:
            if bad:
                break
            du = (x - bx) * np.cos(th) + (y - by) * np.sin(th)
            dv = -(x - bx) * np.sin(th) + (y - by) * np.cos(th)
            bad = abs(du) < L / 2 + 2 and abs(dv) < w / 2 + 2 and r < w / 2 + 1.5
        if not bad:
            keep.append((r, y, x))
    out = [(b[0], b[1], b[2] * b[3], b[2], b[3], b[4]) for b in bars]
    if keep:
        mk = np.zeros(m.shape, np.int32)
        for i, (r, y, x) in enumerate(keep):
            mk[y, x] = i + 1
        ws = watershed(-ds, mk, mask=m)
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
        for i, (r, y, x) in enumerate(keep):
            p = (ws == i + 1) & (np.hypot(yy - y, xx - x) <= 1.35 * r + 0.5)
            if p.sum() < 9:
                continue
            q = shape(p)
            out.append(q[:6])
    if not out or (len(out) == 1 and whole[6] > 0.8):
        return [whole[:6]]
    return out


def flank(G, x, y, L, w, th):
    """Contrast inside a bar and on the less negative of its two sides."""
    c, s = np.cos(th), np.sin(th)
    u = np.linspace(-0.35 * L, 0.35 * L, max(5, int(0.7 * L)))

    def line(v):
        ix = np.clip(np.rint(x + u * c - v * s).astype(int), 0, G.shape[1] - 1)
        iy = np.clip(np.rint(y + u * s + v * c).astype(int), 0, G.shape[0] - 1)
        return float(np.median(G[iy, ix]))

    inside = np.mean([line(v * w) for v in (-0.25, 0.0, 0.25)])
    side = [min(line(g * (w / 2 + o)) for o in (1.2, 2.0, 3.0)) for g in (-1, 1)]
    return inside, max(side)


def small_body_ok(G, x, y, deq):
    """A small particle is strong in the centre and has a darker fringe around most of it."""
    n = G.shape[0]
    iy, ix = int(round(y)), int(round(x))
    if min(iy, ix) < 2 or max(iy, ix) > n - 3:
        return False
    c0 = float(G[iy - 1:iy + 2, ix - 1:ix + 2].mean())
    if c0 < WEAK:
        return False
    a = np.arange(8) * np.pi / 4
    r = 0.5 * deq + np.array([1.0, 2.0, 3.0])
    yy = np.clip(np.rint(y + r[:, None] * np.sin(a)[None, :]).astype(int), 0, n - 1)
    xx = np.clip(np.rint(x + r[:, None] * np.cos(a)[None, :]).astype(int), 0, n - 1)
    return int((G[yy, xx].min(0) < 0.4 * c0).sum()) >= 4


def join(B, px):
    """Join collinear pieces of one needle that is cut by another particle."""
    B = [list(b) for b in B]
    for _ in range(2):
        if len(B) < 2:
            break
        C = np.array(B)
        pairs = []
        for i, j in cKDTree(C[:, :2]).query_pairs(250.0 / px):
            a, b = C[i], C[j]
            v = b[:2] - a[:2]
            dist = float(np.hypot(*v))
            gap = dist - 0.5 * (a[3] + b[3])
            if gap > 25.0 / px or gap < -4 or max(a[4], b[4]) > 1.8 * min(a[4], b[4]):
                continue
            t = np.arctan2(v[1], v[0])
            lim = np.sin(np.radians(9.0))
            if (abs(np.sin(a[5] - b[5])) < lim and abs(np.sin(a[5] - t)) < lim
                    and abs(np.sin(b[5] - t)) < lim):
                pairs.append((gap, i, j, t))
        if not pairs:
            break
        used, new = set(), []
        for gap, i, j, t in sorted(pairs):
            if i in used or j in used:
                continue
            used.update((i, j))
            a, b = C[i], C[j]
            e = np.array([np.cos(t), np.sin(t)])
            lo = a[:2] - e * a[3] / 2
            hi = b[:2] + e * b[3] / 2
            L = float(np.hypot(*(hi - lo)))
            w = (a[3] * a[4] + b[3] * b[4]) / (a[3] + b[3])
            mid = 0.5 * (lo + hi)
            new.append([mid[0], mid[1], L * w, L, w, t])
        B = [b for i, b in enumerate(B) if i not in used] + new
    return B


def hollow(G, lv, px):
    """Thin cubes show only their outline, broken into pieces: close it, take the enclosed square.
    Rows: x, y, area, L, w, angle of the whole cube (pixels)."""
    r = 3
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = G > 0.7 * lv
    c = ndi.binary_dilation(m, yy * yy + xx * xx <= r * r + 1)
    c = ndi.distance_transform_edt(c) > r                # closing
    lab, cnt = ndi.label(~(c | m))
    area = np.bincount(lab.ravel(), minlength=cnt + 1)
    n, out, HOL = G.shape[0], [], ndi.find_objects(lab)
    for i in np.nonzero((area >= (10.0 / px) ** 2) & (area <= (110.0 / px) ** 2))[0]:
        if i == 0:
            continue
        sy, sx = HOL[i - 1]
        p = 12
        if min(sy.start, sx.start) < p or max(sy.stop, sx.stop) > n - p:
            continue
        w = np.s_[sy.start - p:sy.stop + p, sx.start - p:sx.stop + p]
        h = lab[w] == i
        q = shape(h)
        if q[6] < 0.85 or q[3] / q[4] > 1.4:
            continue
        g = G[w]
        d = ndi.distance_transform_edt(~h)
        k = np.rint(d).astype(int)
        prof = ndi.mean(g, k, np.arange(1, 11))          # grey level outwards from the enclosed area
        j = int(np.argmax(prof[:7]))
        low = np.nonzero(prof[j:] < 0)[0]                # bright fringe outside the outline
        if prof[j] < 0.8 * lv or not len(low):
            continue
        t = j + int(low[0])                              # last dark distance
        t = t + (prof[t - 1] / (prof[t - 1] - prof[t]) if t > 0 and prof[t - 1] > prof[t] else 0.0)
        band = (d > 0) & (d <= t + 0.5)
        gy, gx = np.nonzero(band)
        a = (np.arctan2(gy - q[1], gx - q[0]) * 8 / np.pi).astype(int) % 16
        top = ndi.maximum(g[band], a, np.arange(16))
        if (top > lv).mean() < 0.8:
            continue
        s = OUTLINE * (np.sqrt(q[2]) + 2 * t)
        out.append([q[0] + w[1].start, q[1] + w[0].start, s * s, s * np.sqrt(q[3] / q[4]), s / np.sqrt(q[3] / q[4]), q[5]])
    return out


def segment(A, px, M, t_max=70.0):
    t0 = time.time()
    n = A.shape[0]
    G = ndi.gaussian_filter(A, 0.8)
    sd = mad(G)
    lv = max(3.5 * sd, 0.012)
    lab, cnt = ndi.label(G > lv)
    area = np.bincount(lab.ravel(), minlength=cnt + 1)
    peak = np.r_[0.0, np.atleast_1d(ndi.maximum(G, lab, np.arange(1, cnt + 1)))] if cnt else np.zeros(1)
    sl = ndi.find_objects(lab)
    amin = max(7, int(np.pi / 4 * (5.5 / px) ** 2))
    cen = (n - 1) / 2.0
    parts, simple, split = [], 0, 0
    pad = 4
    for i in np.nonzero((area >= amin) & (peak > 1.8 * lv))[0]:
        if i == 0:
            continue
        sy, sx = sl[i - 1]
        if sy.start < pad or sx.start < pad or sy.stop > n - pad or sx.stop > n - pad:
            continue
        mid = np.array([0.5 * (sx.start + sx.stop) - cen, 0.5 * (sy.start + sy.stop) - cen]) * px
        reach = 0.5 * max(sy.stop - sy.start, sx.stop - sx.start) * px
        if np.abs(mid @ M).max() > HALF + reach + 40:
            continue
        w = np.s_[sy.start - pad:sy.stop + pad, sx.start - pad:sx.stop + pad]
        m = fill(lab[w] == i, G[w], lv)
        q = shape(m)
        asp = q[3] / q[4]
        good = (q[6] >= 0.90 and not 1.5 < asp < 2.3) or (asp >= 2.5 and q[6] >= 0.82) \
            or (q[2] < 25 and q[6] > 0.75)
        if good or time.time() - t0 > t_max:
            rows = [q[:6]]
            simple += 1
        else:
            rows = decompose(m, q)
            split += 1
        for r in rows:
            parts.append((r[0] + w[1].start, r[1] + w[0].start) + tuple(r[2:6]))

    # needles must have a negative fringe on both sides; rims of cubes do not
    rnd, bars, dropped, weak = [], [], 0, 0
    for r in parts:
        if r[3] / r[4] < ASP_CUT:
            deq = 2 * np.sqrt(r[2] / np.pi)
            if deq * px < 17.0 and not small_body_ok(G, r[0], r[1], deq):
                weak += 1
                continue
            rnd.append(list(r))
            continue
        ins, side = flank(G, r[0], r[1], r[3], r[4], r[5])
        if side < -0.2 * lv:
            bars.append(list(r))
        else:
            dropped += 1
    nb = len(bars)
    bars = join(bars, px)
    nj = len(bars)
    bars = [b for b in bars if 2 * np.sqrt(b[2] / np.pi) * px >= NEEDLE_MIN]

    # strong compact cores lying on weaker particles
    hi = max(0.08, 8 * sd)
    lab2, c2 = ndi.label(G > hi)
    a2 = np.bincount(lab2.ravel(), minlength=c2 + 1)
    sl2 = ndi.find_objects(lab2)
    tr = cKDTree(np.array(rnd)[:, :2]) if rnd else None
    cores = []
    for i in np.nonzero(a2 >= max(12, np.pi / 4 * (8.0 / px) ** 2))[0]:
        if i == 0 or a2[i] > (80.0 / px) ** 2:
            continue
        sy, sx = sl2[i - 1]
        m = np.pad(lab2[sy, sx] == i, 1)
        q = shape(m)
        if q[3] / q[4] > 1.35 or q[6] < 0.9:
            continue
        x, y = q[0] - 1 + sx.start, q[1] - 1 + sy.start
        deq = 2 * np.sqrt(q[2] / np.pi)
        if tr is not None:
            near = tr.query_ball_point([x, y], max(0.6 * deq, 4.0))
            if any(0.3 < q[2] / rnd[j][2] for j in near):
                continue
        yy, xx = int(round(y)), int(round(x))
        r = int(round(0.5 * deq + 2.5))
        if min(yy, xx) < r or max(yy, xx) >= n - r:
            continue
        ring = np.median([G[yy - r, xx], G[yy + r, xx], G[yy, xx - r], G[yy, xx + r]])
        if ring < 0.35 * hi:
            cores.append([x, y, q[2], q[3], q[4], q[5]])
    # cubes seen as outlines replace the pieces of their outline
    P = np.array(rnd + bars + cores, float).reshape(-1, 6)
    sq = np.array(hollow(G, lv, px), float).reshape(-1, 6)
    if len(sq) and len(P):
        tr = cKDTree(P[:, :2])
        gone = np.zeros(len(P), bool)
        for x, y, ar, L, w, th in sq:
            s = np.sqrt(ar)
            for j in tr.query_ball_point([x, y], 0.75 * s):
                d = P[j, :2] - (x, y)
                u = max(abs(d[0] * np.cos(th) + d[1] * np.sin(th)), abs(-d[0] * np.sin(th) + d[1] * np.cos(th)))
                whole = P[j, 2] > 0.5 * ar
                gone[j] |= whole or (0.25 * s < u < 0.5 * s + 2 and P[j, 2] < 0.5 * ar)
        P = P[~gone]
    P = np.vstack([P, sq])
    info = ("sd %.4f lv %.4f roots %d simple %d split %d round %d (rejected %d) bars %d>%d>%d "
            "rim-dropped %d cores %d outlines %d" % (sd, lv, int((area[1:] >= amin).sum()), simple, split,
                                         len(rnd), weak, nb, nj, len(bars), dropped, len(cores), len(sq)))
    return P, info


def separate(S, deq):
    """One entry per particle: the larger of two outlines that share a centre."""
    keep = []
    if len(S):
        tree, gone = cKDTree(S), np.zeros(len(S), bool)
        for i in np.argsort(-deq):
            if not gone[i]:
                keep.append(i)
                for j in tree.query_ball_point(S[i], 0.35 * deq[i]):
                    gone[j] |= np.hypot(*(S[i] - S[j])) <= 0.35 * min(deq[i], deq[j])
    return np.array(keep, int)


def axes_matrix(angle, hand):
    """Image displacement (x, y) of the features per stage move: matrix from the direction of stage +x and the handedness."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, -hand * s], [s, hand * c]])


def measure_axes(s1, s2, d1, d2, k1, k2):
    """Angle and handedness from the image shifts s1, s2 (nm) of a stage move d1 along x and d2 along y."""
    u1, u2 = s1 * np.sign(d1), s2 * np.sign(d2)
    hand = 1 if u1[0] * u2[1] - u1[1] * u2[0] > 0 else -1
    a1 = np.degrees(np.arctan2(u1[1], u1[0]))
    a2 = np.degrees(np.arctan2(u2[1], u2[0])) - 90.0 * hand
    diff = (a2 - a1 + 180) % 360 - 180
    l1, l2 = np.hypot(*s1) / abs(d1), np.hypot(*s2) / abs(d2)
    good = abs(diff) < 2.0 and 0.3 < l1 < 1.4 and 0.3 < l2 < 1.4 and min(k1, k2) > 12
    return a1 + diff / 2, hand, good, "x %.2f y %.2f deg, length %.2f %.2f, peak %.0f %.0f" % (a1, a2, l1, l2, k1, k2)


def run(microscope, region_nm):
    T0 = time.time()
    m = microscope
    o = m.optics
    stage = m.specimen.stage
    R = [float(v) for v in region_nm]
    cen = np.array([(R[0] + R[2]) / 2, (R[1] + R[3]) / 2])
    half = np.array([abs(R[2] - R[0]) / 2, abs(R[3] - R[1]) / 2])
    old = (o.magnification.value, o.intensity, o.focusing.tem.defocus)
    avail = list(o.magnification.available_values)

    def optics(nominal, intensity):
        o.magnification.value = min(avail, key=lambda q: abs(q.nominal - nominal))
        o.intensity = intensity

    def grab(size, exp):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        return (np.asarray(im.data).astype(np.float32),
                im.metadata.binary_result.pixel_size.x * 1e9)

    def quick():
        """Middle half of the camera at half resolution, short exposure: enough to follow a stage move."""
        q = CameraAcquisitionSettings(CameraType.BM_CETA, 1024, 0.3)
        q.fixed_readout_area = FixedReadoutArea.HALF
        im = m.acquisition.acquire_camera_image_advanced(q)
        return np.asarray(im.data).astype(np.float32), im.metadata.binary_result.pixel_size.x * 1e9

    def pos():
        p = stage.position
        return np.array([p.x, p.y]) * 1e9

    def move(c):
        stage.absolute_move(StagePosition(x=float(c[0]) * 1e-9, y=float(c[1]) * 1e-9))
        time.sleep(0.3)

    try:
        m.detectors.screen.retract()
        o.focusing.tem.defocus = old[2] + DEFOCUS
        s0 = pos()
        optics(MAG, 0.70)
        raw, px = grab(4096, 5.0)
        n = raw.shape[0]
        A = absorb(raw)
        Fa = spec(A.reshape(n // 2, 2, n // 2, 2).mean((1, 3)))
        # image axes: one stage move along x, one along y, both towards the region
        d = np.where(cen >= s0, STEP, -STEP)
        at, seen = s0.copy(), np.zeros(2)
        for turn in range(2):                            # second try: the same two moves back
            shifts, peaks = [], []
            for k in range(2):
                at[k] += d[k]
                move(at)
                b, pb = quick()
                v, peak = displacement(Fa, spec(np.pad(absorb(b), n // 8), n // 4), n // 2)   # lies inside the start view
                shifts.append(v * pb - seen)
                peaks.append(peak)
                seen = v * pb
            angle, hand, good, text = measure_axes(*shifts, *d, *peaks)
            print("axes %s -> angle %.2f handed %d %s t %.1f" % (text, angle, hand, "ok" if good else "REJECTED", time.time() - T0))
            if good:
                break
            d = -d
        source = "measured" if good else "last resort"
        if not good:
            angle, hand = LAST_RESORT
        AXES = axes_matrix(angle, hand)
        field = (n - 1) / 2.0 * px
        need = np.abs(AXES) @ half + EDGE                # half size of the region in the frame
        off = -AXES @ (cen - s0)                         # region centre from the frame centre, image axes, nm
        print("region centre in start view %s of %.0f" % (off.round().tolist(), field))
        if (np.abs(off) + need).max() > field:           # not all of it in view: go there
            move(cen)
            for turn in range(2):
                s1 = pos()
                raw, px = grab(4096, 5.0)
                A = absorb(raw)
                d, peak = displacement(Fa, spec(A.reshape(n // 2, 2, n // 2, 2).mean((1, 3))), n // 2)
                off = d * 2 * px - AXES @ (cen - s0)
                ok = peak > 12 and np.hypot(*off) < 3500
                print("at %s shift %s peak %.1f region centre in frame %s %s t %.1f" % (
                    (s1 - s0).round().tolist(), (d * 2 * px).round().tolist(), peak, off.round().tolist(),
                    "ok" if ok else "REJECTED, stage read-out used", time.time() - T0))
                if not ok:
                    off = -AXES @ (cen - s1)
                    break
                if (np.abs(off) + need).max() <= field:
                    break
                move(s1 - AXES.T @ off)                  # correct once
    finally:
        o.focusing.tem.defocus = old[2]
        o.magnification.value = old[0]
        o.intensity = old[1]
    mid = (n - 1) / 2.0
    c0 = off / px + mid                                  # region centre in the frame, pixels
    size = min(n, 2 * int(np.ceil((np.abs(AXES) @ half).max() / px + EDGE / px)))
    lo = np.clip(np.rint(c0 - size / 2), 0, n - size).astype(int)
    P, info = segment(A[lo[1]:lo[1] + size, lo[0]:lo[0] + size], px, AXES)
    print(info, "t %.1f" % (time.time() - T0))
    count = 0
    if len(P):
        q = -((P[:, :2] + lo - c0) * px) @ AXES            # stage axes, nm from the region centre
        deq = 2 * np.sqrt(P[:, 2] / np.pi) * px
        one = separate(q, deq)
        count = int((np.abs(q[one]) <= half).all(1).sum())
        print("outlines %d particles %d in region %d size p10 50 90" % (len(P), len(one), count),
              np.percentile(deq[one], [10, 50, 90]).round(1).tolist())
    # share of the region that the frame shows
    g = (np.arange(60) + 0.5) / 30 - 1
    gx, gy = np.meshgrid(g * half[0], g * half[1])
    f = -np.c_[gx.ravel(), gy.ravel()] @ AXES.T + off
    cover = max(0.3, float((np.abs(f) < (mid - 4) * px).all(1).mean()))
    print("cover %.3f total %.1f s" % (cover, time.time() - T0))
    return {"count": int(round(count / cover)), "image_axes": source, "angle_deg": float(angle), "handedness": int(hand)}
