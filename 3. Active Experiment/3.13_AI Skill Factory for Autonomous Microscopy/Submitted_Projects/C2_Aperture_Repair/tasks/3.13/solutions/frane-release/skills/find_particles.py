# SKILL
# Changed after the first AI-written version, by an agent under human direction (17 Dec 2026): cubes above ~35 nm show
# only a broken outline, which is now closed and counted as one particle (hollow); needle size comes from the volume.
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from scipy.spatial import ConvexHull, cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "task": "find_particles", "instrument": "TEM",   # label completed by hand: the scorer files a skill under "task"
    "name": "find_particles_by_size_and_aspect",
    "description": "Centres (nm, stage frame) of all particles within +-3 um of the start "
                   "position whose equivalent diameter and aspect ratio are in the given ranges. "
                   "Needles below about 14 nm equivalent diameter are not reported.",
    "params": {"size_nm": "[min, max] equivalent diameter in nm",
               "aspect": "[min, max] aspect ratio (length / width)"},
    "returns": {"positions_nm": "[[x, y], ...]"},
}

HALF = 3000.0          # nm, half side of the square
SIGN = -1.0            # -1: driving the stage to the returned position centres the particle
DEFOCUS = -4.0e-6      # m, relative to the start focus
ANGLE = -96.26         # deg, repeatable image rotation; checked by two stage moves
WIDTHS = (2, 3, 4, 6, 8, 11, 15)
ASP_CUT = 2.2
BODY_BIAS = 0.8        # nm, outline of compact bodies at this defocus is too large
NEEDLE_VOL = 1.12      # needles: equivalent diameter (by volume) = NEEDLE_VOL * (1.5 w^2 L)^(1/3)
OUTLINE = 0.96         # true / measured size of cubes seen as outlines
NEEDLE_MIN = 15.0      # nm, measured; smaller bars are rims of larger particles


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


def spec(A):
    n = A.shape[0]
    w = np.hanning(n).astype(np.float32)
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


def centre_offset(A, px, ref, pr):
    """Offset (x, y) in nm of the overview against the high-magnification frame."""
    n, N = A.shape[0], ref.shape[0]
    g = pr / px
    off = (n - 1) / 2.0 - (N - 1) / 2.0 * g
    Z = ndi.affine_transform(A, [g, g], [off, off], output_shape=(N, N), order=1)
    Fa = spec(ndi.gaussian_filter(np.clip(ref, -0.1, 0.3), 2.5))
    Fb = spec(ndi.gaussian_filter(np.clip(Z, -0.1, 0.3), 2.5))
    c = sfft.irfft2(Fb * np.conj(Fa), s=(N, N), workers=-1)
    lim = 40
    w = np.roll(c, (lim, lim), (0, 1))[:2 * lim + 1, :2 * lim + 1]
    iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    edge = min(iy, ix) == 0 or max(iy, ix) == 2 * lim
    d = subpixel(c, int(iy - lim), int(ix - lim)) * pr
    peak = float((w.max() - c.mean()) / (c.std() + 1e-12))
    good = (not edge) and peak > 8 and np.hypot(*d) < 30
    return d, peak, good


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
    if c0 < 0.05:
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


def run(microscope, size_nm, aspect):
    T0 = time.time()
    m = microscope
    o = m.optics
    stage = m.specimen.stage
    p0 = stage.position
    X0, Y0 = p0.x * 1e9, p0.y * 1e9
    mag0, int0, def0 = o.magnification.value, o.intensity, o.focusing.tem.defocus
    avail = list(o.magnification.available_values)
    print("params", list(size_nm), list(aspect), "stage0 %.1f %.1f def0 %.2f um" % (X0, Y0, def0 * 1e6))

    def optics(nominal, intensity, defocus):
        o.magnification.value = min(avail, key=lambda q: abs(q.nominal - nominal))
        o.intensity = intensity
        o.focusing.tem.defocus = defocus

    def grab(size, exp):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        return (np.asarray(im.data).astype(np.float32),
                im.metadata.binary_result.pixel_size.x * 1e9)

    moved = False
    frames = []
    try:
        m.detectors.screen.retract()
        # high-magnification frame: defines the centre of the field
        optics(28500, 0.56, def0 - 2.0e-6)
        ref, pr = grab(2048, 2.0)
        print("reference px %.4f med %.0f t %.1f" % (pr, np.median(ref[::4, ::4]), time.time() - T0))
        optics(8300, 0.70, def0 + DEFOCUS)
        raw, px = grab(4096, 5.0)
        print("overview px %.4f med %.0f t %.1f" % (px, np.median(raw[::4, ::4]), time.time() - T0))
        for dx, dy in ((1500, 0), (1500, 1500)):
            moved = True
            stage.absolute_move(StagePosition(x=p0.x + dx * 1e-9, y=p0.y + dy * 1e-9))
            frames.append(grab(2048, 1.0))
    finally:
        try:
            if moved:
                stage.absolute_move(StagePosition(x=p0.x, y=p0.y))
        finally:
            o.focusing.tem.defocus = def0
            o.magnification.value = mag0
            o.intensity = int0
    print("frames done t %.1f" % (time.time() - T0))

    A = absorb(raw)
    n = A.shape[0]

    # shift of the overview centre against the high-magnification frame
    shift = np.zeros(2)
    try:
        d, pk, good = centre_offset(A, px, absorb(ref), pr)
        if good:
            shift = d
        print("centre offset nm %.1f %.1f peak %.1f %s" % (d[0], d[1], pk, "used" if good else "IGNORED"))
    except Exception as e:
        print("centre offset ERR", type(e).__name__, str(e)[:100])

    # axes: direction from two moves, length scale from the pixel size
    F = [spec(A.reshape(n // 2, 2, n // 2, 2).mean((1, 3)))] + [spec(absorb(f[0])) for f in frames]
    pc = frames[0][1]
    s1, k1 = displacement(F[0], F[1], 2048)
    s2, k2 = displacement(F[1], F[2], 2048)
    s1, s2 = s1 * pc, s2 * pc
    h = 1 if s1[0] * s2[1] - s1[1] * s2[0] > 0 else -1
    a1 = np.degrees(np.arctan2(s1[1], s1[0]))
    a2 = np.degrees(np.arctan2(s2[1], s2[0])) - 90.0 * h
    diff = (a1 - a2 + 180) % 360 - 180
    l1, l2 = np.hypot(*s1) / 1500, np.hypot(*s2) / 1500
    ang = a1 - diff / 2
    okc = abs(diff) < 1.0 and 0.5 < l1 < 1.4 and 0.5 < l2 < 1.4 and min(k1, k2) > 12
    if not okc:
        ang, h, how = ANGLE, -1, "FALLBACK"
    elif abs((ang - ANGLE + 180) % 360 - 180) < 0.6:
        # stage errors tilt single moves by some 0.1 deg; the rotation itself is repeatable
        ang, how = ANGLE, "confirmed"
    else:
        how = "measured"
    print("axes x %.3f y %.3f handed %d len %.3f %.3f peak %.0f %.0f used %.3f %s" % (
        a1, a2, h, l1, l2, k1, k2, ang, how))
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    M = np.array([[c, -h * s], [s, h * c]])      # image displacement per stage move
    del F, raw, ref, frames

    P, info = segment(A, px, M)
    print(info, "t %.1f" % (time.time() - T0))
    if not len(P):
        return {"positions_nm": []}

    off = SIGN * ((P[:, :2] - (n - 1) / 2.0) * px - shift) @ M
    raw_deq = 2 * np.sqrt(P[:, 2] / np.pi) * px
    L, w = P[:, 3] * px, P[:, 4] * px
    asp = L / w
    isn = asp >= ASP_CUT
    deq = np.where(isn, NEEDLE_VOL * np.cbrt(1.5 * w * w * L), raw_deq - BODY_BIAS)
    # the population is bimodal (compact bodies 1, needles 3 and more)
    av = np.where(isn, np.maximum(asp, 3.0), 1.0)
    box = (np.abs(off) <= HALF).all(1)

    ed = [0, 8, 10, 15, 20, 30, 40, 60, 80, 120, 1000]
    print("edges", ed)
    print("compact", np.histogram(deq[box & ~isn], ed)[0].tolist())
    print("needles", np.histogram(deq[box & isn], ed)[0].tolist())
    if (box & isn).any():
        print("needle aspect p10 25 50 75 90",
              np.percentile(asp[box & isn], [10, 25, 50, 75, 90]).round(1).tolist(),
              "width", np.percentile(w[box & isn], [10, 50, 90]).round(1).tolist())
    sel = np.nonzero(box & (deq >= size_nm[0]) & (deq <= size_nm[1])
                     & (av >= aspect[0]) & (av <= aspect[1]))[0]

    # remove double detections
    sel = sel[np.argsort(-deq[sel])]
    keep = []
    for i in sel:
        if all(np.hypot(*(off[i] - off[j])) > 0.35 * min(deq[i], deq[j]) for j in keep):
            keep.append(i)
    for i in keep[:: max(1, len(keep) // 5)][:5]:
        print("  off %.0f %.0f deq %.1f L %.0f w %.1f" % (off[i, 0], off[i, 1], deq[i], L[i], w[i]))
    print("selected %d returned %d total %.1f s" % (len(sel), len(keep), time.time() - T0))
    return {"positions_nm": [[float(X0 + off[i, 0]), float(Y0 + off[i, 1])] for i in keep]}
