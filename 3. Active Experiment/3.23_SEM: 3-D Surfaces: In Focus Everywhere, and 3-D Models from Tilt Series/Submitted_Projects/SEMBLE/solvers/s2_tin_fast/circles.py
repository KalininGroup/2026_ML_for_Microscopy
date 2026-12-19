"""Tin balls as full spheres on a flat substrate: circles from a sub-pixel contour of a ball map, heights from geometry."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours


def fit_circle(p, c0=None, iters=8):
    """Geometric least-squares circle (cy, cx, r) through points p (N, 2)."""
    if c0 is None:
        A = np.c_[2 * p, np.ones(len(p))]
        b = (p ** 2).sum(1)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        c = sol[:2]; r = np.sqrt(max(sol[2] + c @ c, 1e-6))
    else:
        c, r = np.array(c0[:2], float), float(c0[2])
    for _ in range(iters):
        v = p - c; d = np.hypot(v[:, 0], v[:, 1]) + 1e-12
        res = d - r
        J = np.c_[-v / d[:, None], -np.ones(len(p))]
        try:
            dx = np.linalg.lstsq(J, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        c = c + dx[:2]; r = r + dx[2]
        if np.abs(dx).max() < 1e-4:
            break
    v = p - c; res = np.hypot(v[:, 0], v[:, 1]) - r
    return np.array([c[0], c[1], abs(r)]), float(np.sqrt((res ** 2).mean()))


def pack(m, rmin):
    dt = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    left = m.copy(); out = []
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
    for _ in range(200):
        d = np.where(left, dt, 0)
        k = int(d.argmax()); r = float(d.flat[k])
        if r < rmin:
            break
        cy, cx = divmod(k, m.shape[1])
        out.append([cy, cx, r + 0.5])
        left &= (yy - cy) ** 2 + (xx - cx) ** 2 > (r + 0.5) ** 2
        if left.sum() < np.pi * rmin ** 2:
            break
    return out


def detect(B, thr, rmin=1.2, single_tol=0.35):
    """Circles (cy, cx, r) in pixels where B > thr."""
    mask = B > thr
    lab, n = ndi.label(mask)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab)):
        y0 = max(sl[0].start - 3, 0); x0 = max(sl[1].start - 3, 0)
        y1 = min(sl[0].stop + 3, B.shape[0]); x1 = min(sl[1].stop + 3, B.shape[1])
        L = lab[y0:y1, x0:x1]; m = L == k + 1
        if m.sum() < 3:
            continue
        sub = np.where(m | (L == 0), B[y0:y1, x0:x1], min(thr - 1, B.min()))
        sub = np.where(ndi.binary_dilation(m, iterations=2), sub, min(thr - 1, B.min()))
        cs = [c for c in find_contours(sub, thr) if len(c) >= 4]
        if not cs:
            continue
        # points on the image border are not on a ball rim
        P = np.concatenate(cs)
        H, W = B.shape
        P = P[(P[:, 0] + y0 > 0.5) & (P[:, 0] + y0 < H - 1.5) & (P[:, 1] + x0 > 0.5) & (P[:, 1] + x0 < W - 1.5)]
        if len(P) < 4:
            continue
        circ, res = fit_circle(P)
        area = m.sum()
        if res < single_tol and abs(np.pi * circ[2] ** 2 - area) < 0.25 * area + 4:
            out.append([circ[0] + y0, circ[1] + x0, circ[2]])
            continue
        seeds = np.array(pack(m, rmin), float)
        if len(seeds) == 0:
            continue
        C = seeds.copy()
        for it in range(4):
            dist = np.abs(np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1]) - C[None, :, 2])
            a = dist.argmin(1); ok = dist.min(1) < max(1.5, 0.15 * C[:, 2].mean())
            for j in range(len(C)):
                q = P[(a == j) & ok]
                if len(q) < 6:
                    continue
                ang = np.arctan2(q[:, 0] - C[j, 0], q[:, 1] - C[j, 1])
                span = 2 * np.pi - np.max(np.diff(np.sort(np.r_[ang, ang[0] + 2 * np.pi])))
                if span < 1.0:
                    continue
                cj, rj = fit_circle(q, C[j])
                if rj < 1.0 and cj[2] < 3 * C[j, 2] + 5:
                    C[j] = cj
        # drop circles inside others
        keep = np.ones(len(C), bool)
        for j in range(len(C)):
            for i in range(len(C)):
                if i != j and keep[i] and np.hypot(*(C[i, :2] - C[j, :2])) + C[j, 2] < C[i, 2] + 0.3:
                    keep[j] = False; break
        for c in C[keep]:
            out.append([c[0] + y0, c[1] + x0, c[2]])
    return np.array(out, float).reshape(-1, 3)


def render(C, shape, px_um):
    """Height map (um) of spheres resting on z = 0."""
    h = np.zeros(shape, np.float32)
    H, W = shape
    for cy, cx, r in C:
        y0, y1 = int(max(np.floor(cy - r), 0)), int(min(np.ceil(cy + r) + 1, H))
        x0, x1 = int(max(np.floor(cx - r), 0)), int(min(np.ceil(cx + r) + 1, W))
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        z = np.where(d2 <= r * r, (r + np.sqrt(np.maximum(r * r - d2, 0))) * px_um, 0)
        np.maximum(h[y0:y1, x0:x1], z, out=h[y0:y1, x0:x1])
    return h


def _arcs(c, B, thr, H, W, off, k=6, corner=0.4):
    """Split one closed contour (N, 2, crop coords) into arcs that turn towards the tin side."""
    if np.allclose(c[0], c[-1]):
        c = c[:-1]
    # resample by arc length (marching squares spaces its points unevenly)
    seg = np.hypot(*np.diff(np.r_[c, c[:1]], axis=0).T)
    sl = np.r_[0, np.cumsum(seg)]
    if sl[-1] < 4:
        return [c]
    st = np.arange(0, sl[-1], 0.5)
    cc = np.r_[c, c[:1]]
    c = np.c_[np.interp(st, sl, cc[:, 0]), np.interp(st, sl, cc[:, 1])]
    n = len(c)
    if n < 5:
        return [c]
    # orientation: tin on the left of the walking direction
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    nl = np.c_[-t[:, 1], t[:, 0]]
    nl /= np.hypot(nl[:, 0], nl[:, 1])[:, None] + 1e-9
    q = c + 0.8 * nl
    qi = np.clip(np.round(q).astype(int), 0, np.array(B.shape) - 1)
    left = (B[qi[:, 0], qi[:, 1]] > thr).mean()
    if left < 0.5:
        c = c[::-1]
    ang = np.arctan2(*(np.roll(c, -k, 0) - c).T[::-1].T.T) if False else None
    v1 = c - np.roll(c, k, 0); v2 = np.roll(c, -k, 0) - c
    turn = np.arctan2(v1[:, 1] * v2[:, 0] - v1[:, 0] * v2[:, 1], (v1 * v2).sum(1))   # left turn > 0 in (row, col)?
    # sign convention: decide which sign is the circle side from the majority
    s = np.sign(np.median(turn)) or 1.0
    bad = s * turn < -corner
    g = c + off
    bad |= (g[:, 0] < 0.6) | (g[:, 0] > H - 1.6) | (g[:, 1] < 0.6) | (g[:, 1] > W - 1.6)
    if not bad.any():
        return [c]
    i0 = int(np.argmax(bad))
    c = np.roll(c, -i0, 0); bad = np.roll(bad, -i0)
    out, cur = [], []
    for p, b in zip(c, bad):
        if b:
            if len(cur) >= 4:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) >= 4:
        out.append(np.array(cur))
    return out


def detect2(B, thr, min_pts=5):
    """Circles from the arcs of the contour of B > thr, merged when they belong to one circle."""
    H, W = B.shape
    mask = B > thr
    lab, n = ndi.label(mask)
    out = []
    lo = float(B.min()) - 1
    for k, sl in enumerate(ndi.find_objects(lab)):
        y0 = max(sl[0].start - 3, 0); x0 = max(sl[1].start - 3, 0)
        y1 = min(sl[0].stop + 3, H); x1 = min(sl[1].stop + 3, W)
        L = lab[y0:y1, x0:x1]; m = L == k + 1
        sub = np.where(ndi.binary_dilation(m, iterations=2) & ((L == 0) | m), B[y0:y1, x0:x1], lo)
        sub = np.pad(sub, 1, constant_values=lo)
        arcs = []
        for c in find_contours(sub, thr):
            if len(c) < 4:
                continue
            arcs += _arcs(c - 1, sub[1:-1, 1:-1], thr, H, W, np.array([y0, x0]))
        fits = []
        for a in arcs:
            if len(a) < min_pts:
                continue
            cc, res = fit_circle(a)
            span = len(a) / max(cc[2], 1e-3)              # arc length / r, about the angle
            if res < 0.5 + 0.02 * cc[2] and cc[2] < 2000 and span > 0.5:
                fits.append([cc, a])
        # merge arcs of one circle (largest first)
        fits.sort(key=lambda f: -f[0][2])
        used = [False] * len(fits)
        cand = []
        for i, (ci, ai) in enumerate(fits):
            if used[i]:
                continue
            pts = [ai]; used[i] = True
            for j in range(i + 1, len(fits)):
                if used[j]:
                    continue
                cj = fits[j][0]
                if np.hypot(*(ci[:2] - cj[:2])) < 1.0 + 0.08 * ci[2] and abs(ci[2] - cj[2]) < 1.0 + 0.08 * ci[2]:
                    pts.append(fits[j][1]); used[j] = True
            if len(pts) > 1:
                ci, _ = fit_circle(np.concatenate(pts), ci)
            cand.append(ci)
        # keep circles whose disc lies in the mask; refine each on all rim points near it
        allp = np.concatenate(arcs) if arcs else np.zeros((0, 2))
        mk = np.pad(m, 1)
        good = []
        for ci in sorted(cand, key=lambda c: -c[2]):
            r = ci[2]
            th = np.linspace(0, 2 * np.pi, max(16, int(2 * np.pi * r)), endpoint=False)
            inner = []
            for f in ((0.3, 0.6, 0.85, 0.95) if r > 10 else (0.3, 0.6)):
                inner.append(np.c_[ci[0] + f * r * np.sin(th), ci[1] + f * r * np.cos(th)])
            q = np.concatenate(inner + [ci[None, :2]])
            qi = np.round(q).astype(int) + 1
            ok = (qi[:, 0] >= 0) & (qi[:, 0] < mk.shape[0]) & (qi[:, 1] >= 0) & (qi[:, 1] < mk.shape[1])
            inside = np.zeros(len(q), bool)
            inside[ok] = mk[qi[ok, 0], qi[ok, 1]]
            # outside the crop = outside the image only if the crop touches the image border
            gy, gx = q[:, 0] + y0, q[:, 1] + x0
            outimg = (gy < 0) | (gy > H - 1) | (gx < 0) | (gx > W - 1)
            frac = (inside | outimg).mean()
            if frac < 0.97:
                continue
            # refine on the rim points within 1 px, not inside a circle already kept
            dd = np.abs(np.hypot(allp[:, 0] - ci[0], allp[:, 1] - ci[1]) - r)
            sel = dd < max(1.0, 0.03 * r)
            for g in good:
                sel &= np.hypot(allp[:, 0] - g[0], allp[:, 1] - g[1]) > g[2] - 0.5
            if sel.sum() >= 6:
                c2, res2 = fit_circle(allp[sel], ci)
                if abs(c2[2] - r) < 0.2 * r + 1 and np.hypot(*(c2[:2] - ci[:2])) < 0.2 * r + 1:
                    ci = c2
            good.append(ci)
        for ci in good:
            out.append([ci[0] + y0, ci[1] + x0, ci[2]])
    C = np.array(out, float).reshape(-1, 3)
    return C
