"""S2 on tin balls (S2-a, S2-b): find the bottom, then go up only as far as the balls need. Classical, no learning.

Acquisition (every frame is a full task frame; the rule looks only at frames it has grabbed):
  1. Bottom: hill climb on the mean focus energy over a lattice of working distances, starting near the nominal
     stub surface. The maximum is the plane that holds most of the detail: the flat carbon substrate.
  2. Fill: one lattice frame below the bottom and two above it (balls sit on the substrate).
  3. Extend upward while blocks of the newest top frame are still getting sharper.
  4. Model (below) gives the top of the tallest ball; grab further lattice frames until the stack reaches it, so
     that every pixel has a frame within the depth of field of its height.

Height model:
  - substrate: one robust plane through the focus heights of textured pixels away from the balls;
  - large balls: textureless discs in the focus energy, radius and centre from the silhouette (ray fit);
  - small and mid-size balls: tin is bright on dark carbon in the frame focused on the substrate. Threshold halfway
    between the two grey levels, centres and radii from the distance transform (touching balls split at its maxima);
  - a ball cut by the image border: circle through the visible arc;
  - every ball is a sphere resting on the substrate: z = R + sqrt(R^2 - r^2) above the plane.
Reported working distance of a pixel = the grabbed frame nearest its height.

Sources: frame rule and sphere model from the team's S2-a seed study (research/s2_seeds: frame_select, height_opt);
the bright-disc detector, the border arcs and step 4 were added here, after the error analysis showed that balls
the texture detector misses carried 70 to 85 % of the remaining squared height error.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

PARAMS = dict(sigma=1.0, window=21, iso_window=25, ds=4, det_ds=4, det="texture", tex_thr=0.2, conf_thr=0.35,
              min_blob_px=12, rim_off=16.0, rim_min=0.3, refine="ray", refine_span=30, nest_frac=1.0, r_bias=-0.5,
              plane_conf=0.5, plane_margin=20,
              bright_thr=0.5, bright_min_r=2.0, bright_r_add=-1.0, arc_min_frac=0.02, arc_res=3.0, arc_min_pts=50, arc_area_tol=10.0,
              F=3, CLIMB=1, DOWN=1, UP=2, TAU=0.01, OPEN=2)


def focus(stack: np.ndarray, sigma: float, window: int):
    """Per-pixel peak frame position (fractional index), best frame, confidence, in-focus texture (max energy).
    stack float32 (N,H,W)."""
    n = len(stack)
    emax = None
    E = np.empty(stack.shape, np.float32)
    for i, f in enumerate(stack):
        bp = cv2.GaussianBlur(f, (0, 0), sigma) - cv2.GaussianBlur(f, (0, 0), 2 * sigma)
        E[i] = cv2.boxFilter(bp * bp, -1, (window, window))
    k = E.argmax(0)
    kc = np.clip(k, 1, n - 2)
    a, b, c = (np.log(np.take_along_axis(E, (kc + d)[None], 0)[0] + 1e-6) for d in (-1, 0, 1))
    den = a - 2 * b + c
    ok = den < -1e-9
    off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1), 0.0)
    pos = (kc + np.clip(off, -1, 1)).astype(np.float32)
    emax = E.max(0)
    conf = (emax / (np.percentile(E, 10, axis=0) + 1e-6)).astype(np.float32)
    del E
    return pos, k, conf, emax


def iso_pos(stack: np.ndarray, window: int):
    """Per-pixel peak frame position from an isotropic focus measure: the smaller eigenvalue of the local gradient
    covariance (Liza's adaptive.py). Under astigmatism each line focus is sharp in one direction only, which a
    band-pass energy takes for focus; the smaller eigenvalue peaks only where the probe is round, at best focus."""
    n = len(stack)
    E = np.empty(stack.shape, np.float32)
    for i, f in enumerate(stack):
        x = cv2.GaussianBlur(f, (0, 0), .8)
        dx, dy = cv2.Sobel(x, -1, 1, 0), cv2.Sobel(x, -1, 0, 1)
        a, b, c = (cv2.blur(v, (window, window)) for v in (dx * dx, dy * dy, dx * dy))
        E[i] = np.maximum(a + b - np.hypot(a - b, 2 * c), 0)
    k = E.argmax(0)
    kc = np.clip(k, 1, n - 2)
    a, b, c = (np.log(np.take_along_axis(E, (kc + d)[None], 0)[0] + 1e-6) for d in (-1, 0, 1))
    den = a - 2 * b + c
    ok = den < -1e-9
    off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1), 0.0)
    del E
    return (kc + np.clip(off, -1, 1)).astype(np.float32)



def _circfit(y, x):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    return cy, cx, np.sqrt(max(c + cx * cx + cy * cy, 0))



def ray_fit(guide, cy, cx, R, span=30, n_ang=90, iters=3):
    """Centre and radius from the silhouette: along n_ang rays, the steepest intensity drop within R +- span;
    a least-squares circle through those edge points, refitted without outliers. Rays leaving the image are skipped."""
    H0, W0 = guide.shape
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    rr = np.arange(max(R - span, 2.0), R + span + 1.0, 1.0)
    ys = cy + np.sin(ang)[:, None] * rr[None]
    xs = cx + np.cos(ang)[:, None] * rr[None]
    inside = (ys >= 0) & (ys <= H0 - 1) & (xs >= 0) & (xs <= W0 - 1)
    ok = inside.all(1)
    if ok.sum() < 12:
        return cy, cx, R
    prof = ndi.map_coordinates(guide, [ys[ok], xs[ok]], order=1)
    prof = ndi.uniform_filter1d(prof, 3, axis=1)
    d = prof[:, 2:] - prof[:, :-2]
    j = d.argmin(1) + 1
    ey, ex = ys[ok][np.arange(len(j)), j], xs[ok][np.arange(len(j)), j]
    keep = np.ones(len(ey), bool)
    for _ in range(iters):
        c = _circfit(ey[keep], ex[keep])
        res = np.abs(np.hypot(ey - c[0], ex - c[1]) - c[2])
        keep = res < max(3.0, 2.5 * 1.4826 * np.median(res[keep]))
        if keep.sum() < 12:
            return cy, cx, R
    return _circfit(ey[keep], ex[keep])


def detect_balls(conf, guide, p):
    """List of (cy, cx, R) in full-res pixels. conf is the map whose low values mark ball interiors: the in-focus
    texture (default, threshold tex_thr) or the focus-contrast ratio (det="ratio", threshold conf_thr). The ratio
    needs frames far out of focus, so it fails on short stacks; tin balls are smooth at any focus, carbon is not."""
    thr = p["tex_thr"] if p.get("det") == "texture" else p["conf_thr"]
    ds = int(p["det_ds"])
    H0, W0 = conf.shape
    hh, ww = H0 // ds, W0 // ds
    c = cv2.resize(conf, (ww, hh), interpolation=cv2.INTER_AREA)
    c = c / np.median(c)
    m = ndi.binary_fill_holes(ndi.binary_opening(c < thr, iterations=1))
    L, _ = ndi.label(m)
    balls = []
    for i, sl in enumerate(ndi.find_objects(L)):
        mm = np.pad(L[sl] == i + 1, 1)
        r = np.sqrt(mm.sum() / np.pi)
        if r * ds < p["min_blob_px"]:
            continue
        bd = mm & ~ndi.binary_erosion(mm)
        yy, xx = np.nonzero(bd)
        yy = yy - 1 + sl[0].start
        xx = xx - 1 + sl[1].start
        inner = (yy > 0) & (xx > 0) & (yy < hh - 1) & (xx < ww - 1)
        if not inner.all():
            if inner.sum() < 8:
                continue
            cy, cx, rr = _circfit(yy[inner] + 0.5, xx[inner] + 0.5)
            rr += 0.5
        else:
            yi, xi = np.nonzero(mm[1:-1, 1:-1])
            cy, cx, rr = yi.mean() + sl[0].start + 0.5, xi.mean() + sl[1].start + 0.5, r
        cy, cx, R = ds * cy - 0.5, ds * cx - 0.5, ds * rr + p["rim_off"]
        if p["refine"] == "ray":
            for _ in range(2):
                cy, cx, R = ray_fit(guide, cy, cx, R, int(p["refine_span"]))
            # rim test on the all-in-focus image: SEM edge brightening just inside the silhouette
        y0, y1 = int(max(cy - R - 20, 0)), int(min(cy + R + 21, H0))
        x0, x1 = int(max(cx - R - 20, 0)), int(min(cx + R + 21, W0))
        if y1 <= y0 or x1 <= x0:
            continue
        gy, gx = np.ogrid[y0:y1, x0:x1]
        rad = np.hypot(gy - cy, gx - cx)
        G = guide[y0:y1, x0:x1]
        rim_m, out_m = (rad >= R - 8) & (rad < R), (rad >= R + 4) & (rad < R + 16)
        if rim_m.sum() < 10 or out_m.sum() < 10:
            continue
        rim, out = G[rim_m].mean(), G[out_m].mean()
        if (rim - out) / max(out, 1.0) < p["rim_min"]:
            continue
        balls.append((cy, cx, R + p["r_bias"]))
    # one ball split into several blobs: keep the largest, drop circles centred inside an accepted one
    keep = []
    for b in sorted(balls, key=lambda b: -b[2]):
        if all(np.hypot(b[0] - a[0], b[1] - a[1]) > a[2] * p["nest_frac"] for a in keep):
            keep.append(b)
    return keep


def sphere_heights(shape, balls, pix_um):
    """Height above the substrate of the union of spheres resting on it; NaN off the balls."""
    z = np.full(shape, np.nan, np.float32)
    for cy, cx, R in balls:
        y0, y1 = int(max(cy - R - 1, 0)), int(min(cy + R + 2, shape[0]))
        x0, x1 = int(max(cx - R - 1, 0)), int(min(cx + R + 2, shape[1]))
        if y1 <= y0 or x1 <= x0:
            continue
        gy, gx = np.ogrid[y0:y1, x0:x1]
        r2 = (gy - cy) ** 2 + (gx - cx) ** 2
        s = np.where(r2 < R * R, (R + np.sqrt(np.maximum(R * R - r2, 0))) * pix_um, np.nan).astype(np.float32)
        z[y0:y1, x0:x1] = np.fmax(z[y0:y1, x0:x1], s)
    return z


def fit_plane(h, w, iters=6):
    """Robust (Tukey IRLS) plane a + b x + c y through h with weights w (both at reduced resolution)."""
    yy, xx = np.nonzero(w > 0)
    hv = h[yy, xx].astype(np.float64)
    w0 = w[yy, xx].astype(np.float64)
    X = np.c_[np.ones_like(hv), xx / h.shape[1] - 0.5, yy / h.shape[0] - 0.5]
    wt = w0.copy()
    for _ in range(iters):
        coef = np.linalg.lstsq(X * np.sqrt(wt)[:, None], hv * np.sqrt(wt), rcond=None)[0]
        res = hv - X @ coef
        s = 1.4826 * np.median(np.abs(res)) + 1e-6
        u = res / (4.685 * s)
        wt = w0 * np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0)
    gy, gx = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    return coef[0] + coef[1] * (gx / h.shape[1] - 0.5) + coef[2] * (gy / h.shape[0] - 0.5)


def _disc_area_inside(cy, cx, R, H, W):
    """Pixels of the disc (cy, cx, R) that lie inside an H x W image."""
    y0, y1 = int(max(cy - R, 0)), int(min(cy + R + 1, H))
    x0, x1 = int(max(cx - R, 0)), int(min(cx + R + 1, W))
    if y1 <= y0 or x1 <= x0:
        return 0
    gy, gx = np.ogrid[y0:y1, x0:x1]
    return int(((gy - cy) ** 2 + (gx - cx) ** 2 < R * R).sum())


def bright_balls(frame, p):
    """Balls as bright discs in one frame: list of (cy, cx, R) in pixels, and the bright mask."""
    g = cv2.GaussianBlur(np.asarray(frame, np.float32), (0, 0), 1.0)
    H, W = g.shape
    t, _ = cv2.threshold(np.clip(g, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = g[g < t], g[g >= t]
    if lo.size == 0 or hi.size == 0:
        return [], np.zeros(g.shape, bool)
    bg, fg = float(np.median(lo)), float(np.median(hi))
    m = ndi.binary_fill_holes(g > bg + p["bright_thr"] * (fg - bg))
    L, n = ndi.label(m)
    balls = []
    arc = np.zeros(n + 1, bool)
    # a large blob cut by the border: the distance transform cannot see its radius, the visible arc can
    for i, sl in enumerate(ndi.find_objects(L), 1):
        touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W
        if not touches:
            continue
        mm = L[sl] == i
        if mm.sum() < p["arc_min_frac"] * H * W:
            continue
        pm = np.pad(mm, 1)
        bd = pm & ~ndi.binary_erosion(pm)
        yy, xx = np.nonzero(bd[1:-1, 1:-1])
        yy, xx = yy + sl[0].start, xx + sl[1].start
        inner = (yy > 0) & (xx > 0) & (yy < H - 1) & (xx < W - 1)
        yy, xx = yy[inner].astype(float), xx[inner].astype(float)
        npts = int(p["arc_min_pts"])
        if len(yy) < npts:
            continue
        keep = np.ones(len(yy), bool)
        for _ in range(6):                                   # small balls touching the arc are outliers
            cy, cx, R = _circfit(yy[keep], xx[keep])
            res = np.abs(np.hypot(yy - cy, xx - cx) - R)
            keep = res < max(2.0, 2.5 * 1.4826 * np.median(res[keep]))
            if keep.sum() < npts:
                break
        # the arc must be a good circle, and the blob must be what that circle leaves inside the image
        inside = np.pi * R * R if R < 1 else float(_disc_area_inside(cy, cx, R, H, W))
        if (keep.sum() >= npts and np.median(res[keep]) < p["arc_res"] and keep.mean() > 0.5
                and abs(mm.sum() - inside) < p["arc_area_tol"] * max(inside, 1.0)):
            balls.append((float(cy), float(cx), float(R + 0.5)))
            arc[i] = True
    dt = cv2.distanceTransform((m & ~arc[L]).astype(np.uint8), cv2.DIST_L2, 5)
    mx = (dt == cv2.dilate(dt, np.ones((5, 5), np.uint8))) & (dt >= p["bright_min_r"])
    ys, xs = np.nonzero(mx)
    r = dt[ys, xs]
    occ = np.zeros(m.shape, np.uint8)
    for i in np.argsort(-r):
        y, x, R = int(ys[i]), int(xs[i]), float(r[i])
        if occ[y, x]:
            continue
        balls.append((float(y), float(x), R + p["bright_r_add"]))
        cv2.circle(occ, (x, y), int(0.7 * R), 1, -1)
    return balls, m


def model(frames, wd_mm, pix_um, **kw):
    """Height map (um, relative to the lowest frame) from a short stack around the substrate.
    Returns dict(height_um, balls, top_um, frame_h): top_um is the highest point of the model, frame_h the focus
    height of every frame given, in the order given."""
    p = {**PARAMS, **kw}
    stack = np.asarray(frames, np.float32)
    wd = np.asarray(wd_mm, float)
    order = np.argsort(wd)
    stack, wd = stack[order], wd[order]
    n = len(wd)
    frame_h = ((wd.max() - wd) * 1e3).astype(np.float32)             # um, falling with index
    _pos, k, conf, emax = focus(stack, float(p["sigma"]), int(p["window"]))
    pos = iso_pos(stack, int(p["iso_window"]))
    h_raw = np.interp(pos, np.arange(n), frame_h).astype(np.float32)
    guide = cv2.GaussianBlur(np.take_along_axis(stack, k[None], 0)[0], (0, 0), 1.5)
    H, W = conf.shape

    big = detect_balls(emax, guide, p)
    on_big = ~np.isnan(sphere_heights(conf.shape, big, pix_um))
    energy = [float(cv2.boxFilter((cv2.GaussianBlur(f, (0, 0), 1) - cv2.GaussianBlur(f, (0, 0), 2)) ** 2, -1, (1, 1)).mean()) for f in stack]
    bright, mask = bright_balls(stack[int(np.argmax(energy))], p)
    del stack
    bright = [b for b in bright if not on_big[int(np.clip(b[0], 0, H - 1)), int(np.clip(b[1], 0, W - 1))]]
    balls = list(big) + bright
    z = sphere_heights(conf.shape, balls, pix_um)
    on = ~np.isnan(z)

    ds = int(p["ds"])
    hh, ww = H // ds, W // ds
    away = ~ndi.binary_dilation(on_big, iterations=int(p["plane_margin"])) & ~mask & ~on
    cn = emax / np.median(emax)
    w = np.where(away & (cn > p["plane_conf"]), 1.0, 0.0).astype(np.float32)
    if w.mean() < 0.01:                                               # hardly any free substrate: use every textured pixel
        w = np.where(~on & (cn > p["plane_conf"]), 1.0, 0.0).astype(np.float32)
    w_ = cv2.resize(w, (ww, hh), interpolation=cv2.INTER_AREA)
    h_ = cv2.resize(h_raw * w, (ww, hh), interpolation=cv2.INTER_AREA) / np.maximum(w_, 1e-6)
    wp = (w_ > 0.99).astype(np.float32)
    if wp.sum() < 50:
        wp = (w_ > 0.5).astype(np.float32)
    if wp.sum() >= 3:
        plane = cv2.resize(fit_plane(h_, wp).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        plane = np.full((H, W), float(np.median(h_raw)), np.float32)
    height = np.where(on, plane + z, plane).astype(np.float32)
    inv = np.empty(n, int)
    inv[order] = np.arange(n)
    return dict(height_um=height, balls=balls, n_big=len(big), top_um=float(height.max()), frame_h=frame_h[inv])


def _block_energy(frame):
    f = np.asarray(frame, np.float32)
    bp = cv2.GaussianBlur(f, (0, 0), 1.0) - cv2.GaussianBlur(f, (0, 0), 2.0)
    return cv2.resize(cv2.boxFilter(bp * bp, -1, (21, 21)), (256, 192), interpolation=cv2.INTER_AREA)


def select(frames, n, start=None, **kw):
    """The frame rule, steps 1 to 3. frames[i] grabs grid point i (index rising = working distance rising = height
    falling); n grid points. Returns the grid indices of the contiguous lattice run around the bottom, and the
    grid index of the bottom."""
    p = {**PARAMS, **kw}
    F = int(p["F"])
    c0 = (n - 1) // 2 if start is None else int(start)
    lattice = list(range(c0 % F, n, F))
    L = len(lattice)
    E, g = {}, {}

    def acq(li):
        if 0 <= li < L and li not in E:
            E[li] = _block_energy(frames[lattice[li]])
            g[li] = float(E[li].mean())
        return li in E

    cs = int(p["CLIMB"])
    s = lattice.index(c0) if c0 in lattice else int(np.argmin([abs(i - c0) for i in lattice]))
    for li in (s - cs, s, s + cs):
        acq(li)
    best = max(g, key=g.get)
    while True:
        moved = False
        for d in (-cs, cs):
            if best + d in g and g[best + d] > g[best]:
                best, moved = best + d, True
            elif best + d not in g and acq(best + d) and g[best + d] > g[best]:
                best, moved = best + d, True
        if not moved:
            break
    for k in range(1, int(p["DOWN"]) + 1):
        acq(best + k)
    for k in range(1, int(p["UP"]) + 1):
        acq(best - k)

    def rising():
        j, mono = best, np.ones(E[best].shape, bool)
        while j - 1 in E:
            mono &= E[j - 1] > E[j]
            j -= 1
        o = int(p["OPEN"])
        return (ndi.binary_opening(mono, np.ones((o, o))).mean() if o > 1 else mono.mean()), j

    while True:
        f, j = rising()
        if f < p["TAU"] or not acq(j - 1):
            break
    lo = hi = best
    while lo - 1 in E:
        lo -= 1
    while hi + 1 in E:
        hi += 1
    return [lattice[li] for li in range(lo, hi + 1)], lattice[best]


def _offset(a, b):
    """(dx, dy) by which the content of b is moved against a: peak of the cross-correlation, to a fraction of a
    pixel by a parabola through the peak. Unlike phase correlation it stays exact when one frame is blurred."""
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    c = np.fft.irfft2(np.conj(fa) * fb, a.shape)
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    H, W = c.shape

    def sub(m, z, p):
        den = m - 2 * z + p
        return 0.5 * (m - p) / den if den < 0 else 0.0
    dx = x + sub(c[y, (x - 1) % W], c[y, x], c[y, (x + 1) % W])
    dy = y + sub(c[(y - 1) % H, x], c[y, x], c[(y + 1) % H, x])
    return (dx - W if dx > W / 2 else dx), (dy - H if dy > H / 2 else dy)


def focus_shift(frames, wd_mm):
    """Image shift with focus, (dx, dy) pixels per mm of working distance. A beam that is not centred in the
    aperture moves the image sideways in proportion to the defocus, so the frames of a stack do not lie exactly on
    top of each other. Cross-correlation between neighbouring frames, median over the pairs."""
    wd = np.asarray(wd_mm, float)
    order = np.argsort(wd)
    small = [cv2.GaussianBlur(cv2.resize(np.asarray(frames[i], np.float32), None, fx=0.5, fy=0.5,
                                         interpolation=cv2.INTER_AREA), (0, 0), 1.5) for i in order]
    rates = []
    for a, b, wa, wb in zip(small[:-1], small[1:], wd[order][:-1], wd[order][1:]):
        if wb > wa:
            dx, dy = _offset(a, b)
            rates.append((2 * dx / (wb - wa), 2 * dy / (wb - wa)))
    return tuple(float(v) for v in np.median(np.array(rates), 0)) if rates else (0.0, 0.0)


def _moved(img, dx, dy, border=cv2.BORDER_REPLICATE, interp=cv2.INTER_LINEAR):
    """img moved by (dx, dy) pixels: what was at (x, y) is at (x + dx, y + dy)."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=interp, borderMode=border)


def run(frames, wd_mm, pix_um, dof_um, start=None, note=None, stig_shift=(0.0, 0.0), **kw):
    """Whole method on a lazily grabbed grid. frames[i] grabs grid point i at wd_mm[i] (rising).
    Registration: the image moves sideways in proportion to the defocus of the field centre (focus_shift) and by
    a fixed amount when the stigmators are changed (stig_shift, pixels, measured by the caller). The specimen sits
    where the image is with the field centre in focus and the stigmators at zero, so the stack is registered to
    its top frame and the height map is then moved to that position.
    Returns dict(height_um, src (grid index reported per pixel), used (grid indices in the model and above),
    n_balls, bottom (grid index), top_um)."""
    p = {**PARAMS, **kw}
    wd = np.asarray(wd_mm, float)
    F = int(p["F"])
    recon, bottom = select(frames, len(wd), start, **kw)
    idx = np.asarray(recon)
    if note:
        note("bottom found, %d frames; building the height model" % len(idx))
    stack = [np.asarray(frames[i]) for i in idx]
    rate = focus_shift(stack, wd[idx])
    ref = float(wd[idx[0]])                                           # register the stack to its top frame
    stack = [_moved(f, -rate[0] * (wd[i] - ref), -rate[1] * (wd[i] - ref)) for f, i in zip(stack, idx)]
    m = model(np.stack(stack), wd[idx], pix_um, **kw)
    del stack
    asked = [int(idx[0])]
    base = float(wd[idx].max())                                       # heights are relative to the lowest frame
    used = list(idx)
    # step 4: the stack has to reach the top of the tallest ball
    extra = 0
    while (base - wd[used[0]]) * 1e3 + dof_um / 2 < m["top_um"] and used[0] - F >= 0:
        used.insert(0, used[0] - F)
        frames[used[0]]
        asked.append(int(used[0]))
        extra += 1
        if note:
            note("tall ball: extra frame %d towards %.1f um" % (extra, m["top_um"]))
    used = np.asarray(used)
    fh = ((base - wd[used]) * 1e3).astype(np.float32)
    height = m["height_um"]
    # the model is in the pixel frame of the top frame of the first stack; move it to where the field centre is
    # in focus (its median height, centre third of the field) and the stigmators are at zero
    H, W = height.shape
    wd_c = base - float(np.median(height[H // 3: 2 * H // 3, W // 3: 2 * W // 3])) * 1e-3
    shift = (rate[0] * (wd_c - ref) - stig_shift[0], rate[1] * (wd_c - ref) - stig_shift[1])
    height = _moved(height, shift[0], shift[1])
    last = wd_c
    src = used[np.abs(height[None] - fh[:, None, None]).argmin(0)]
    m["height_um"] = height
    m["shift_px_per_um"] = [float(rate[0]) * 1e-3, float(rate[1]) * 1e-3]
    return dict(height_um=m["height_um"], src=src, shift_px_per_um=m["shift_px_per_um"], shift_px=[float(v) for v in shift],
                registered_to_wd_mm=float(last if last is not None else ref), used=[int(i) for i in used], n_balls=len(m["balls"]),
                n_big=m["n_big"], bottom=int(bottom), top_um=m["top_um"], extra_frames=extra)


# ------------------------------------------------------------------------------------------- astigmatism
def _tensor(f):
    x = cv2.GaussianBlur(np.asarray(f, np.float32), (0, 0), 1.0)
    dx, dy = cv2.Sobel(x, -1, 1, 0)[::2, ::2], cv2.Sobel(x, -1, 0, 1)[::2, ::2]
    return float((dx * dx).mean()), float((dy * dy).mean()), float((dx * dy).mean())


def _peak(v, h):
    v = np.log(np.maximum(np.asarray(v, float), 1e-9))
    k = min(max(int(np.argmax(v)), 1), len(v) - 2)
    den = v[k - 1] - 2 * v[k] + v[k + 1]
    off = 0.5 * (v[k - 1] - v[k + 1]) / den if den < 0 else 0.0
    return float(np.interp(k + np.clip(off, -1, 1), np.arange(len(h)), h))


def astigmatism(frames, heights_um):
    """Astigmatism of the beam from a focus sweep of one field, as a vector (um) and the height of the round probe.

    An astigmatic beam has two line foci. Through focus, the mean gradient structure tensor of the image leans
    first along one direction and then along the perpendicular one. The specimen's own anisotropy is the same in
    every frame and drops out with the median. The main axis of what is left gives the direction, the two
    directional focus curves along it peak at the two line foci. Vector = separation x (cos 2 phi, sin 2 phi);
    the round probe (the focus to use) lies midway."""
    J = np.array([_tensor(f) for f in frames])
    h = np.asarray(heights_um, float)
    T = np.c_[J[:, 0] - J[:, 1], 2 * J[:, 2]]
    T0 = T - np.median(T, 0)
    _w, V = np.linalg.eigh(T0.T @ T0)
    u = V[:, -1]
    t, s = T0 @ u, J[:, 0] + J[:, 1]
    z1, z2 = _peak((s + t) / 2, h), _peak((s - t) / 2, h)
    return (z1 - z2) * u, 0.5 * (z1 + z2)
