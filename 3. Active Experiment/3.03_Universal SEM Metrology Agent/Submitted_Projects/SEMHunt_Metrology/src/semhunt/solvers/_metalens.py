"""Shared image routines for the three metalens tasks (patch-etched, patch-unetched, cone-angle).

What the specimen generator of the public page guarantees (``buildMetalens``):

* a lens disc of radius 150 to 220 um, center within 40 um of the specimen origin, on a glass chip
  (+-500 um); its pillars are drawn by the shader as a height map, so at low magnification the disc is
  a smooth area whose brightness follows the local fill factor (Fresnel zone rings near the center);
* an optional flaw patch, a square of 30 to 50 um, axis-aligned in the generator, centered within
  30 + 0.8 (R - 90) um of the lens center: etched = no pillars (fill 0, darker than the disc),
  unetched = solid film (fill 1, the brightest thing in the disc);
* a 60 um square test lattice to the right of the lens (x = lens x + R + 60..80 um, z = lens z
  -120..+120 um), a cross mark to the left, four corner crosses at +-460 um, dust, maybe a particle.

The routines below do not rely on the generator's ranges beyond the order of magnitude: the lens is
the largest bright disc, the patch the most extreme square inside it, the lattice a bright square
outside it. Squares are fitted with an arbitrary rotation.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar      # imported with the module, not inside a timed step

from ..scope import Frame


# ---- generic helpers -------------------------------------------------------------------------------------------------

def otsu(v: np.ndarray, bins: int = 256) -> float:
    v = v[np.isfinite(v)]
    h, e = np.histogram(v, bins=bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(c[int(np.argmax(between))])


def square_angle(mask: np.ndarray, smooth: float = 1.5) -> float:
    """Orientation (radians, in [-pi/4, pi/4)) of the edges of a square region, from the gradient directions
    of its outline (circular mean of 4 theta, weighted by the gradient magnitude)."""
    g = ndi.gaussian_filter(mask.astype(np.float32), smooth)
    gy, gx = np.gradient(g)
    w = np.hypot(gx, gy)
    th = np.arctan2(gy, gx)
    c = (w * np.cos(4 * th)).sum()
    s = (w * np.sin(4 * th)).sum()
    return float(0.25 * math.atan2(s, c))


# ---- the lens disc ----------------------------------------------------------------------------------------------------

def block2(img: np.ndarray) -> np.ndarray:
    """2 x 2 block average (pixel (i, j) of the result is centered on full-resolution (2i + 0.5, 2j + 0.5))."""
    h, w = img.shape
    a = img[:h // 2 * 2, :w // 2 * 2].astype(np.float32)
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _components(mask: np.ndarray, min_area: float, max_area: float = np.inf):
    """Labeled components of ``mask`` with min_area <= area <= max_area [px]: yields (label image slice, region
    mask with holes filled, slice). One bincount instead of a pass per component."""
    lab, n = ndi.label(mask)
    if n == 0:
        return
    area = np.bincount(lab.ravel(), minlength=n + 1)
    sls = ndi.find_objects(lab)
    for i in np.nonzero((area >= min_area) & (area <= max_area))[0]:
        if i == 0:
            continue
        sl = sls[i - 1]
        yield ndi.binary_fill_holes(lab[sl] == i), sl


def find_lens(f: Frame) -> dict | None:
    """The lens: the largest bright, round region of a low-magnification frame. Returns x, z, r [um]."""
    img = f.img.astype(np.float32)
    sm = ndi.gaussian_filter(img, 2.0)
    b = ndi.gaussian_filter(block2(img), 1.0)             # segmentation at half resolution
    thr = otsu(b)
    mask = ndi.binary_opening(b > thr, iterations=1)
    best = None
    min_area = 0.3 * math.pi * (60.0 / (2 * f.pix)) ** 2   # r_eq >= 60 um; dark zones may leave large gaps
    for reg, sl in _components(mask, min_area):
        area = float(reg.sum())
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        r_eq = math.sqrt(area / math.pi)
        fill = area / (math.pi * (0.5 * max(h, w)) ** 2)
        if 2 * r_eq * f.pix < 60 or fill < 0.75 or max(h, w) / max(1, min(h, w)) > 1.25:
            continue
        if best is None or area > best[0]:
            yy, xx = np.nonzero(reg)
            best = (area, 2 * (xx.mean() + sl[1].start) + 0.5, 2 * (yy.mean() + sl[0].start) + 0.5, 2 * r_eq)
    if best is None:
        return None
    _, u0, v0, r0 = best
    # refine with the half-level outline (dark-glass outside, disc inside); holes (patch) do not matter
    from .. import vision as vi
    # The refinement is taken only if it stays on the region it refines. With a lens whose center zone is darker
    # than the half level, the outline search starts inside that zone, meets its edge first, and the circle through
    # the mixed points lands elsewhere (local seed 3275: 158 px beside the lens with nearly the same radius, which
    # put the test lattice "inside the lens"; the radius test alone let it through).
    fit = vi.disc(sm, u0, v0, r0)
    if fit is not None and abs(fit["r"] - r0) < 0.1 * r0 and math.hypot(fit["u"] - u0, fit["v"] - v0) < 0.1 * r0:
        u0, v0, r0 = fit["u"], fit["v"], fit["r"]
    x, z = f.xz(u0, v0)
    return {"x": float(x), "z": float(z), "r": float(r0 * f.pix), "u": float(u0), "v": float(v0), "r_px": float(r0)}


# ---- the patch --------------------------------------------------------------------------------------------------------

def radial_residual(f: Frame, lens: dict, smooth_um: float = 1.0, step_px: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Frame minus the lens's radial brightness profile (median in rings about the lens center).

    The disc's brightness at low magnification follows the fill factor, which depends on the distance from
    the lens center only (Fresnel zones, darker center); the patch covers a small part of each ring, so the
    ring median ignores it. Returns (residual image, radius map [px]); outside the disc the residual is 0.
    """
    img = f.img.astype(np.float32)
    s = max(0.7, smooth_um / f.pix)
    sm = ndi.gaussian_filter(img, s)
    h, w = img.shape
    u0, v0 = f.uv(lens["x"], lens["z"])
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(xx - u0, yy - v0)
    r_px = lens["r"] / f.pix
    inside = rr < 0.97 * r_px
    idx = np.floor(rr / step_px).astype(np.int64)
    nb = int(idx[inside].max()) + 1 if inside.any() else 1
    vals, bins = sm[inside], idx[inside]
    order = np.lexsort((vals, bins))                 # by ring, then by value: ring medians without a loop
    vb = vals[order]
    starts = np.searchsorted(bins[order], np.arange(nb + 1))
    cnt = np.diff(starts)
    lo = starts[:-1] + np.maximum(cnt - 1, 0) // 2
    hi = starts[:-1] + cnt // 2
    prof = np.full(nb, np.nan, np.float32)
    okc = cnt >= 5
    prof[okc] = 0.5 * (vb[np.minimum(lo[okc], len(vb) - 1)] + vb[np.minimum(hi[okc], len(vb) - 1)])
    ok = np.isfinite(prof)
    if ok.sum() < 3:
        return np.zeros_like(sm), rr
    prof = np.interp(np.arange(nb), np.nonzero(ok)[0], prof[ok]).astype(np.float32)
    res = np.zeros_like(sm)
    res[inside] = sm[inside] - prof[bins]
    return res, rr


def find_patch(f: Frame, lens: dict, dark: bool, side_um=(12.0, 90.0)) -> list[dict]:
    """Square regions inside the lens that are darker (etched) or brighter (unetched) than the disc around them.

    Returns candidates, best first: x, z [um], side [um], angle [rad], contrast (in noise units), squareness.
    """
    res, rr = radial_residual(f, lens)
    r_px = lens["r"] / f.pix
    inside = rr < 0.94 * r_px
    vals = res[inside]
    if vals.size < 1000:
        return []
    mad = float(1.4826 * np.median(np.abs(vals - np.median(vals)))) + 1e-6
    ext = float(np.percentile(vals, 0.05 if dark else 99.95))
    thr = 0.5 * ext
    if abs(ext) < 6 * mad:
        thr = (-3 if dark else 3) * mad
    mask = ((res < thr) if dark else (res > thr)) & inside
    mask = ndi.binary_opening(mask, iterations=2)
    out = []
    for reg, sl in _components(mask, 0.5 * (side_um[0] / f.pix) ** 2, 1.5 * (side_um[1] / f.pix) ** 2):
        area = float(reg.sum())
        side = math.sqrt(area) * f.pix
        if not (side_um[0] <= side <= side_um[1]):
            continue
        ry, rx = np.nonzero(reg)
        cu, cv = rx.mean() + sl[1].start, ry.mean() + sl[0].start
        ang = square_angle(np.pad(reg, 3))
        # squareness: fraction of the region inside the square of the same area, center and angle
        ca, sa = math.cos(ang), math.sin(ang)
        du, dv = rx + sl[1].start - cu, ry + sl[0].start - cv
        a = np.abs(du * ca + dv * sa)
        b = np.abs(-du * sa + dv * ca)
        half = 0.5 * math.sqrt(area)
        sq = float(np.mean((a <= half + 1) & (b <= half + 1)))
        level = float(np.median(res[sl][reg]))
        x, z = f.xz(cu, cv)
        out.append({"x": float(x), "z": float(z), "side": side, "angle": ang, "squareness": sq,
                    "contrast": abs(level) / mad, "level": level, "u": float(cu), "v": float(cv)})
    out.sort(key=lambda c: -(c["squareness"] ** 2 * min(c["contrast"], 30) * math.sqrt(c["side"])))
    return out


# ---- sub-pixel square fit ---------------------------------------------------------------------------------------------

def _line_fit(pts: np.ndarray, it: int = 4, normal: np.ndarray | None = None) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Total-least-squares line through points (N, 2) with outlier rejection, started (if ``normal``, the expected
    normal, is given) from the points near the median offset. Returns (normal, offset, keep, rms): normal . p = offset."""
    keep = np.ones(len(pts), bool)
    nrm, off, rms = np.array([1.0, 0.0]), 0.0, float("nan")
    if normal is not None and len(pts) >= 5:
        # robust start: offsets along the expected normal, points beyond 3 robust sigma (at least 2 px) dropped
        d = pts @ normal
        med = float(np.median(d))
        mad = 1.4826 * float(np.median(np.abs(d - med)))
        keep = np.abs(d - med) <= max(3.0 * mad, 2.0)
    for _ in range(it):
        p = pts[keep]
        if len(p) < 5:
            break
        c = p.mean(0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        nrm = vt[1]
        off = float(nrm @ c)
        r = pts @ nrm - off
        rms = float(np.sqrt(np.mean(r[keep] ** 2)))
        keep = np.abs(r) < max(3.0 * rms, 0.3)
    return nrm, off, keep, rms


def fit_square(f: Frame, u0: float, v0: float, side_px: float, ang: float, dark: bool, smooth: float = 0.7,
               seg_px: float = 6.0, reach: float = 0.18) -> dict | None:
    """Edges of a square of about ``side_px`` at (u0, v0), rotated by ``ang``: for each side, profiles across the
    edge every ``seg_px`` along it (corners left out), each the mean of the profiles over the segment; the edge
    point is the crossing of the half level between the inside and the outside plateau. One line per side,
    fitted with outlier rejection.

    Returns center (u, v), the two side lengths [px] (distances between opposite lines along their mean
    normal), the angle and fit statistics.
    """
    half = 0.5 * side_px
    d_in = max(6.0, reach * side_px)
    H, W = f.img.shape
    m = int(math.ceil(0.75 * side_px + d_in)) + 4             # crop that holds every profile (any angle)
    u_lo, u_hi = max(0, int(u0) - m), min(W, int(u0) + m + 1)
    v_lo, v_hi = max(0, int(v0) - m), min(H, int(v0) + m + 1)
    img = f.img[v_lo:v_hi, u_lo:u_hi].astype(np.float32)
    if smooth > 0:
        img = ndi.gaussian_filter(img, smooth)
    h, w = img.shape
    u0, v0 = u0 - u_lo, v0 - v_lo
    t = np.arange(-0.38 * side_px, 0.38 * side_px + 1e-9, 1.0)       # along the edge
    s = np.arange(-d_in, d_in + 1e-9, 0.25)                           # across the edge (outward positive)
    lines = []
    for k in range(4):
        th = ang + k * math.pi / 2
        n = np.array([math.cos(th), math.sin(th)])                    # outward normal (u, v)
        tv = np.array([-n[1], n[0]])
        cu, cv = u0 + n[0] * half, v0 + n[1] * half
        U = cu + tv[0] * t[:, None] + n[0] * s[None, :]
        V = cv + tv[1] * t[:, None] + n[1] * s[None, :]
        ok = (U.min(1) >= 1) & (U.max(1) <= w - 2) & (V.min(1) >= 1) & (V.max(1) <= h - 2)
        P = ndi.map_coordinates(img, [V, U], order=1, mode="nearest")
        nseg = max(1, int(round(seg_px)))
        pts = []
        for j in range(0, len(t) - nseg + 1, nseg):
            if not ok[j:j + nseg].all():
                continue
            p = P[j:j + nseg].mean(0)
            inn = float(np.median(p[s < -0.45 * d_in]))
            out = float(np.median(p[s > 0.45 * d_in]))
            if abs(inn - out) < 1e-6 or ((inn < out) != dark):
                continue
            lvl = 0.5 * (inn + out)
            sg = np.sign(p - lvl)
            # crossing closest to the expected edge (s = 0)
            idx = np.nonzero(sg[:-1] != sg[1:])[0]
            if len(idx) == 0:
                continue
            i = idx[np.argmin(np.abs(s[idx]))]
            a, b = p[i] - lvl, p[i + 1] - lvl
            sc = s[i] + 0.25 * a / (a - b)
            tm = float(t[j:j + nseg].mean())
            pts.append((cu + tv[0] * tm + n[0] * sc, cv + tv[1] * tm + n[1] * sc))
        if len(pts) < 6:
            return None
        pts = np.array(pts)
        nrm, off, keep, rms = _line_fit(pts, normal=n)
        if nrm @ n < 0:
            nrm, off = -nrm, -off
        off += float(nrm @ np.array([u_lo, v_lo]))             # back to frame pixels
        lines.append({"n": nrm, "c": off, "rms": rms, "used": int(keep.sum()), "of": len(pts)})
    # center p and half sides a (lines 0, 2) and b (lines 1, 3): n_k . p + half_k = c_k, four equations, four unknowns
    A = np.zeros((4, 4))
    for k, l in enumerate(lines):
        A[k, :2] = l["n"]
        A[k, 2 + (k % 2)] = 1.0
    sol = np.linalg.solve(A, np.array([l["c"] for l in lines]))
    cen, sides = sol[:2], [float(2 * sol[2]), float(2 * sol[3])]
    angs = [math.atan2(l["n"][1], l["n"][0]) - k * math.pi / 2 for k, l in enumerate(lines)]
    a_mean = 0.25 * math.atan2(sum(math.sin(4 * a) for a in angs), sum(math.cos(4 * a) for a in angs))
    return {"u": float(cen[0]), "v": float(cen[1]), "sides": sides, "side": float(np.mean(sides)), "angle": a_mean,
            "rms": [l["rms"] for l in lines], "used": [l["used"] for l in lines], "of": [l["of"] for l in lines]}


# ---- the etched patch: the darkest square of the lens ----------------------------------------------------------------
#
# Where the film and the pillars are missing the lens shows the bare substrate, and nothing else inside the lens is
# that dark: the darkest zone rings (lowest fill factor, near the lens center, where the rings are wide) stay 0.36 of
# the way up to the bright level (local page, 16 bit: patch 27 600, darkest ring 29 400 after 2 px of smoothing, lens
# 32 700; noise 220). The generator draws the patch axis-parallel with a side in whole um (page: 30 to 50; server:
# 21 to 60 seen), its center 30 um or more from the lens center and every corner within 0.8 of the lens radius. So a threshold a fifth of the
# way up finds the patch whatever the rings do around it, which the radial-residual finder and the half-level edge
# fit do not: among the wide central rings they merged the patch with ring troughs or lost an edge (1 run in 100
# without an answer, 1 in 100 off by 0.2 to 0.6 um).

DARK_FRAC = 0.22                    # threshold: this far from the patch's level up to the lens's bright level
# The page's own range of the side is 30 to 50 um, but the server's tasks override it: 254 practice runs showed every
# whole um from 21 to 60. Nothing else in the lens is that dark, so the limits can be wide, and they are: a range
# read off the page (28 to 52) sent four runs in ten to the fallback fit on the server before this was noticed.
DARK_SIDE_UM = (12.0, 90.0)


def _dark_mask(sm: np.ndarray, sel: np.ndarray, i0: float) -> tuple[np.ndarray, float]:
    hi = float(np.percentile(sm[sel], 90))
    thr = i0 + DARK_FRAC * (hi - i0)
    return (sm < thr) & sel, hi


def _square_regions(mask: np.ndarray, pix: float, side_um=DARK_SIDE_UM, ang: float = 0.0) -> list[dict]:
    """Regions of the mask that are squares with edges at ``ang`` [rad] to the pixel rows and a side in the range.

    Two tests: the second moments (a square of side a has a^2 / 12 along both axes), and how much of the box around
    it, along its own axes, the region fills (a square all of it; a disc, which passes the first test and is what
    the middle of a zone plate looks like, 0.79). ``squareness`` is the product."""
    out = []
    ca, sa = math.cos(ang), math.sin(ang)
    for reg, sl in _components(mask, (side_um[0] / pix) ** 2 * 0.8, (side_um[1] / pix) ** 2 * 1.25):
        reg = ndi.binary_fill_holes(reg)
        area = float(reg.sum())
        side = math.sqrt(area)
        if not (side_um[0] <= side * pix <= side_um[1]):
            continue
        ry, rx = np.nonzero(reg)
        cu, cv = float(rx.mean()), float(ry.mean())
        a, b = (rx - cu) * ca + (ry - cv) * sa, -(rx - cu) * sa + (ry - cv) * ca
        mu, mv = float((a * a).mean()), float((b * b).mean())
        want = area / 12.0
        sq = min(mu, mv) / max(mu, mv) * min(mu + mv, 2 * want) / max(mu + mv, 2 * want)
        la, ha = np.percentile(a, [0.5, 99.5])
        lb, hb = np.percentile(b, [0.5, 99.5])
        fill = min(1.0, area / max((ha - la + 1.0) * (hb - lb + 1.0), 1.0))
        if fill < 0.88:
            continue
        out.append({"u": cu + sl[1].start, "v": cv + sl[0].start, "side_px": side, "squareness": float(sq * fill), "fill": float(fill), "area": area})
    out.sort(key=lambda c: -c["squareness"])
    return out


def find_dark_square(f: Frame, lens: dict, smooth_px: float = 2.0) -> list[dict]:
    """The etched patch in a frame of the whole lens: candidates as ``find_patch`` returns them (angle 0)."""
    sm = ndi.gaussian_filter(f.img.astype(np.float32), smooth_px)
    H, W = sm.shape
    vv, uu = np.mgrid[0:H, 0:W]
    lu, lv = (float(q) for q in f.uv(lens["x"], lens["z"]))
    rr = np.hypot(uu - lu, vv - lv)
    sel = rr < 0.86 * lens["r"] / f.pix
    if int(sel.sum()) < 2000:
        return []
    vals = sm[sel]
    out = []
    for pct in (0.15, 0.5, 0.05):                       # a 20 um patch is 0.36 % of the largest lens
        mask, hi = _dark_mask(sm, sel, float(np.percentile(vals, pct)))
        mask = ndi.binary_opening(mask, iterations=1)
        sd = float(1.4826 * np.median(np.abs(vals - np.median(vals)))) + 1e-6
        for c in _square_regions(mask, f.pix):
            if c["squareness"] < 0.8:
                continue
            x, z = f.xz(c["u"], c["v"])
            out.append({"x": float(x), "z": float(z), "side": c["side_px"] * f.pix, "angle": 0.0, "squareness": c["squareness"],
                        "contrast": float((hi - np.percentile(vals, pct)) / sd), "level": 0.0, "u": c["u"], "v": c["v"], "how": "darkest"})
        if out:
            break
    return out


_STEP_SIG = (0.45, 0.6, 0.8, 1.1, 1.5, 2.0, 2.7, 3.6)      # blur of the edge [px]: the probe's, astigmatism included
_STEP_E = np.arange(-3.5, 3.5001, 0.05)


def _step_edges(Y: np.ndarray, s: np.ndarray, grid: np.ndarray = _STEP_E) -> tuple[np.ndarray, np.ndarray, float]:
    """Where each across-edge profile steps up from its inside level.

    ``Y``: (segments, len(s)) profiles with the inside level taken off; ``s``: across-edge coordinate [px], inside
    negative. Model: y(s) = (a + b (s - e)) Phi((s - e) / sig): a blurred step at e onto an outside that is a
    straight line, not a plateau (a zone ring beside the edge makes the outside rise or fall within a few pixels,
    and the level halfway to a plateau further out then lies up to 1.4 px from the edge). One blur for the whole
    edge (the one with the smallest residual over all segments), e per segment by a grid and a parabola; a and b
    are linear. Returns e per segment, the step height a per segment, and the blur."""
    from scipy.special import ndtr
    yy = (Y * Y).sum(1)
    best = None
    d = s[None, :] - grid[:, None]                       # (grid, across)
    for sig in _STEP_SIG:
        b1 = ndtr(d / sig)
        b2 = d * b1
        g11, g12, g22 = (b1 * b1).sum(1), (b1 * b2).sum(1), (b2 * b2).sum(1)
        det = g11 * g22 - g12 * g12
        p1, p2 = b1 @ Y.T, b2 @ Y.T                      # (grid, segments)
        amp = (g22[:, None] * p1 - g12[:, None] * p2) / det[:, None]
        slope = (g11[:, None] * p2 - g12[:, None] * p1) / det[:, None]
        ss = yy[None, :] - (amp * p1 + slope * p2)
        tot = float(ss.min(0).sum())
        if best is None or tot < best[0]:
            best = (tot, sig, ss, amp)
    _, sig, ss, amp = best
    i = np.clip(ss.argmin(0), 1, len(grid) - 2)
    j = np.arange(Y.shape[0])
    y0, y1, y2 = ss[i - 1, j], ss[i, j], ss[i + 1, j]
    den = y0 - 2 * y1 + y2
    e = grid[i] + float(grid[1] - grid[0]) * np.where(den > 1e-12, 0.5 * (y0 - y2) / np.where(den > 1e-12, den, 1.0), 0.0)
    return e, amp[i, j], float(sig)


def fit_dark_square(f: Frame, ang: float, seed_uv: tuple[float, float] | None = None, smooth_px: float = 2.0,
                    seg_px: int = 12, reach_px: float = 10.0, snap_um: float = 0.2) -> dict | None:
    """Center of the etched patch in a close-up whose raster is rotated by ``ang`` [rad] against the patch's edges.

    1. Seed: the region at the patch's level (see above) nearest ``seed_uv`` (default: the frame center); its centroid
       and area give center and side, the side then taken as the whole number of um it is closest to (within
       ``snap_um``; the measured side otherwise).
    2. Edges: across-edge profiles from the unsmoothed frame, averaged over ``seg_px`` along the edge, each crossed at
       the level halfway between ITS OWN inside and outside (3 to 7 px from the edge): a ring boundary beside the
       edge changes the outside level of that segment only. The edge's offset is the median of its crossings, its
       quality their scatter.
    3. Center: along each axis the two opposite edges each say where the center is (edge -+ side / 2); the two are
       weighted by their quality, so an edge that a dark ring hides does not pull the center. Without a snapped side
       the center is the midpoint.

    Returns u, v (pixels of this frame), side [px], snapped, per-edge offsets, scatter and counts, or None."""
    img = f.img.astype(np.float32)
    H, W = img.shape
    sm = ndi.gaussian_filter(img, smooth_px)
    su, sv = seed_uv if seed_uv is not None else (f.cu, f.cv)
    vv, uu = np.mgrid[0:H, 0:W]
    center = np.hypot(uu - su, vv - sv) < 3.0 / f.pix
    sel = np.ones(sm.shape, bool)
    regs, hi, i0 = [], 0.0, 0.0
    for lvl in (float(np.median(sm[center])), float(np.percentile(sm, 3.0)), float(np.percentile(sm, 8.0))):
        mask, hi = _dark_mask(sm, sel, lvl)
        regs = [c for c in _square_regions(ndi.binary_opening(mask, iterations=1), f.pix, ang=ang) if c["squareness"] >= 0.8]
        if regs:
            i0 = lvl
            break
    if not regs:
        return None
    reg = min(regs, key=lambda c: math.hypot(c["u"] - su, c["v"] - sv))
    side_um = reg["side_px"] * f.pix                     # from the region's area: about 0.3 um small (threshold, opening)
    snapped = False
    S = side_um / f.pix
    u0, v0 = reg["u"], reg["v"]
    edges: list[dict] = []
    for it in range(3):
        # first pass: the region's outline can be several pixels from the edge (dust on an edge takes area away), so
        # the step is looked for 9 px to either side; then within 3.5 px on a finer grid
        reach = reach_px + 6.0 if it == 0 else reach_px
        grid = np.arange(-9.0, 9.0001, 0.1) if it == 0 else _STEP_E
        s = np.arange(-reach, reach + 1e-9, 0.25)
        t = np.arange(-0.44 * S, 0.44 * S + 1e-9, 1.0)
        edges = []
        for k in range(4):
            th = ang + k * math.pi / 2
            n = np.array([math.cos(th), math.sin(th)])
            tv = np.array([-n[1], n[0]])
            cu, cv = u0 + n[0] * 0.5 * S, v0 + n[1] * 0.5 * S
            U = cu + tv[0] * t[:, None] + n[0] * s[None, :]
            V = cv + tv[1] * t[:, None] + n[1] * s[None, :]
            ok = (U.min(1) >= 1) & (U.max(1) <= W - 2) & (V.min(1) >= 1) & (V.max(1) <= H - 2)
            P = ndi.map_coordinates(img, [V, U], order=1, mode="nearest")
            segs = [P[j:j + seg_px].mean(0) for j in range(0, len(t) - seg_px + 1, seg_px) if ok[j:j + seg_px].all()]
            d, sig = np.array([]), float("nan")
            if len(segs) >= 4:
                Pm = np.array(segs)
                inn = np.median(Pm[:, s < -(reach - 4.0)], axis=1)
                e, amp, sig = _step_edges(Pm - inn[:, None], s, grid)
                # a real step up from the patch's level, found inside the window
                good = (amp > 0.15 * (hi - i0)) & (inn < i0 + 0.3 * (hi - i0)) & (np.abs(e) < abs(grid[0]) - 0.1)
                d = e[good]
            if len(d) >= 4:
                med = float(np.median(d))
                mad = 1.4826 * float(np.median(np.abs(d - med)))
                keep = np.abs(d - med) <= max(3.0 * mad, 0.75)
                off, sd, nk = float(d[keep].mean()), float(d[keep].std()), int(keep.sum())
            else:
                off, sd, nk = 0.0, float("inf"), 0
            edges.append({"off": off, "sd": sd, "n": nk, "of": int(len(segs)), "normal": n, "blur": sig})
        shift = np.zeros(2)
        for k in (0, 1):
            a, b = edges[k], edges[k + 2]
            # an edge's weight: its segments over their scatter, and less where many of its segments showed no step
            # (a dark ring along the edge: the few that pass then agree with each other on the ring, not the edge)
            wa = a["n"] * (a["n"] / max(a["of"], 1)) ** 2 / (a["sd"] ** 2 + 0.05 ** 2) if a["n"] >= 4 else 0.0
            wb = b["n"] * (b["n"] / max(b["of"], 1)) ** 2 / (b["sd"] ** 2 + 0.05 ** 2) if b["n"] >= 4 else 0.0
            if wa + wb <= 0:
                continue
            if snapped:
                if abs(a["off"] + b["off"]) > 0.6 and max(wa, wb) > 2.0 * min(wa, wb):
                    wa, wb = (wa, 0.0) if wa > wb else (0.0, wb)      # the two cannot both be right: the sounder one
                dlt = (wa * a["off"] - wb * b["off"]) / (wa + wb)
            elif wa > 0 and wb > 0:
                dlt = 0.5 * (a["off"] - b["off"])
            else:
                continue
            shift += dlt * a["normal"]
        u0, v0 = u0 + shift[0], v0 + shift[1]
        if it == 0:
            # the side from the edges themselves (each axis: both edges found), the axis with the quieter edges first;
            # then the whole number of um it is closest to
            ax = []
            for k in (0, 1):
                a, b = edges[k], edges[k + 2]
                if a["n"] >= 4 and b["n"] >= 4:
                    ax.append((a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"], (S + a["off"] + b["off"]) * f.pix))
            if ax:
                side_um = min(ax)[1]
            near = [v for _, v in ax if abs(v - round(v)) <= snap_um]
            snapped = bool(near) and len({round(v) for v in near}) == 1
            S = (round(near[0]) if snapped else side_um) / f.pix
    if sum(e["n"] >= 4 for e in edges[0::2]) == 0 or sum(e["n"] >= 4 for e in edges[1::2]) == 0:
        return None
    return {"u": float(u0), "v": float(v0), "side_px": float(S), "side_um": float(S * f.pix), "side_seen_um": float(side_um), "snapped": bool(snapped),
            "off": [round(e["off"], 3) for e in edges], "sd": [round(e["sd"], 3) if np.isfinite(e["sd"]) else None for e in edges],
            "n": [e["n"] for e in edges], "of": [e["of"] for e in edges], "blur_px": [e["blur"] for e in edges],
            "seed": (reg["u"], reg["v"]), "squareness": reg["squareness"]}


# ---- the test lattice: period, phase, folded unit cell ------------------------------------------------------------

def lattice_axis(prof: np.ndarray, p_lo: float, p_hi: float) -> tuple[float, float, float]:
    """Period [px] and phase of a periodic 1-D profile: the strongest Fourier peak between periods p_lo and p_hi,
    refined by maximizing the amplitude of the fundamental. Returns (period, offset of a maximum [px], amplitude)."""
    x = np.arange(len(prof), dtype=np.float64)
    y = prof.astype(np.float64) - prof.mean()
    win = np.hanning(len(y))

    def amp(P):
        e = np.exp(-2j * np.pi * x / P)
        return abs((y * win * e).sum())

    n_scan = int(np.clip(600 * math.log(p_hi / p_lo) / math.log(6.0), 40, 600))     # 600 over a factor 6 of period
    Ps = np.exp(np.linspace(np.log(p_lo), np.log(p_hi), n_scan))
    yw = y * win
    a = np.empty(len(Ps))
    for j in range(0, len(Ps), 150):          # vectorized in blocks (150 x len(prof) complex)
        a[j:j + 150] = np.abs(np.exp(-2j * np.pi * x[None, :] / Ps[j:j + 150, None]) @ yw)
    i = int(np.argmax(a))
    lo, hi = Ps[max(i - 2, 0)], Ps[min(i + 2, len(Ps) - 1)]
    r = minimize_scalar(lambda P: -amp(P), bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    P = float(r.x)
    c = (y * win * np.exp(-2j * np.pi * x / P)).sum()
    off = (-np.angle(c) / (2 * np.pi) * P) % P          # y ~ cos(2 pi (x - off) / P)
    return P, float(off), float(abs(c))


def fold_cell(img: np.ndarray, P: tuple[float, float], off: tuple[float, float], bin_px: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Mean unit cell of a rectangular lattice (periods P = (Pu, Pv) px, a cell center at off = (u0, v0)): every
    pixel goes to the bin of its position relative to the nearest cell center. Returns (cell mean, counts),
    sampled every ``bin_px`` px, center in the middle of the array."""
    h, w = img.shape
    vv, uu = np.mgrid[:h, :w]
    du = (uu - off[0] + 0.5 * P[0]) % P[0] - 0.5 * P[0]
    dv = (vv - off[1] + 0.5 * P[1]) % P[1] - 0.5 * P[1]
    nu, nv = int(math.ceil(P[0] / bin_px)) | 1, int(math.ceil(P[1] / bin_px)) | 1
    iu = np.clip(np.round(du / bin_px).astype(int) + nu // 2, 0, nu - 1)
    iv = np.clip(np.round(dv / bin_px).astype(int) + nv // 2, 0, nv - 1)
    k = (iv * nu + iu).ravel()
    s = np.bincount(k, img.ravel().astype(np.float64), nu * nv).reshape(nv, nu)
    c = np.bincount(k, minlength=nu * nv).reshape(nv, nu)
    return s / np.maximum(c, 1), c


def radial_profile(img: np.ndarray, u0: float, v0: float, r_max: float, step: float = 0.5, mask: np.ndarray | None = None):
    """Mean of ``img`` in rings of width ``step`` about (u0, v0). Returns (r, mean, count)."""
    h, w = img.shape
    vv, uu = np.mgrid[:h, :w]
    r = np.hypot(uu - u0, vv - v0)
    ok = r < r_max
    if mask is not None:
        ok &= mask
    k = np.floor(r[ok] / step).astype(int)
    n = int(r_max / step) + 1
    s = np.bincount(k, img[ok].astype(np.float64), n)
    c = np.bincount(k, minlength=n)
    return (np.arange(n) + 0.5) * step, s / np.maximum(c, 1), c


def symmetric_center(cell: np.ndarray) -> tuple[float, float]:
    """Center of point symmetry of a cell image [array index units]: half the peak position of the correlation of the
    cell with its 180-degree rotation (sub-pixel by a parabola)."""
    c = cell - cell.mean()
    F = np.fft.rfft2(c)
    G = np.fft.rfft2(c[::-1, ::-1])
    corr = np.fft.irfft2(F * np.conj(G), s=c.shape)
    corr = np.fft.fftshift(corr)
    h, w = corr.shape
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def par(a, b, cc):
        den = a - 2 * b + cc
        return 0.0 if den == 0 else 0.5 * (a - cc) / den

    dy = par(corr[(iy - 1) % h, ix], corr[iy, ix], corr[(iy + 1) % h, ix])
    dx = par(corr[iy, (ix - 1) % w], corr[iy, ix], corr[iy, (ix + 1) % w])
    # correlation peak at shift s = 2 (center - array center); rotation about index (n-1)/2
    sy = iy + dy - h // 2
    sx = ix + dx - w // 2
    return (w - 1) / 2 + sx / 2, (h - 1) / 2 + sy / 2


def period_doubled(img: np.ndarray, P: float) -> float:
    """How far a frame is from having period P [px] in both axes: fold it at 2P (2-px bins, at least 8 per period)
    and return the mean squared difference between the P-shifted quadrants and the first one, relative to the
    variance of the first one. About 0 (noise) for a true period P, of order 1 or more when the period is 2P."""
    h, w = img.shape
    m = max(8, int(P / 2))
    nb = 2 * m
    Q = 2.0 * P
    vv, uu = _grid((h, w))
    bu = np.minimum((uu % Q) / Q * nb, nb - 1).astype(np.int64)
    bv = np.minimum((vv % Q) / Q * nb, nb - 1).astype(np.int64)
    k = (bv * nb + bu).ravel()
    s = np.bincount(k, img.ravel().astype(np.float64), nb * nb).reshape(nb, nb)
    c = np.bincount(k, minlength=nb * nb).reshape(nb, nb)
    cell = s / np.maximum(c, 1)
    A = cell[:m, :m]
    var = float(A.var())
    if var <= 0:
        return 0.0
    d = [float(((X - A) ** 2).mean()) for X in (cell[:m, m:], cell[m:, :m], cell[m:, m:])]
    return float(np.mean(d)) / var


def lattice_period(img: np.ndarray, p_lo: float, p_hi: float, harmonics: int = 4, check_double: bool = True) -> tuple[float, float, float]:
    """Common period [px] of a square lattice along both image axes and the phase of each axis: the period that
    maximizes the summed power of the first ``harmonics`` harmonics of the row and column means.
    Returns (period, u offset of the fundamental's maximum, v offset)."""
    pu = img.mean(0).astype(np.float64)
    pv = img.mean(1).astype(np.float64)
    data = []
    for y in (pu, pv):
        x = np.arange(len(y), dtype=np.float64)
        data.append((x, (y - y.mean()) * np.hanning(len(y))))

    def power(P):
        tot = 0.0
        for x, y in data:
            for k in range(1, harmonics + 1):
                tot += abs((y * np.exp(-2j * np.pi * k * x / P)).sum()) ** 2
        return tot

    P0, _, _ = lattice_axis(pu, p_lo, p_hi)
    P1, _, _ = lattice_axis(pv, p_lo, p_hi)
    P = P0 if power(P0) >= power(P1) else P1
    r = minimize_scalar(lambda q: -power(q), bounds=(0.97 * P, 1.03 * P), method="bounded", options={"xatol": 1e-5})
    P = float(r.x)
    # large pillars at a high fill can give row and column means whose fundamental is weaker than the second
    # harmonic: then P is half the pitch. Folded at 2P, the four P x P quadrants of a lattice of period P agree.
    if check_double and 2.0 * P <= 0.45 * min(img.shape) and period_doubled(img, P) > 0.3:
        r = minimize_scalar(lambda q: -power(q), bounds=(1.97 * P, 2.03 * P), method="bounded", options={"xatol": 1e-5})
        P = float(r.x)
    offs = []
    for x, y in data:
        c = (y * np.exp(-2j * np.pi * x / P)).sum()
        offs.append(float((-np.angle(c) / (2 * np.pi) * P) % P))
    return P, offs[0], offs[1]


def pillar_profile(imgs: list[np.ndarray], pix_um: float, pitch_um_range=(0.2, 1.2), step_nm: float = 1.0,
                   clip_hi: float = 65000.0, diag: bool = False) -> dict:
    """Mean radial profile of the pillars of a square lattice seen in one or more frames (same magnification).

    For each frame: the common period from the harmonics of the row and column means, the center of point
    symmetry of the folded cell, then every pixel binned by its distance to the nearest pillar center.
    Saturated pixels are left out. Returns r [nm] (bin centers), profile, counts, pitch [um].
    """
    return combine_profiles([frame_profile(img, pix_um, pitch_um_range, step_nm, clip_hi, diag) for img in imgs], step_nm)


def _grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(v, u) pixel index grids of a frame shape, cached."""
    g = _GRIDS.get(shape)
    if g is None:
        g = _GRIDS[shape] = np.mgrid[:shape[0], :shape[1]].astype(np.float64)
    return g[0], g[1]


_GRIDS: dict = {}


def frame_profile(img: np.ndarray, pix_um: float, pitch_um_range=(0.2, 1.2), step_nm: float = 1.0,
                  clip_hi: float = 65000.0, diag: bool = False, p_hint_um: float | None = None,
                  shift: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """One frame's share of ``pillar_profile``: sums and counts per distance bin out to half the period.
    ``diag``: only the pixels within 22.5 deg of a cell diagonal (the nearest neighbors are farthest that way).
    ``p_hint_um``: the period of another frame of the same lattice; the search is then kept within 5 % of it.
    ``shift``: per-pixel displacement (du, dv) [px]: the pixel at (u, v) is binned as if it were at (u + du, v + dv)
    (the edge-roughness field taken out, see ``ler``)."""
    img = img.astype(np.float64)
    h, w = img.shape
    if p_hint_um:
        lo, hi = 0.95 * p_hint_um / pix_um, 1.05 * p_hint_um / pix_um
    else:
        lo, hi = pitch_um_range[0] / pix_um, min(pitch_um_range[1] / pix_um, 0.45 * min(img.shape))
    P, ou, ov = lattice_period(img, lo, hi, check_double=not p_hint_um)
    cell, _ = fold_cell(img, (P, P), (ou, ov), 1.0)
    uc, vc = symmetric_center(cell)
    nc = cell.shape[0]
    ou, ov = ou + (uc - (nc - 1) / 2), ov + (vc - (nc - 1) / 2)
    vv, uu = _grid((h, w))
    if shift is not None:
        uu, vv = uu + shift[0], vv + shift[1]
    du = (uu - ou + 0.5 * P) % P - 0.5 * P
    dv = (vv - ov + 0.5 * P) % P - 0.5 * P
    r = np.hypot(du, dv) * pix_um * 1000.0
    r_max = 0.5 * P * pix_um * 1000.0
    ok = (r < r_max) & (img < clip_hi)
    if diag:
        a = np.arctan2(dv, du) % (0.5 * np.pi)
        ok &= np.abs(a - 0.25 * np.pi) < 0.125 * np.pi
    k = np.floor(r[ok] / step_nm).astype(np.int64)
    n = int(r_max / step_nm) + 1
    return {"S": np.bincount(k, img[ok], n), "C": np.bincount(k, minlength=n).astype(np.float64), "pitch_um": P * pix_um,
            "P_px": float(P), "origin_px": (float(ou), float(ov))}


def combine_profiles(parts: list[dict], step_nm: float = 1.0) -> dict:
    """Sum the frames' bins (frames whose period is more than 3 % off the median are left out: a wrong period
    puts every pixel in the wrong bin). Returns r [nm] (bin centers), profile, counts, pitch [um], all pitches."""
    pitches = [q["pitch_um"] for q in parts]
    med = float(np.median(pitches))
    use = [q for q in parts if abs(q["pitch_um"] / med - 1.0) <= 0.03] or parts
    n = min(len(q["S"]) for q in use)
    S = np.sum([q["S"][:n] for q in use], axis=0)
    C = np.sum([q["C"][:n] for q in use], axis=0)
    r_nm = (np.arange(n) + 0.5) * step_nm
    good = C > 0
    return {"r": r_nm[good], "p": S[good] / C[good], "n": C[good], "pitch_um": float(np.mean([q["pitch_um"] for q in use])),
            "pitches": pitches, "frames_used": len(use)}


# ---- the test lattice in a survey frame -------------------------------------------------------------------------------

def find_lattice(f: Frame, lens: dict | None, side_um=(35.0, 100.0)) -> list[dict]:
    """Bright square regions outside the lens disc (the 60 um test lattice), best first: x, z [um], side, squareness."""
    img = f.img.astype(np.float32)
    sm = ndi.gaussian_filter(img, 1.5)
    thr = otsu(sm[::2, ::2])
    mask = ndi.binary_opening(sm > thr, iterations=1)
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        reg = ndi.binary_fill_holes(lab[sl] == i)
        area = float(reg.sum())
        side = math.sqrt(area) * f.pix
        if not (side_um[0] <= side <= side_um[1]):
            continue
        ry, rx = np.nonzero(reg)
        cu, cv = rx.mean() + sl[1].start, ry.mean() + sl[0].start
        x, z = (float(q) for q in f.xz(cu, cv))
        if lens is not None and math.hypot(x - lens["x"], z - lens["z"]) < lens["r"] + 0.3 * side:
            continue
        ang = square_angle(np.pad(reg, 3))
        ca, sa = math.cos(ang), math.sin(ang)
        du, dv = rx + sl[1].start - cu, ry + sl[0].start - cv
        a = np.abs(du * ca + dv * sa)
        b = np.abs(-du * sa + dv * ca)
        half = 0.5 * math.sqrt(area)
        sq = float(np.mean((a <= half + 1) & (b <= half + 1)))
        edge = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == img.shape[0] or sl[1].stop == img.shape[1]
        if sq < 0.8 or edge:
            continue
        out.append({"x": x, "z": z, "side": side, "squareness": sq, "angle": ang, "u": float(cu), "v": float(cv)})
    out.sort(key=lambda c: -(c["squareness"] - abs(math.log(c["side"] / 60.0))))
    return out


# ---- cone angle: template bank fit ------------------------------------------------------------------------------------

BLUR_MAX_NM = 15.0       # upper bound of the extra Gaussian blur [nm] the bank fit may add to a template

class ConeBank:
    """Radial pillar profiles rendered by the public page under the cone protocol, on a grid of pillar radius and cone
    angle. ``fit`` finds radius, cone angle, gain and offset that best explain a measured profile."""

    def __init__(self, path, interp: str = "cubic"):
        """``interp``: how a template between two cone nodes is made. "linear" blends the two neighbors; the fit then
        has a kink at every node and, where the model does not match the image well (the competition server), it
        sticks to nodes (4.0, 5.0, 6.0, 7.0 in 7 of 35 bracketed sessions, up to 3.6 % off). "cubic" is a spline
        through all nodes: no kink, no sticking."""
        self.interp = interp
        d = np.load(path)
        self.rads = d["rads"]            # (nr,) um, ascending
        self.cones = d["cones"]          # (nc,) deg, ascending
        self.r = d["r"]                  # (nb,) nm bin centers
        self.T = d["T"].astype(np.float64)   # (nr, nc, nb), NaN beyond each template's range
        self.rmax = d["rmax"]            # (nr,) nm, last valid radius of each row
        # fill the empty bins (no pixel at that distance, or past the template's range) by interpolation along r
        for i in range(self.T.shape[0]):
            for j in range(self.T.shape[1]):
                t = self.T[i, j]
                ok = np.isfinite(t)
                if not ok.all():
                    self.T[i, j] = np.interp(self.r, self.r[ok], t[ok])
        from scipy.interpolate import CubicSpline
        self._cc = CubicSpline(self.cones, self.T, axis=1).c          # (4, nc - 1, nr, nb)

    def _at_cone(self, a: int, cone: float) -> np.ndarray:
        """Row ``a`` (one radius) of the bank at ``cone`` [deg]: (nb,)."""
        ic = int(np.clip(np.searchsorted(self.cones, cone) - 1, 0, len(self.cones) - 2))
        if self.interp == "linear":
            wc = float(np.clip((cone - self.cones[ic]) / (self.cones[ic + 1] - self.cones[ic]), 0, 1))
            return (1 - wc) * self.T[a, ic] + wc * self.T[a, ic + 1]
        dx = float(np.clip(cone, self.cones[0], self.cones[-1]) - self.cones[ic])
        c = self._cc[:, ic, a]
        return ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3]

    def template(self, rad: float, cone: float, r: np.ndarray, blur_nm: float = 0.0) -> np.ndarray:
        """Profile at pillar radius ``rad`` [um] and ``cone`` [deg], sampled at ``r`` [nm]: linear in the cone angle,
        shift-and-blend in the radius (each neighbor's profile is moved so that its rim falls at ``rad``)."""
        ir = int(np.clip(np.searchsorted(self.rads, rad) - 1, 0, len(self.rads) - 2))
        wr = float(np.clip((rad - self.rads[ir]) / (self.rads[ir + 1] - self.rads[ir]), 0, 1))
        out = np.zeros_like(r, dtype=np.float64)
        for a, wa in ((ir, 1 - wr), (ir + 1, wr)):
            if wa == 0:
                continue
            rr = np.clip(r - (rad - self.rads[a]) * 1000.0, self.r[0], self.rmax[a])
            out += wa * np.interp(rr, self.r, self._at_cone(a, cone))
        if blur_nm > 0:
            step = float(np.median(np.diff(r)))
            out = gaussian_filter1d(out, blur_nm / step, mode="nearest")
        return out

    def fit(self, r: np.ndarray, p: np.ndarray, n: np.ndarray, pitch_um: float, r_lo: float = 2.0, blur: bool = False,
            gain_prior: tuple[float, float] | None = None, blur_max: float | None = None) -> dict:
        """Least squares over (radius, cone[, blur]) with gain and offset solved linearly at each trial."""
        r_hi_meas = 0.5 * pitch_um * 1000.0 - 2.0
        bmax = BLUR_MAX_NM if blur_max is None else blur_max

        def resid(rad, cone, bl=0.0):
            hi = min(r_hi_meas, rad * 1000.0 + 170.0)
            m = (r >= r_lo) & (r <= hi)
            t = self.template(rad, cone, r[m], bl)
            w = n[m]
            A = np.c_[t, np.ones_like(t)]
            sw = np.sqrt(w)
            sol, *_ = np.linalg.lstsq(A * sw[:, None], p[m] * sw, rcond=None)
            e = p[m] - A @ sol
            return float((w * e * e).sum() / w.sum()), sol, m

        best = (np.inf, None)
        rad_grid = np.arange(self.rads[0], self.rads[-1] + 1e-9, 0.0025)
        # coarse grid, vectorized over the cone axis (bank cones and their midpoints)
        nc = len(self.cones)
        Wc = np.zeros((2 * nc - 1, nc))
        for i in range(nc):
            Wc[2 * i, i] = 1.0
        for i in range(nc - 1):
            Wc[2 * i + 1, i] = Wc[2 * i + 1, i + 1] = 0.5
        cone_grid = Wc @ self.cones
        for rad in rad_grid:
            if rad * 1000.0 > r_hi_meas:
                break
            hi = min(r_hi_meas, rad * 1000.0 + 170.0)
            m = (r >= r_lo) & (r <= hi)
            rm, pm, w = r[m], p[m], n[m]
            ir = int(np.clip(np.searchsorted(self.rads, rad) - 1, 0, len(self.rads) - 2))
            wr = float(np.clip((rad - self.rads[ir]) / (self.rads[ir + 1] - self.rads[ir]), 0, 1))
            Tm = np.zeros((nc, len(rm)))
            for a, wa in ((ir, 1 - wr), (ir + 1, wr)):
                if wa == 0:
                    continue
                rr = np.clip(rm - (rad - self.rads[a]) * 1000.0, self.r[0], self.rmax[a])
                x = (rr - self.r[0]) / (self.r[1] - self.r[0])
                i0 = np.clip(np.floor(x).astype(int), 0, len(self.r) - 2)
                f = x - i0
                Ta = self.T[a]
                Tm += wa * (Ta[:, i0] * (1 - f) + Ta[:, i0 + 1] * f)
            Tg = Wc @ Tm                                   # (ncg, nbins)
            sw = w / w.sum()
            mt, mp = Tg @ sw, float(pm @ sw)
            vt = (Tg * Tg) @ sw - mt * mt
            cov = Tg @ (sw * pm) - mt * mp
            vp = float((pm * pm) @ sw - mp * mp)
            g = cov / np.maximum(vt, 1e-12)
            cost = vp - g * cov                            # weighted residual variance after gain and offset
            j = int(np.nanargmin(cost))
            if cost[j] < best[0]:
                best = (float(cost[j]), (float(rad), float(cone_grid[j])))
        x0 = np.array([best[1][0], best[1][1]] + ([2.0] if blur else []))

        def obj(x):
            rad, cone = float(x[0]), float(x[1])
            bl = float(x[2]) if blur else 0.0
            if not (self.rads[0] <= rad <= self.rads[-1] and self.cones[0] <= cone <= self.cones[-1] and 0 <= bl <= bmax):
                return 1e30
            return resid(rad, cone, bl)[0]

        simplex = [x0, x0 + np.r_[0.003, 0.0, [0.0] if blur else []][:len(x0)], x0 + np.r_[0.0, 0.5, [0.0] if blur else []][:len(x0)]]
        if blur:
            simplex.append(x0 + np.r_[0.0, 0.0, 1.5])
        res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 600, "initial_simplex": simplex})
        x = res.x if res.fun <= best[0] else x0
        c, sol, m = resid(float(x[0]), float(x[1]), float(x[2]) if blur else 0.0)
        return {"rad": float(x[0]), "cone": float(x[1]), "blur": float(x[2]) if blur else 0.0, "cost": c, "gain": float(sol[0]),
                "offset": float(sol[1]), "grid_best": best[1], "bins": int(m.sum())}
