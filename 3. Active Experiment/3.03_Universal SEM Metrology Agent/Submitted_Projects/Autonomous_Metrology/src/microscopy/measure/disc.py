"""Disc diameter from 720 rim rays (strategy um-lens-diameter, sections 3.1-3.4).

Each ray is fitted with an erf step whose inside level may slope, I(r) = B + (L + m(r - r_e) - B) * erfc(...)/2,
so the 50 % point between the substrate and the extrapolated inner level is r_e by construction. Rays that hit
other objects, cross into an inner zone or fail the fit are dropped; a robust circle fit on the rest gives D.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize, special


@dataclass
class Disc:
    x: float
    y: float
    r: float  # px
    rms: float = float("nan")  # px, inlier rim residual
    rays: int = 0
    gap_deg: float = 360.0
    r_prof: float = float("nan")  # px, azimuthal-profile estimate
    sigma_px: float = float("nan")  # median fitted blur
    bright: bool = True
    notes: list[str] = field(default_factory=list)


def coarse_disc(img: np.ndarray, min_r_px: float = 8.0) -> Disc | None:
    """Largest round component after the 35/25/15 % brightness ladder (section 3.2)."""
    a = ndimage.gaussian_filter(np.asarray(img, np.float64), 6)
    h, w = a.shape
    border = np.concatenate([a[:8].ravel(), a[-8:].ravel(), a[:, :8].ravel(), a[:, -8:].ravel()])
    bg = float(np.median(border))
    for bright in (True, False):
        top = float(np.percentile(a, 99.5 if bright else 0.5))
        for frac in (0.35, 0.25, 0.15):
            thr = bg + frac * (top - bg)
            m = a > thr if bright else a < thr
            m = ndimage.binary_opening(m, iterations=3)
            m = ndimage.binary_fill_holes(m)
            lab, n = ndimage.label(m)
            if n == 0:
                continue
            best = None
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                comp = lab[sl] == i
                area = float(comp.sum())
                r0 = math.sqrt(area / math.pi)
                if r0 < min_r_px:
                    continue
                hh, ww = comp.shape
                aspect = min(hh, ww) / max(hh, ww)
                per = float(np.count_nonzero(comp ^ ndimage.binary_erosion(comp)))
                circ = 4 * math.pi * area / max(per, 1.0) ** 2
                touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
                if aspect < 0.9 or circ < 0.6 or touches:
                    continue
                if best is None or area > best[0]:
                    cy, cx = ndimage.center_of_mass(comp)
                    best = (area, cx + sl[1].start, cy + sl[0].start, r0)
            if best:
                return Disc(best[1], best[2], best[3], bright=bright)
    return None


def _model(r, B, L, m, re, s, A=0.0, dr=0.0):
    """Blurred step from L (+ slope m) inside to B outside, 50 % point at re, plus an edge rim of height A at re + dr.

    The rim is the SEM edge effect: a bright line along the edge, as wide as the blur. Fitting it separately keeps
    it from moving the step's 50 % point. Its offset dr is free (bounded to +-3 blur widths): on the fake it sits just
    inside the edge (a rim centred on re biased D by -0.18 %; leaving it out, +0.3 %), and where it sits on live
    frames is not known. With no rim (BSE, PLAYBOOK 7.5) A fits to ~0 and the model is the strategy's erf step.
    """
    s = max(s, 1e-3)
    step = B + (L + m * (r - re) - B) * 0.5 * special.erfc((r - re) / (math.sqrt(2) * s))
    return step + A * np.exp(-0.5 * ((r - re - dr) / s) ** 2)


def rim_rays(img: np.ndarray, d: Disc, n: int = 720) -> tuple[np.ndarray, np.ndarray, dict]:
    """Edge points (x, y) along n rays, and per-ray diagnostics."""
    a = ndimage.gaussian_filter(np.asarray(img, np.float64), 1.5)
    # flatten: normalise by the disc/background contrast
    yy, xx = np.indices(a.shape)
    rr = np.hypot(xx - d.x, yy - d.y)
    outside = (rr > 1.15 * d.r) & (rr < 1.6 * d.r)
    inside = rr < 0.8 * d.r
    if not outside.any() or not inside.any():
        return np.empty(0), np.empty(0), {}
    B0, I0 = float(np.median(a[outside])), float(np.median(a[inside]))
    sgn = 1.0 if I0 > B0 else -1.0
    a = sgn * (a - B0) / max(abs(I0 - B0), 1e-9)
    noise_img = a[outside]
    bg_std = float(np.std(noise_img))
    r = np.arange(0.85 * d.r, 1.15 * d.r, 0.25)
    xs_out, ys_out, sig, re_list, amps = [], [], [], [], []
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    profs, cands = [], []
    for t in th:
        px = d.x + r * math.cos(t)
        py = d.y + r * math.sin(t)
        v = ndimage.map_coordinates(a, [py, px], order=1, mode="nearest")
        profs.append(v)
        dv = ndimage.gaussian_filter1d(v, 2.0 / 0.25, order=1)  # sigma 2 px in 0.25 px steps
        noise = 1.4826 * float(np.median(np.abs(dv[-len(dv) // 4:] - np.median(dv[-len(dv) // 4:])))) + 1e-12
        # disc -> background going outward is a falling edge (a is normalised so the disc is +1)
        ext = [i for i in range(1, len(dv) - 1) if dv[i] < dv[i - 1] and dv[i] <= dv[i + 1] and -dv[i] >= 4 * noise]
        cands.append((ext, dv))
        amps.append(-dv[ext[-1]] if ext else 0.0)
    med_amp = float(np.median([x for x in amps if x > 0])) if any(x > 0 for x in amps) else 0.0
    drops = {"no_edge": 0, "outside": 0, "fit": 0, "slope": 0}
    for t, v, (ext, dv) in zip(th, profs, cands, strict=True):
        ext = [i for i in ext if -dv[i] >= 0.35 * med_amp]
        if not ext:
            drops["no_edge"] += 1
            continue
        i = ext[-1]
        re0 = r[i]
        # outside window must look like background
        o = (r >= re0 + 4) & (r <= re0 + 14)
        if o.any() and (abs(float(np.mean(v[o]))) > 3 * bg_std + 0.1 or float(np.std(v[o])) > 1.5 * bg_std + 0.05):
            drops["outside"] += 1
            continue
        win = (r >= re0 - 6) & (r <= re0 + 10)
        rw, vw = r[win], v[win]
        inn = (rw >= re0 - 6) & (rw <= re0 - 3)
        p0 = [float(np.median(vw[rw >= re0 + 4])) if (rw >= re0 + 4).any() else 0.0,
              float(np.median(vw[inn])) if inn.any() else 1.0, 0.0, re0, 1.0, 0.0, 0.0]
        span = abs(p0[1] - p0[0]) / 6
        try:
            fit = optimize.least_squares(lambda q, rw=rw, vw=vw: _model(rw, *q) - vw, p0,
                                         bounds=([-np.inf, -np.inf, -span - 1e-9, re0 - 3, 0.2, 0.0, -4.0],
                                                 [np.inf, np.inf, span + 1e-9, re0 + 3, 6.0, np.inf, 4.0]))
        except ValueError:
            drops["fit"] += 1
            continue
        B, L, m, re, s, _rim, _dr = fit.x
        if not fit.success or abs(re - re0) > 2 or not (0.3 <= s <= 5) or (L - B) < 5 * bg_std / 3:
            drops["fit"] += 1
            continue
        if abs(abs(m) - span) < 1e-3 * max(span, 1e-9) and span > 0:
            drops["slope"] += 1
            continue
        xs_out.append(d.x + re * math.cos(t))
        ys_out.append(d.y + re * math.sin(t))
        sig.append(s)
        re_list.append(re)
    return np.array(xs_out), np.array(ys_out), {"drops": drops, "sigma_px": float(np.median(sig)) if sig else math.nan}


def fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Algebraic (Kasa) start, geometric least squares, MAD rejection up to 3 rounds."""
    keep = np.ones(len(x), bool)
    xc = yc = r = float("nan")
    for _ in range(4):
        xk, yk = x[keep], y[keep]
        A = np.stack([xk, yk, np.ones_like(xk)], 1)
        b = xk * xk + yk * yk
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
        xc, yc = c[0] / 2, c[1] / 2
        r = math.sqrt(max(c[2] + xc * xc + yc * yc, 1e-9))
        sol = optimize.least_squares(lambda q, xk=xk, yk=yk: np.hypot(xk - q[0], yk - q[1]) - q[2], [xc, yc, r])
        xc, yc, r = sol.x
        res = np.hypot(x - xc, y - yc) - r
        mad = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        new = np.abs(res) <= max(3 * mad, 1.5)
        if (new == keep).all():
            break
        keep = new
    return float(xc), float(yc), float(r), keep


def measure_disc(img: np.ndarray, coarse: Disc | None = None, n_rays: int = 720) -> Disc | None:
    """Circle fit to n_rays rim rays (each an erf fit, ~4 ms: the solver's main CPU cost)."""
    d = coarse or coarse_disc(img)
    if d is None:
        return None
    x, y, diag = rim_rays(img, d, n_rays)
    if len(x) < 20:
        d.notes.append(f"only {len(x)} rim points")
        return d if len(x) == 0 else None
    xc, yc, r, keep = fit_circle(x, y)
    res = np.hypot(x - xc, y - yc) - r
    ang = np.sort(np.degrees(np.arctan2(y[keep] - yc, x[keep] - xc)) % 360)
    gaps = np.diff(np.concatenate([ang, ang[:1] + 360]))
    out = Disc(xc, yc, r, float(np.sqrt(np.mean(res[keep] ** 2))), int(keep.sum()), float(gaps.max()),
               bright=d.bright, sigma_px=diag.get("sigma_px", math.nan))
    out.r_prof = _profile_radius(img, out)
    out.notes.append(f"drops {diag.get('drops')}")
    return out


def _profile_radius(img: np.ndarray, d: Disc) -> float:
    """Second estimator: azimuthal average about the fitted centre, same erf model (section 3.4 step 5)."""
    a = np.asarray(img, np.float64)
    yy, xx = np.indices(a.shape)
    rr = np.hypot(xx - d.x, yy - d.y)
    sel = (rr > d.r - 20) & (rr < d.r + 20)
    if sel.sum() < 100:
        return math.nan
    b = ((rr[sel] - (d.r - 20)) / 0.25).astype(int)
    s = np.bincount(b, weights=a[sel])
    c = np.bincount(b)
    ok = c > 0
    rb = (np.arange(len(s)) * 0.25 + (d.r - 20))[ok]
    v = s[ok] / c[ok]
    if not d.bright:
        v = -v
    lo, hi = float(np.median(v[rb > d.r + 8])), float(np.median(v[(rb < d.r - 3) & (rb > d.r - 8)]))
    span = abs(hi - lo) / 6
    win = (rb >= d.r - 6) & (rb <= d.r + 10)
    try:
        fit = optimize.least_squares(lambda q: _model(rb[win], *q) - v[win], [lo, hi, 0.0, d.r, 1.0, 0.0, 0.0],
                                     bounds=([-np.inf, -np.inf, -span - 1e-9, d.r - 3, 0.2, 0.0, -4.0],
                                             [np.inf, np.inf, span + 1e-9, d.r + 3, 6.0, np.inf, 4.0]))
        return float(fit.x[3])
    except ValueError:
        return math.nan
