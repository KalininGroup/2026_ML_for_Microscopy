# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver for ``try-hunt-cone-angle`` (Pillar taper, specimen 'metalens').

Brief: measure the angle between the pillar sidewall and the vertical [rad] in the test area beside the metalens.
Pillars are 0.6 um tall; max relative error 10 %; 1200 s, 420 actions, 3 answers. Stage off centre / tilted /
rotated, column misaligned, out of focus, dust, automatic corrections off. Answer: ``submit(value=angle_rad)``.

The scored challenge ``hunt-cone-angle`` is NEVER touched: the practice id is hard-coded and every write goes through
hunt_common.SafeSession (verified practice / sandbox only). Without ``--submit-practice`` it measures and reports only.

Method
------
Top-down at zero stage tilt a tapered pillar (truncated cone) shows its top disc (radius r_t) and the sidewall as a
ring out to the foot radius r_b:  tan(theta) = (r_b - r_t) / h,  h = 0.6 um.
  1. Column: (optional) low kV first (default 1 kV: an insulator such as an uncoated metalens does not charge near
     its E2 point, 'coat' is locked; low kV also gives a small interaction volume = crisp pillar edges), geometry reset
     (tilt/rot/srot/beam shift = 0, focus = stage wd), gun + aperture alignment from the panel meters (hunt_common).
  2. Survey at ~100x: the metalens is the big bright disc, the test area a bright filled square next to it
     (sandbox 2026-12-17: lens ~330 um, square ~60 um, ~260 um beside the lens). Connected-component shape tests
     (fill ratio, aspect) reject the cross fiducials and dust.
  3. Zoom ladder onto the square (hunt_common.goto_and_zoom, re-detection each <= 2.5x step), coarse focus bracket.
  4. Pillar-scale ladder at the square centre: zoom x2.5 until the lattice pitch is resolved (autocorrelation peak
     >= 14 px), refocus every >= 4x of magnification (symmetric brackets, curves logged).
  5. Pillar centres by a radial-symmetry vote (polarity free), radial profiles in 16 sectors, coarse size -> the
     measurement magnification puts the sidewall ring at >= ~14 px (pillar radius <= 220 px).
  6. Fine focus bracket (+-3 depth steps, 2 frames per point, robust parabola) + one stig bracket pass with refocus.
  7. Measurement on several frames / stage positions: per pillar, the sector-median radial profile is fitted with a
     BLUR-AWARE model  top level | ring (linear) | substrate, each edge an erf step of common width sigma
     (variable projection: levels by linear least squares, r_t / r_b / sigma by grid search + Nelder-Mead). The
     edge positions are therefore half-level crossings corrected for blur (checked on synthetic blurred cones in
     tests/test_cone_angle.py). Per-sector fits give the centre refinement and a quality figure.
  8. Robust combination: per-pillar angles, outliers (dust, defects, partial pillars) rejected by MAD, median,
     standard error; checks (pillars, spread, ring px, charging) before any answer.

Spyder:
    %run hunt_cone_angle.py                    # measure, no answer
    %run hunt_cone_angle.py --submit-practice  # + one answer
    %run hunt_cone_angle.py --sandbox          # unscored sandbox
Logs: hunt_runs/cone_angle/ (log.txt, summary.json, PNGs).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRACTICE_ID = 'try-hunt-cone-angle'
TASK = 'cone_angle'
PILLAR_H = 0.6e-6          # [m] given in the brief
# fix2: the measurement is the LATTICE FOLD (cell_average: every pillar of the frame folded onto one cell at 1/64
# cell sampling = sub-pixel super-resolution), so the ring needs only ~2.5 native px, not 10-20 px; this keeps the
# measurement at 3000-8000x where an insulator does not charge (15-45 kx frames charged and were unusable).
RING_TARGET_PX = 2.5       # sidewall ring width [px] wanted at the measurement magnification (fold)
MEAS_MAG_CAP = 8000.0      # never measure above this (dose / charging; fold makes more unnecessary)
MEAS_PITCH_MIN_PX = 12.0   # lattice must stay well resolved for the fold
MEAS_PITCH_MAX_PX = 1024.0 / 10.0   # >= ~10 pitches across = >= ~70 pillars per fold
SIGMA_MAX_PX = 1.5         # largest fold blur sigma [px] accepted for an answer
MEAS_FRAMES = 4            # slow frames folded independently (frame-to-frame spread = honest error bar)
R_MAX_PX = 120.0           # (legacy per-pillar path only)
R_MIN_PX = 45.0            # (legacy per-pillar path only)
MIN_PILLARS = 4
LADDER_PITCH_PX = 32.0    # pitch at which the coarse pillar size is measured (foot radius >~ 8 px)
TARGET_PILLARS = 10

_HELPERS = ('hunt_common', 'hunt_particle_find', 'proposals', 'scan_detect', 'focus', 'mapping_zoom', 'zoom_final',
            'align_column', 'rank_real', 'dark_fake', 'focus_edge')


def purge_helpers():
    """Drop cached helper modules so %run in a long-lived Spyder console uses the files on disk."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPERS or name.startswith('proposals.'):
            sys.modules.pop(name, None)


# =====================================================================================================================
# image-analysis core (numpy only, no instrument)
# =====================================================================================================================

def box_blur(a, r):
    a = np.asarray(a, np.float64)
    r = int(r)
    if r <= 0:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def erf(x):
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), vectorised."""
    x = np.asarray(x, np.float64)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-a * a)
    return s * y


def step_up(r, e, sigma):
    """0 -> 1 blurred step at radius e (Gaussian blur sigma)."""
    return 0.5 * (1.0 + erf((np.asarray(r) - e) / (math.sqrt(2.0) * max(sigma, 1e-3))))


def native_view(img):
    """Low scan resolutions come back block-repeated on the 1024 x 768 grid. Block edges look like a fine lattice and
    like anisotropic sharpness, so every analysis runs on one sample per block. Returns (array, step)."""
    a = np.asarray(img)
    for st in (8, 4, 2):
        n = 8 * st
        if a.shape[0] >= n and a.shape[1] >= n:
            b = a[:n, :n].reshape(8, st, 8, st)
            if np.array_equal(b, np.broadcast_to(b[:, :1, :, :1], b.shape)) and a[:, ::st].shape[1] > 16:
                b2 = a[-n:, -n:].reshape(8, st, 8, st)
                if np.array_equal(b2, np.broadcast_to(b2[:, :1, :, :1], b2.shape)):
                    return a[::st, ::st], st
    return a, 1


# ---- connected components (no scipy) ----------------------------------------------------------------------------------

def label_components(mask, min_area=1):
    """4-connected components of a boolean image. Returns list of dicts (area, bbox, cx, cy, ys, xs)."""
    m = np.asarray(mask, bool)
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    out = []
    ys0, xs0 = np.nonzero(m)
    cur = 0
    for y0, x0 in zip(ys0, xs0):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            if y > 0 and m[y - 1, x] and not lab[y - 1, x]:
                lab[y - 1, x] = cur
                stack.append((y - 1, x))
            if y < h - 1 and m[y + 1, x] and not lab[y + 1, x]:
                lab[y + 1, x] = cur
                stack.append((y + 1, x))
            if x > 0 and m[y, x - 1] and not lab[y, x - 1]:
                lab[y, x - 1] = cur
                stack.append((y, x - 1))
            if x < w - 1 and m[y, x + 1] and not lab[y, x + 1]:
                lab[y, x + 1] = cur
                stack.append((y, x + 1))
        if len(pts) < min_area:
            continue
        p = np.array(pts)
        ys, xs = p[:, 0], p[:, 1]
        out.append(dict(area=len(pts), bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                        cx=float(xs.mean()), cy=float(ys.mean()), ys=ys, xs=xs))
    return out


def otsu(values, bins=256):
    v = np.asarray(values, np.float64).ravel()
    lo, hi = np.percentile(v, (0.5, 99.5))
    if hi <= lo:
        return float(lo)
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    p = hist / max(hist.sum(), 1)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * c)
    mt = m0[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mt * w0 - m0) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = 0
    return float(c[int(np.argmax(sb))])


def find_lens_and_square(img, pixel, down=2, log=None):
    """Bright metalens disc + bright filled square (test area) in a low-mag frame.

    Returns dict(lens=(u, v, diam_px) | None, squares=[(u, v, side_px, score)...], square=best | None) in full-res
    pixels. Shape tests: lens fill ratio ~ pi/4 and round; square fill > 0.8, aspect 0.7..1.4, side 25..200 um and
    (with a lens) 0.08..0.45 lens diameters, centre within 1.6 lens diameters of the lens centre."""
    a = np.asarray(img, np.float64)
    a = a[:a.shape[0] // down * down, :a.shape[1] // down * down]
    a = a.reshape(a.shape[0] // down, down, a.shape[1] // down, down).mean(axis=(1, 3))
    s = box_blur(a, 2)
    thr = otsu(s)
    bg = float(np.median(s[s < thr])) if (s < thr).any() else float(np.median(s))
    hi = float(np.percentile(s, 99.5))
    pix = float(pixel) * down
    lens, squares = None, []
    # several levels: the test area can be dimmer than the lens (fill factor of the pillar array)
    for thr_k in (thr, bg + 0.5 * (thr - bg), bg + 0.3 * (hi - bg)):
        comps = label_components(s > thr_k, min_area=12)
        for c in comps:
            x0, y0, x1, y1 = c['bbox']
            bw, bh = x1 - x0, y1 - y0
            touches = x0 <= 1 or y0 <= 1 or x1 >= s.shape[1] - 1 or y1 >= s.shape[0] - 1
            fill = c['area'] / float(bw * bh)
            asp = bw / float(bh)
            d_m = math.sqrt(c['area'] / math.pi) * 2 * pix
            if not touches and 0.65 <= fill <= 0.86 and 0.8 <= asp <= 1.25 and d_m >= 80e-6:
                if lens is None or c['area'] > lens[3]:
                    lens = (c['cx'], c['cy'], 0.5 * (bw + bh), c['area'])
            side_m = math.sqrt(c['area']) * pix
            if not touches and fill >= 0.8 and 0.7 <= asp <= 1.4 and 25e-6 <= side_m <= 200e-6:
                if any(math.hypot(c['cx'] - q[0], c['cy'] - q[1]) < 3 for q in squares):
                    continue
                contrast = float(s[c['ys'], c['xs']].mean() - bg)
                squares.append([c['cx'], c['cy'], math.sqrt(c['area']), fill, contrast])
    out = dict(lens=None, squares=[], square=None, threshold=thr)
    if lens is not None:
        out['lens'] = (lens[0] * down + (down - 1) / 2, lens[1] * down + (down - 1) / 2, lens[2] * down)
    good = []
    for cx, cy, side, fill, contrast in squares:
        u, v, sd = cx * down + (down - 1) / 2, cy * down + (down - 1) / 2, side * down
        score = fill + 0.002 * sd                   # no lens in view: prefer the larger filled square
        if out['lens'] is not None:
            lu, lv, ld = out['lens']
            dist = math.hypot(u - lu, v - lv)
            if not (0.06 * ld <= sd <= 0.45 * ld) or dist > 1.6 * ld or dist < 0.5 * ld:
                continue
            score = fill - 0.2 * dist / ld
        good.append((u, v, sd, score))
    good.sort(key=lambda t: -t[3])
    out['squares'] = good
    out['square'] = good[0] if good else None
    return out


# ---- lattice pitch ---------------------------------------------------------------------------------------------------

def lattice_pitch(img, crop=512, min_lag=5.0, max_lag=None, min_ratio=100.0):
    """Nearest-neighbour period [px] of a pillar array from the POWER SPECTRUM of a windowed centre crop (a lattice
    of many periods gives sharp peaks thousands of times above the median even in shot-noise-dominated frames; the
    earlier autocorrelation peak test missed clear lattices). The fundamental = the lowest-frequency strong peak.
    Returns dict(pitch, strength 0..1 (log peak ratio / 5), ratio, vec (period vector px), two_d) or None."""
    a0, st = native_view(img)
    if st > 1:
        r = lattice_pitch(a0, crop=crop // st, min_lag=min_lag, max_lag=max_lag / st if max_lag else None,
                          min_ratio=min_ratio)
        if r:
            r = dict(r, pitch=r['pitch'] * st, vec=(r['vec'][0] * st, r['vec'][1] * st), step=st)
            for kk in ('k1', 'k2'):
                if kk in r:
                    r[kk] = (r[kk][0] / st, r[kk][1] / st)
        return r
    a = np.asarray(a0, np.float64)
    h, w = a.shape
    c = int(min(crop, h, w))
    c -= c % 2
    y0, x0 = (h - c) // 2, (w - c) // 2
    a = a[y0:y0 + c, x0:x0 + c]
    a = a - box_blur(a, 24)
    win = np.outer(np.hanning(c), np.hanning(c))
    P = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    yy, xx = np.mgrid[0:c, 0:c]
    ky, kx = yy - c // 2, xx - c // 2
    kr = np.hypot(kx, ky)
    max_lag = max_lag or 0.45 * c
    band = (kr >= c / max_lag) & (kr <= c / min_lag)
    med = float(np.median(P[band])) + 1e-30
    # scan-line streaks (charging) put power on the kx = 0 column: drop it only when it is ridge-like
    colm = band & (kx == 0)
    if colm.any() and float(np.median(P[colm])) > 20 * med:
        band &= (kx != 0)
    if not band.any():
        return None
    Pm = np.where(band, P, 0.0)
    loc = np.ones_like(Pm, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                loc &= Pm >= np.roll(np.roll(Pm, dy, 0), dx, 1)
    pk = loc & band & (Pm > 0)
    ys, xs = np.nonzero(pk)
    if len(ys) == 0:
        return None
    vals = Pm[ys, xs]
    top = float(vals.max())
    ratio = top / med
    if ratio < min_ratio:
        return None
    strong = vals >= 0.25 * top
    kys, kxs = ky[ys[strong], xs[strong]].astype(float), kx[ys[strong], xs[strong]].astype(float)
    krs = np.hypot(kxs, kys)
    j = int(np.argmin(krs))
    # sub-bin peak: power-weighted centroid in 3x3
    y_, x_ = ys[strong][j], xs[strong][j]
    sl = P[y_ - 1:y_ + 2, x_ - 1:x_ + 2]
    if sl.shape == (3, 3):
        wgt = sl / sl.sum()
        fy = float((wgt * ky[y_ - 1:y_ + 2, x_ - 1:x_ + 2]).sum())
        fx = float((wgt * kx[y_ - 1:y_ + 2, x_ - 1:x_ + 2]).sum())
    else:
        fy, fx = float(kys[j]), float(kxs[j])
    fk = math.hypot(fx, fy)
    pitch = c / fk
    k1 = np.array([kxs[j], kys[j]])
    two_d = False
    k2v = None

    def centroid(y_, x_):
        sl_ = P[y_ - 1:y_ + 2, x_ - 1:x_ + 2]
        if sl_.shape != (3, 3):
            return float(kx[y_, x_]), float(ky[y_, x_])
        w_ = sl_ / sl_.sum()
        return float((w_ * kx[y_ - 1:y_ + 2, x_ - 1:x_ + 2]).sum()), float((w_ * ky[y_ - 1:y_ + 2, x_ - 1:x_ + 2]).sum())
    order = np.argsort(krs)
    for i2 in order:
        kx2, ky2, kr2 = kxs[i2], kys[i2], krs[i2]
        if kr2 <= 1.8 * krs[j] and abs(k1[0] * ky2 - k1[1] * kx2) / (krs[j] * kr2 + 1e-9) > 0.5:
            two_d = True
            k2v = centroid(ys[strong][i2], xs[strong][i2])
            break
    out = dict(pitch=float(pitch), strength=float(min(1.0, math.log10(ratio) / 5.0)), ratio=float(ratio),
               vec=(float(c * fx / fk ** 2), float(c * fy / fk ** 2)), two_d=two_d,
               k1=(fx / c, fy / c))                      # cycles per pixel
    if k2v is not None:
        out['k2'] = (k2v[0] / c, k2v[1] / c)
    return out


def directional_energies(img, roi=None, smooth=1):
    """Mean squared differences along 0, 45, 90, 135 degrees of a lightly smoothed crop, / mean^2."""
    a = np.asarray(img, np.float64)
    if roi is not None:
        x0, y0, x1, y1 = [int(round(t)) for t in roi]
        a = a[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    a, st = native_view(a)
    a = box_blur(np.asarray(a, np.float64), max(0, int(round(smooth / st))) if st > 1 else smooth)
    m2 = float(np.mean(a)) ** 2 + 1e-9
    e0 = float(np.mean(np.diff(a, axis=1) ** 2)) / m2
    e90 = float(np.mean(np.diff(a, axis=0) ** 2)) / m2
    e45 = float(np.mean((a[1:, 1:] - a[:-1, :-1]) ** 2)) / m2 / 2
    e135 = float(np.mean((a[1:, :-1] - a[:-1, 1:]) ** 2)) / m2 / 2
    return np.array([e0, e45, e90, e135])


def iso_metric(roi=None, smooth=1):
    """Sharpness that punishes astigmatism: the SMALLEST of the four directional gradient energies (a line focus is
    sharp across and blurred along; only a round probe makes all four high). Higher = better."""
    def m(img, ro=None):
        e = directional_energies(img, roi, smooth)
        return float(e.min())
    return m


def anisotropy(img, roi=None, smooth=1):
    """(max - min) / (max + min) of the directional energies: ~0 for round pillars and a round probe, -> 1 for
    stripes (strong astigmatism)."""
    e = directional_energies(img, roi, smooth)
    return float((e.max() - e.min()) / (e.max() + e.min() + 1e-30))


# ---- pillar centres (radial symmetry vote) --------------------------------------------------------------------------

def symmetry_centres(img, r_min, r_max, n_max=60, min_sep=None, border=0.0, smooth=1):
    """Centres of round objects by a gradient vote (fast radial symmetry, both polarities). Returns [(u, v, score)]."""
    a = box_blur(img, smooth)
    gy, gx = np.gradient(a)
    mag = np.hypot(gx, gy)
    h, w = a.shape
    thr = np.percentile(mag, 92)
    ys, xs = np.nonzero(mag > thr)
    if len(ys) > 60000:
        k = np.random.default_rng(0).choice(len(ys), 60000, replace=False)
        ys, xs = ys[k], xs[k]
    ux, uy = gx[ys, xs] / mag[ys, xs], gy[ys, xs] / mag[ys, xs]
    wgt = np.log1p(mag[ys, xs] / thr)
    acc = np.zeros((h, w))
    radii = np.linspace(max(1.5, r_min), max(r_min + 1, r_max), 10)
    for r in radii:
        for sgn in (1.0, -1.0):
            px = np.round(xs + sgn * r * ux).astype(int)
            py = np.round(ys + sgn * r * uy).astype(int)
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            np.add.at(acc, (py[ok], px[ok]), wgt[ok])
    acc = box_blur(acc, max(1, int(round(0.08 * (r_min + r_max)))))
    min_sep = min_sep or max(3.0, 1.2 * r_min)
    out = []
    flat = np.argsort(acc.ravel())[::-1]
    taken = []
    floor = acc.max() * 0.15
    for idx in flat[:200000]:
        v = acc.flat[idx]
        if v < floor or len(out) >= n_max:
            break
        y, x = divmod(int(idx), w)
        if x < border or y < border or x > w - 1 - border or y > h - 1 - border:
            continue
        if any((x - tx) ** 2 + (y - ty) ** 2 < min_sep ** 2 for tx, ty in taken):
            continue
        taken.append((x, y))
        out.append((float(x), float(y), float(v)))
    return out


# ---- radial profiles ------------------------------------------------------------------------------------------------

def bilinear(img, x, y):
    a = np.asarray(img, np.float64)
    h, w = a.shape
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy) + a[y0 + 1, x0] * (1 - fx) * fy
            + a[y0 + 1, x0 + 1] * fx * fy)


def polar_profiles(img, cx, cy, r_max, n_sect=16, per_sect=8, dr=0.5):
    """Sector profiles I(r): (r [n], prof [n_sect, n] (NaN where off-image), angles [n_sect])."""
    h, w = np.asarray(img).shape
    r = np.arange(0.0, r_max + 1e-9, dr)
    n_ang = n_sect * per_sect
    ang = (np.arange(n_ang) + 0.5) * 2 * math.pi / n_ang
    X = cx + np.cos(ang)[:, None] * r[None, :]
    Y = cy + np.sin(ang)[:, None] * r[None, :]
    inside = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
    V = bilinear(img, X, Y)
    V[~inside] = np.nan
    V = V.reshape(n_sect, per_sect, len(r))
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            prof = np.nanmean(V, axis=1)
            bad = np.isnan(V).any(axis=1)
    prof[bad] = np.nan
    sect_ang = (np.arange(n_sect) + 0.5) * 2 * math.pi / n_sect
    return r, prof, sect_ang


# ---- blur-aware ring model fit ---------------------------------------------------------------------------------------

def _design(r, rt, rb, sigma, slope=True):
    St = step_up(r, rt, sigma)
    Sb = step_up(r, rb, sigma)
    band = np.clip(St - Sb, 0, None)
    if not slope:
        return np.column_stack([1.0 - St, band, Sb])
    x = (r - 0.5 * (rt + rb)) / max(rb - rt, 1.0)
    return np.column_stack([1.0 - St, band, band * x, Sb])


def _vp_cost(r, y, rt, rb, sigma, wts=None, slope=True):
    if not (0 <= rt < rb and 0.2 <= sigma <= 0.5 * r[-1]):
        return np.inf, None
    X = _design(r, rt, rb, sigma, slope)
    if wts is not None:
        X, y = X * wts[:, None], y * wts
    k = X.shape[1]
    G = X.T @ X + 1e-9 * np.eye(k) * (np.trace(X.T @ X) / k + 1e-12)
    coef = np.linalg.solve(G, X.T @ y)
    res = y - X @ coef
    if not slope:
        coef = np.array([coef[0], coef[1], 0.0, coef[2]])
    return float(res @ res), coef


def nelder_mead(f, x0, steps, n_iter=200, tol=1e-6):
    n = len(x0)
    pts = [np.asarray(x0, float)]
    for i in range(n):
        p = np.asarray(x0, float).copy()
        p[i] += steps[i]
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(n_iter):
        o = np.argsort(vals)
        pts, vals = [pts[i] for i in o], [vals[i] for i in o]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-12) and np.isfinite(vals[-1]):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def coarse_ring_fit(r, y, sigmas=(1.0, 2.5, 5.0), r_lo=0.0, step=1.0, min_ring=1.0):
    """Exhaustive (r_t, r_b) grid (``step`` px) for a few sigmas; levels top / ring / substrate (no ring slope) by
    least squares in the basis {1, S_t, S_b}. All pair sums come from S @ S.T, so the grid costs one matrix product."""
    m = np.isfinite(y)
    r, y = r[m], y[m]
    if len(r) < 12:
        return None
    edges = np.arange(r_lo, r[-1] - 2.0, step)
    if len(edges) < 3:
        return None
    ti, bi = np.triu_indices(len(edges), k=max(1, int(round(min_ring / step))))
    n = float(len(r))
    sy, yy = float(y.sum()), float(y @ y)
    best = None
    for sg in sigmas:
        S = step_up(r[None, :], edges[:, None], sg)                      # [E, N]
        M = S @ S.T
        s1 = S.sum(axis=1)
        sYy = S @ y
        G = np.empty((len(ti), 3, 3))
        G[:, 0, 0] = n
        G[:, 0, 1] = G[:, 1, 0] = s1[ti]
        G[:, 0, 2] = G[:, 2, 0] = s1[bi]
        G[:, 1, 1] = M[ti, ti]
        G[:, 1, 2] = G[:, 2, 1] = M[ti, bi]
        G[:, 2, 2] = M[bi, bi]
        G += 1e-9 * n * np.eye(3)[None]
        bvec = np.stack([np.full(len(ti), sy), sYy[ti], sYy[bi]], axis=1)
        coef = np.linalg.solve(G, bvec[..., None])[..., 0]
        cost = yy - np.einsum('pi,pi->p', coef, bvec)
        k = int(np.argmin(cost))
        if best is None or cost[k] < best[0]:
            best = (float(cost[k]), float(edges[ti[k]]), float(edges[bi[k]]), float(sg))
    return dict(cost=best[0], rt=best[1], rb=best[2], sigma=best[3])


def fit_ring(r, y, init=None, r_lo=0.0, n_iter=300):
    """Blur-aware fit of a sector / median radial profile.

    Model: top level (r < r_t) | ring a + b x (r_t..r_b) | substrate (r > r_b), each edge an erf step of common
    width sigma. Returns dict(rt, rb, sigma, levels(top, ring, ring_slope, sub), rms, contrast_in, contrast_out, ok)."""
    r = np.asarray(r, float)
    y = np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < 12:
        return dict(ok=False, reason='too few samples')
    r, y = r[m], y[m]
    if init is None:
        c = coarse_ring_fit(r, y, r_lo=r_lo)
        if c is None:
            return dict(ok=False, reason='coarse fit failed')
        init = (c['rt'], c['rb'], c['sigma'])
    rt0, rb0, sg0 = init
    n = len(r)
    fits = []
    for slope in (False, True):
        def f(p, slope=slope):
            return _vp_cost(r, y, p[0], p[1], math.exp(p[2]), slope=slope)[0]
        p, cost = nelder_mead(f, [rt0, rb0, math.log(max(sg0, 0.3))], [1.0, 1.0, 0.3], n_iter=n_iter, tol=1e-7)
        if np.isfinite(cost):
            # BIC: a ring-brightness slope must pay for itself (it trades against the edge positions when blurred)
            bic = n * math.log(max(cost, 1e-300) / n) + (6 + slope) * math.log(n)
            fits.append((bic, slope, p))
    if not fits:
        return dict(ok=False, reason='fit diverged')
    bic, slope, p = min(fits, key=lambda t: t[0])
    rt, rb, sg = float(p[0]), float(p[1]), float(math.exp(p[2]))
    cst, coef = _vp_cost(r, y, rt, rb, sg, slope=slope)
    if coef is None:
        return dict(ok=False, reason='fit diverged')
    top, ring, slope, sub = (float(v) for v in coef)
    rms = math.sqrt(cst / len(r))
    noise = float(np.median(np.abs(np.diff(y)))) / 0.954 + 1e-12   # robust point noise (diff of iid / sqrt2 * MAD)
    ring_at_t = ring - 0.5 * slope
    ring_at_b = ring + 0.5 * slope
    return dict(ok=True, rt=rt, rb=rb, sigma=sg, ring_px=rb - rt, slope_model=bool(slope), top=top, ring=ring, ring_slope=slope, sub=sub,
                rms=rms, noise=noise, contrast_in=(ring_at_t - top) / noise, contrast_out=(ring_at_b - sub) / noise)


def refine_centre(img, cx, cy, rb, r_max, n_sect=16, init=None):
    """Recentre on a pillar from per-sector outer-edge radii: r_b(phi) = R + dx cos + dy sin."""
    r, prof, ang = polar_profiles(img, cx, cy, r_max, n_sect=n_sect)
    rbs, ok = [], []
    for k in range(n_sect):
        if np.isnan(prof[k]).mean() > 0.2:
            continue
        fr = fit_ring(r, prof[k], init=init, n_iter=120)
        if fr.get('ok') and abs(fr['rb'] - rb) < 0.35 * rb + 4:
            rbs.append(fr['rb'])
            ok.append(ang[k])
    if len(rbs) < 6:
        return cx, cy, None
    A = np.column_stack([np.ones(len(ok)), np.cos(ok), np.sin(ok)])
    sol = np.linalg.lstsq(A, np.array(rbs), rcond=None)[0]
    return cx + float(sol[1]), cy + float(sol[2]), float(sol[0])


def measure_pillar(img, cx, cy, r_guess=None, r_lim=None, n_sect=16, n_recentre=2):
    """Fit one pillar. ``r_lim``: largest radius sampled (stay inside the gap to the neighbours).
    Returns dict(u, v, rt, rb, sigma, ring_px, sector_rt[], sector_rb[], quality...) or dict(ok=False)."""
    h, w = np.asarray(img).shape
    r_lim = float(r_lim or (1.8 * r_guess if r_guess else 100))
    r, prof, ang = polar_profiles(img, cx, cy, r_lim, n_sect=n_sect)
    good = np.isnan(prof).mean(axis=1) < 0.05
    if good.sum() < n_sect // 2:
        return dict(ok=False, reason='pillar too close to the frame edge', u=cx, v=cy)
    med = np.nanmedian(prof[good], axis=0)
    fr = fit_ring(r, med)
    if not fr.get('ok'):
        return dict(ok=False, reason=fr.get('reason'), u=cx, v=cy)
    for _ in range(n_recentre):
        nx, ny, _R = refine_centre(img, cx, cy, fr['rb'], r_lim, n_sect=n_sect, init=(fr['rt'], fr['rb'], fr['sigma']))
        moved = math.hypot(nx - cx, ny - cy)
        if moved > 0.3 * fr['rb'] + 3:
            break
        cx, cy = nx, ny
        r, prof, ang = polar_profiles(img, cx, cy, r_lim, n_sect=n_sect)
        good = np.isnan(prof).mean(axis=1) < 0.05
        if good.sum() < n_sect // 2:
            return dict(ok=False, reason='edge after recentring', u=cx, v=cy)
        med = np.nanmedian(prof[good], axis=0)
        fr2 = fit_ring(r, med, init=(fr['rt'], fr['rb'], fr['sigma']))
        if fr2.get('ok'):
            fr = fr2
        if moved < 0.3:
            break
    srt, srb = [], []
    for k in np.nonzero(good)[0]:
        f = fit_ring(r, prof[k], init=(fr['rt'], fr['rb'], fr['sigma']), n_iter=120)
        if f.get('ok'):
            srt.append(f['rt'])
            srb.append(f['rb'])
    srt, srb = np.array(srt), np.array(srb)
    ring_s = srb - srt
    out = dict(ok=True, u=float(cx), v=float(cy), **{k: fr[k] for k in ('rt', 'rb', 'sigma', 'ring_px', 'top', 'ring',
                                                                        'ring_slope', 'sub', 'rms', 'noise',
                                                                        'contrast_in', 'contrast_out')})
    out['n_sect'] = int(len(srt))
    if len(srt) >= 4:
        out['sect_ring_med'] = float(np.median(ring_s))
        out['sect_ring_mad'] = float(1.4826 * np.median(np.abs(ring_s - np.median(ring_s))))
        out['sect_rb_mad'] = float(1.4826 * np.median(np.abs(srb - np.median(srb))))
    return out


def cell_average(img, lat, nbin=64, margin=0.0):
    """Fold a frame onto one lattice cell (fractional coordinates along k1, k2, median per bin: dust-proof), then
    rebuild a Cartesian patch of +-1 pitch around the cell origin at 1-px sampling. Every pillar of the frame adds to
    one high-SNR average pillar. Returns (patch, step) on the NATIVE grid (step = block size) or None."""
    if not lat or 'k2' not in lat:
        return None
    a, st = native_view(img)
    a = np.asarray(a, np.float64)
    k1 = np.array(lat['k1']) * st
    k2 = np.array(lat['k2']) * st
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    f1 = np.mod(xx * k1[0] + yy * k1[1], 1.0)
    f2 = np.mod(xx * k2[0] + yy * k2[1], 1.0)
    b1 = np.minimum((f1 * nbin).astype(int), nbin - 1)
    b2 = np.minimum((f2 * nbin).astype(int), nbin - 1)
    idx = (b1 * nbin + b2).ravel()
    vals = a.ravel()
    order = np.argsort(idx, kind='stable')
    idx_s, vals_s = idx[order], vals[order]
    starts = np.searchsorted(idx_s, np.arange(nbin * nbin))
    ends = np.searchsorted(idx_s, np.arange(nbin * nbin), side='right')
    cell = np.full(nbin * nbin, np.nan)
    for i in range(nbin * nbin):
        if ends[i] > starts[i]:
            cell[i] = np.median(vals_s[starts[i]:ends[i]])
    cell = cell.reshape(nbin, nbin)
    if np.isnan(cell).any():
        cell = np.where(np.isnan(cell), np.nanmedian(cell), cell)
    pitch = lat['pitch'] / st
    R = int(math.ceil(pitch))
    gy, gx = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
    g1 = np.mod(gx * k1[0] + gy * k1[1], 1.0) * nbin - 0.5
    g2 = np.mod(gx * k2[0] + gy * k2[1], 1.0) * nbin - 0.5
    i1 = np.floor(g1).astype(int)
    i2 = np.floor(g2).astype(int)
    t1, t2 = g1 - i1, g2 - i2
    i1a, i1b = np.mod(i1, nbin), np.mod(i1 + 1, nbin)
    i2a, i2b = np.mod(i2, nbin), np.mod(i2 + 1, nbin)
    patch = (cell[i1a, i2a] * (1 - t1) * (1 - t2) + cell[i1b, i2a] * t1 * (1 - t2) + cell[i1a, i2b] * (1 - t1) * t2
             + cell[i1b, i2b] * t1 * t2)
    return patch, st


def measure_cell(img, lat):
    """Average pillar from ``cell_average``: find the pillar centre (the most circular symmetry centre in the
    patch), fit the radial profile. Returns the measure_pillar dict in 1024-grid pixels (rt, rb, ring_px, sigma)."""
    r = cell_average(img, lat)
    if r is None:
        return dict(ok=False, reason='no 2-D lattice')
    patch, st = r
    pitch = lat['pitch'] / st
    n = patch.shape[0]
    # tile 3x3 periodic copies are already there (+-1 pitch); search centres in the middle cell only
    cands = symmetry_centres(patch, 0.1 * pitch, 0.48 * pitch, n_max=6, min_sep=0.3 * pitch, border=0.5 * pitch,
                             smooth=1)
    best = None
    for u, v, sc in cands:
        m = measure_pillar(patch, u, v, r_guess=None, r_lim=0.5 * pitch * 0.97)
        if m.get('ok') and m['ring_px'] > 0.3 and (best is None or abs(m.get('contrast_out', 0)) + abs(
                m.get('contrast_in', 0)) > abs(best.get('contrast_out', 0)) + abs(best.get('contrast_in', 0))):
            best = m
    if best is None:
        return dict(ok=False, reason='no pillar in the cell average')
    for k in ('rt', 'rb', 'ring_px', 'sigma'):
        best[k] = best[k] * st
    best['step'] = st
    return best


def measure_frame(img, pixel, pitch_px=None, r_guess=None, max_pillars=12, log=None):
    """Detect and fit pillars in one frame. ``pitch_px`` (lattice) or ``r_guess`` (foot radius px) set the scale.
    Returns dict(pillars=[...ok fits...], rejected=[...], pixel)."""
    a0, st = native_view(img)
    if st > 1:
        res = measure_frame(a0, float(pixel) * st, pitch_px=pitch_px / st if pitch_px else None,
                            r_guess=r_guess / st if r_guess else None, max_pillars=max_pillars, log=log)
        for p in res['pillars'] + res['rejected']:
            for k in ('u', 'v'):
                if p.get(k) is not None:
                    p[k] = p[k] * st + (st - 1) / 2.0
            for k in ('rt', 'rb', 'ring_px', 'sigma'):
                if p.get(k) is not None:
                    p[k] = p[k] * st
            p['step'] = st
        res['pixel'], res['step'] = float(pixel), st
        return res
    a = np.asarray(a0, np.float64)
    h, w = a.shape
    if r_guess:
        r_min, r_max = 0.5 * r_guess, 1.3 * r_guess
    elif pitch_px:
        r_min, r_max = 0.1 * pitch_px, 0.48 * pitch_px
    else:
        r_min, r_max = 8.0, 200.0
    if pitch_px:
        r_lim = 0.5 * pitch_px * 0.97
        if r_guess:
            r_lim = max(min(r_lim, 1.9 * r_guess), 1.15 * r_guess)
    else:
        r_lim = 1.7 * (r_guess or r_max)
    border = 0.6 * (r_guess or r_max)
    cands = symmetry_centres(a, r_min, r_max, n_max=max_pillars * 3,
                             min_sep=0.6 * (pitch_px or 2 * (r_guess or r_max)), border=border,
                             smooth=max(1, int(round(0.03 * (r_guess or r_max)))))
    pillars, rejected = [], []
    for u, v, sc in cands:
        if len(pillars) >= max_pillars:
            break
        m = measure_pillar(a, u, v, r_guess=r_guess, r_lim=r_lim)
        if m.get('ok'):
            m['vote'] = sc
            if any(math.hypot(m['u'] - p['u'], m['v'] - p['v']) < 0.5 * m['rb'] for p in pillars):
                continue
            pillars.append(m)
        else:
            rejected.append(m)
    return dict(pillars=pillars, rejected=rejected, pixel=float(pixel), r_lim=r_lim)


def pillar_angle(rt_m, rb_m, h=PILLAR_H):
    return math.atan2(rb_m - rt_m, h)


def robust_stats(x):
    x = np.asarray(x, float)
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    return med, mad


def combine(pillar_list, h=PILLAR_H, k_out=3.0, min_contrast=3.0):
    """Per-pillar angles -> answer. Each item needs rt, rb (px) and pixel [m]. Rejects poor fits and MAD outliers
    (dust, defects, missing / broken pillars). Returns dict(angle, se, rel_se, n, n_rejected, angles, ...)."""
    rows = []
    rej = []
    for p in pillar_list:
        why = None
        if not p.get('ok'):
            why = p.get('reason', 'fit failed')
        elif abs(p.get('contrast_out', 0)) < min_contrast and abs(p.get('contrast_in', 0)) < min_contrast:
            why = 'no ring contrast'
        elif p.get('ring_px', 0) <= 0.3:
            why = 'no ring'
        elif p.get('sect_ring_mad') is not None and p['sect_ring_mad'] > 0.35 * p['ring_px'] + 1.5:
            why = 'sectors disagree (dust / defect / not round)'
        if why:
            rej.append(dict(u=p.get('u'), v=p.get('v'), why=why))
            continue
        pix = float(p['pixel'])
        rows.append(dict(u=p['u'], v=p['v'], frame=p.get('frame'), rt=p['rt'] * pix, rb=p['rb'] * pix,
                         angle=pillar_angle(p['rt'] * pix, p['rb'] * pix, h), ring_px=p['ring_px'],
                         sigma_px=p['sigma']))
    if not rows:
        return dict(ok=False, reason='no usable pillar', n=0, rejected=rej)
    for key in ('rb', 'rt', 'angle'):
        vals = np.array([r_[key] for r_ in rows])
        med, mad = robust_stats(vals)
        tol = k_out * max(mad, 0.02 * abs(med), 1e-12)
        keep = []
        for r_ in rows:
            if abs(r_[key] - med) <= tol:
                keep.append(r_)
            else:
                rej.append(dict(u=r_['u'], v=r_['v'], why=f'{key} outlier'))
        rows = keep
        if not rows:
            return dict(ok=False, reason='all pillars rejected as outliers', n=0, rejected=rej)
    ang = np.array([r_['angle'] for r_ in rows])
    med, mad = robust_stats(ang)
    n = len(ang)
    mean = float(ang.mean())
    sd = float(ang.std(ddof=1)) if n > 1 else float('nan')
    se = 1.2533 * (mad if mad > 0 else (sd if np.isfinite(sd) else 0.0)) / math.sqrt(n)
    rt_m = float(np.median([r_['rt'] for r_ in rows]))
    rb_m = float(np.median([r_['rb'] for r_ in rows]))
    return dict(ok=True, angle=med, angle_mean=mean, angle_from_median_radii=pillar_angle(rt_m, rb_m, h),
                se=se, rel_se=se / med if med > 0 else float('inf'), sd=sd, mad=mad, n=n, rt_m=rt_m, rb_m=rb_m,
                ring_px_med=float(np.median([r_['ring_px'] for r_ in rows])),
                sigma_px_med=float(np.median([r_['sigma_px'] for r_ in rows])),
                angles=[float(a) for a in ang], rejected=rej, rows=rows)


# =====================================================================================================================
# instrument pipeline
# =====================================================================================================================

def _HC():
    import hunt_common as HC
    return HC


def square_detector(expect_side_px=None):
    """detect_fn for goto_and_zoom: the bright filled square nearest the predicted position."""
    def det(img, ro, prior):
        res = find_lens_and_square(img, ro['pixel'], down=2 if max(img.shape) >= 512 else 1)
        cands = res['squares']
        if not cands:
            return None
        best = min(cands, key=lambda c: math.hypot(c[0] - prior[0], c[1] - prior[1]))
        if math.hypot(best[0] - prior[0], best[1] - prior[1]) > 0.35 * max(img.shape):
            return None
        return best[0], best[1], best[2]
    return det


try:                                                    # optional shared fast high-mag focus (lead's module)
    import fine_focus as FF                             # noqa: E402
except Exception:                                       # noqa: BLE001
    FF = None


def final_focus(scope, sess, uv, size_px, log, smooth=1, do_stig=True):
    """The ENTIRE high-magnification focus + stig step (one call).

    Uses fine_focus.fine_focus when that module is importable and returns status 'ok'; otherwise hunt_common's
    symmetric brackets with the astigmatism-aware metric (smallest of 4 directional gradient energies): focus +-3
    depth steps x 2 frames -> one stig pass (+-2 steps of 0.02 per axis) with a short refocus. Sharp edges matter
    here: residual blur widens the fitted edge sigma (the model corrects the bias, but noise grows). All curves are
    returned for the run summary. Returns dict(method, status, focus, stig, curves...)."""
    HC = _HC()
    out = dict(method=None, status=None)
    if FF is not None and hasattr(FF, 'fine_focus'):
        try:
            r = FF.fine_focus(scope, sess, roi_uv=uv, roi_size_px=size_px, log=log)
            out.update(method='fine_focus', result=r if isinstance(r, dict) else repr(r))
            if isinstance(r, dict) and r.get('status') == 'ok':
                out['status'] = 'ok'
                return out
            log.warn(f"fine_focus returned {r.get('status') if isinstance(r, dict) else r!r}: falling back to brackets")
        except HC.Stop:
            raise
        except Exception as e:                          # noqa: BLE001
            log.warn(f'fine_focus failed ({type(e).__name__}: {e}): falling back to brackets')
    u, v = uv
    h = float(size_px) / 2
    roi = (u - h, v - h, u + h, v + h)
    metric = iso_metric(roi=roi, smooth=smooth)
    # review caps: ONE bracket (<= 7 points, extend once, flat -> keep), stig only on evidence, <= 20 writes total
    fb = HC.focus_bracket(scope, metric, n_each_side=2, n_avg=1, log=log, max_frames=5, max_extend=0, max_widen=0)
    out.update(method=(out['method'] + '+brackets') if out['method'] else 'brackets', focus=_slim(fb),
               status=fb.get('status'))
    try:
        img_a, _ = scope.frame()
        aniso = anisotropy(img_a, roi=roi, smooth=smooth)
    except Exception:                                   # noqa: BLE001
        aniso = 1.0
    out['anisotropy'] = aniso
    # fix2: fine_focus's 'residual-astig' verdict is astigmatism evidence too (a blurred lattice can look isotropic:
    # seed 23 had 6.6 px astig at anisotropy 0.07 and a 9 px fold blur)
    ff_astig = out.get('result') if isinstance(out.get('result'), dict) else {}
    evid = True   # always try (a flat curve stops it at 5 frames): a blurred lattice can look isotropic
    _ = ff_astig
    if do_stig and scope.has('stigX') and evid:
        passes = []
        for ax in ('stigX', 'stigY'):
            if not scope.has(ax):
                continue
            p = HC.control_bracket(scope, ax, metric, float(scope.cur.get(ax) or 0.0), 0.15, n_each_side=2, n_avg=1,
                                   log=log, label=ax, max_frames=12, max_extend=3, max_widen=0)  # wide: live stig optima were 0.1-0.8 from start
            passes.append(_slim(p))
            ms = [c_['mean'] for c_ in p['curve'] if c_['mean'] is not None]
            if p['status'] == 'flat' or (ms and max(ms) < 1.03 * min(ms)):
                log(f'  {ax}: gain < 3 % -> stig pass stopped')
                break
        out['stig'] = dict(passes=passes)
        fb2 = HC.focus_bracket(scope, metric, n_each_side=2, n_avg=1, log=log, max_frames=5, max_extend=0,
                               max_widen=0)                # short refocus after stig (<= 20 writes in this fallback)
        out['refocus'] = _slim(fb2)
    else:
        log(f'  stig skipped (anisotropy {aniso:.2f} <= 0.15: no astigmatism evidence)')
    return out


RES_ORDER = ('1024x768', '512x384', '256x192')


def reduce_dose(scope, log, keep_slow=False):
    """One step down in dose per native pixel: dwell / 2 (>= 0.3 us), then the next lower scan
    resolution (x4 area per native pixel at the SAME signal per pixel), then spot - 1 (last: it costs signal; fake
    dry runs with spot first lost the lattice in the noise). Returns a description or None when nothing is left."""
    dw = float(scope.cur.get('dwell') or 1e-6)
    try:
        ft_now = float(scope.frame_time())
    except Exception:                                   # noqa: BLE001
        ft_now = 1.0
    if scope.has('dwell') and dw > 0.6e-6 and not keep_slow and ft_now / 2 >= MIN_FRAME_S:
        scope.set(dwell=dw / 2)
        return f'dwell {dw:.2g} -> {dw / 2:.2g} s'
    res = scope.cur.get('res')
    opts = (scope.ctrl.get('res') or {}).get('options') or []
    if res in RES_ORDER and RES_ORDER.index(res) + 1 < len(RES_ORDER) and RES_ORDER[RES_ORDER.index(res) + 1] in opts:
        nr = RES_ORDER[RES_ORDER.index(res) + 1]
        scope.set(res=nr)
        return f'res {res} -> {nr}'
    sp = float(scope.cur.get('spot') or 0)
    lo = scope.lim('spot')[0]
    if scope.has('spot') and lo is not None and sp - 1 >= lo:
        scope.set(spot=sp - 1)
        return f'spot {sp:.0f} -> {sp - 1:.0f}'
    return None


MIN_FRAME_S = 0.4          # review (operator rule): never scan faster than ~0.4 s per frame


def ensure_frame_time(scope, log, lo=0.5):
    """Raise the dwell (one write at most) so a frame takes >= ``lo`` s: fast frames are noise, not information."""
    if not scope.has('dwell'):
        return
    try:
        ft = float(scope.frame_time())
        if ft < lo:
            dw0 = float(scope.cur.get('dwell') or 1e-6)
            dw = float(scope.clip('dwell', dw0 * lo / max(ft, 1e-3) * 1.05))
            if dw > dw0 * 1.02:
                scope.set(dwell=dw)
                log(f'  frame {ft:.2f} s < {lo} s: dwell {dw0:.2g} -> {dw:.2g} s')
    except Exception as e:                              # noqa: BLE001
        log(f'  ensure_frame_time skipped ({e})')


def frame_nocharge(scope, log, max_steps=3, keep_slow=False):
    """Fresh frame; while the read-outs say 'charging', lower the dose one step and take another frame.
    Returns (img, ro, steps[list of str], still_charging)."""
    steps = []
    img, ro = scope.frame()
    while ro.get('charging') and len(steps) < max_steps:
        d = reduce_dose(scope, log, keep_slow=keep_slow)
        if d is None:
            break
        steps.append(d)
        log(f"  charging at {ro.get('mag', 0):.0f}x -> {d}")
        img, ro = scope.frame()
    return img, ro, steps, bool(ro.get('charging'))


def pick_meas_mag(mag, ring_px, pitch_px, scope=None):
    """Measurement magnification for the lattice fold: ring ~RING_TARGET_PX native px, the lattice resolved
    (pitch >= MEAS_PITCH_MIN_PX) with many pillars (pitch <= MEAS_PITCH_MAX_PX), never above MEAS_MAG_CAP. The coarse
    ring from the ladder frame is rough, so the change is limited to x0.6..x2."""
    m = mag * RING_TARGET_PX / max(ring_px, 0.3)
    m = min(max(m, mag * 0.6), mag * 2.0)
    if pitch_px:
        m = max(m, mag * MEAS_PITCH_MIN_PX / pitch_px)
        m = min(m, mag * MEAS_PITCH_MAX_PX / pitch_px)
    m = min(m, MEAS_MAG_CAP)
    return float(scope.clip('mag', m)) if scope is not None else float(m)


def step_mag(scope, mag, target, log, guard=None, max_steps=6):
    """Go to ``target`` magnification in <= 2.5x steps either way (bounded). Returns (mag, img, ro)."""
    img = ro = None
    for _ in range(max_steps):
        if abs(mag / target - 1) <= 0.03 and img is not None:
            break
        if abs(mag / target - 1) <= 0.03:
            img, ro, mag = meas_frame(scope, log)
            break
        mag = scope.clip('mag', min(target, mag * 2.5) if target > mag else max(target, mag / 2.5))
        scope.set(mag=float(mag))
        img, ro, mag = meas_frame(scope, log)
        if guard:
            guard()
    return float(ro['mag']), img, ro


def meas_frame(scope, log, max_steps=3):
    """Fresh frame; while charging: spot - 1 (keeps the slow scan and the native pixel), then dwell / 2 while the
    frame stays >= MIN_FRAME_S, then ZOOM OUT x0.75 (review option c: a lower magnification = larger native pixel =
    less dose per area; the fold does not need the extra pixels). Never lowers the scan resolution (it would
    coarsen the native pixel the fold relies on). Returns (img, ro, mag)."""
    img, ro = scope.frame()
    for _ in range(max_steps):
        if not ro.get('charging'):
            break
        sp = float(scope.cur.get('spot') or 0)
        lo = scope.lim('spot')[0] if scope.has('spot') else None
        dw = float(scope.cur.get('dwell') or 1e-6)
        try:
            ft = float(scope.frame_time())
        except Exception:                               # noqa: BLE001
            ft = 1.0
        if lo is not None and sp - 1 >= lo:
            scope.set(spot=sp - 1)
            d = f'spot {sp:.0f} -> {sp - 1:.0f}'
        elif scope.has('dwell') and ft / 2 >= MIN_FRAME_S:
            scope.set(dwell=dw / 2)
            d = f'dwell {dw:.2g} -> {dw / 2:.2g} s'
        else:
            m0 = float(ro['mag'])
            scope.set(mag=float(scope.clip('mag', m0 * 0.75)))
            d = f'zoom out {m0:.0f}x -> {m0 * 0.75:.0f}x'
        log(f"  charging at {ro.get('mag', 0):.0f}x -> {d}")
        img, ro = scope.frame()
    return img, ro, float(ro['mag'])


def meas_setup(scope, log, max_spot=3.0):
    """Before the fold measurement: full scan resolution (the fold needs the finest NATIVE pixel; earlier charging
    back-offs may have dropped it to 512x384) and a low spot (dose per area is the charging limit, so the slow scan
    gets its dose budget from a small probe current rather than from a short dwell)."""
    kw = {}
    opts = (scope.ctrl.get('res') or {}).get('options') or []
    if scope.has('res') and '1024x768' in opts and scope.cur.get('res') != '1024x768':
        kw['res'] = '1024x768'
    if scope.has('spot'):
        sp = float(scope.cur.get('spot') or 0)
        lo = scope.lim('spot')[0]
        tgt = max(float(lo) if lo is not None else 1.0, min(sp, max_spot))
        if sp > tgt:
            kw['spot'] = tgt
    if kw:
        scope.set(**kw)
        log(f'  measurement setup: {kw}')


def slow_scan(scope, log, meas_dwell=None, target_s=2.5):
    """Measurement frames: slow scan (~2.5 s) for SNR; the dose rises with the dwell, so meas_frame backs off by spot
    / dwell / zoom if the slow frame charges."""
    if not scope.has('dwell'):
        return
    if meas_dwell:
        scope.set(dwell=float(meas_dwell))
        return
    try:
        ft = float(scope.frame_time())
        dw0 = float(scope.cur.get('dwell') or 1e-6)
        if ft < 0.8 * target_s:
            dw = float(scope.clip('dwell', dw0 * target_s / max(ft, 1e-3)))
            if dw > dw0 * 1.05:
                scope.set(dwell=dw)
                log(f'  slow measurement scan: dwell {dw0:.2g} -> {dw:.2g} s (frame {ft:.2f} -> ~{ft * dw / dw0:.1f} s)')
    except Exception as e:                              # noqa: BLE001
        log.warn(f'slow-scan setup failed ({e})')


def solve(client, sandbox=False, submit=False, debug_frames=False, hv=1000.0, seed=None, meas_dwell=None,
          n_frames=2, do_stig=True, log=None, root=None):
    """Run the pipeline. ``root``: output folder for the RunLog (default hunt_runs/; tests pass a scratch dir)."""
    HC = _HC()
    log = log or HC.RunLog(TASK, root=root)
    t0 = time.time()
    summ = log.summary
    summ.update(practice_id=PRACTICE_ID, mode='sandbox' if sandbox else 'practice', submit=bool(submit),
                pillar_h=PILLAR_H)
    if sandbox:
        sess = HC.open_sandbox(client, PRACTICE_ID, log=log, seed=seed)
    else:
        sess = HC.open_practice(client, PRACTICE_ID, log=log, allow_submit=bool(submit), max_submits=1)
    if sess is None:
        log.save(stopped='could not open the session')
        return None
    budget = getattr(sess, 'entry', {}) or {}
    bud = budget.get('budget') or {'time': 1200, 'actions': 420}
    scope = HC.Scope(sess, log)

    def guard():
        HC.budget_guard(sess, scope, t0, actions=bud.get('actions'), time_s=bud.get('time'), reserve_actions=12,
                        reserve_time=60.0)
    result = None
    try:
        # ---- 1. column ----------------------------------------------------------------------------------------
        log.phase('setup', sess, scope)
        if hv and scope.has('hv') and abs(float(scope.cur.get('hv') or 0) - hv) > 1:
            log(f"  hv {scope.cur.get('hv')} -> {hv:.0f} V (insulator near E2: no charging; crisp edges)")
            scope.set(hv=float(hv))
            sess.wait(0.3)
        info = HC.setup_column(scope, sess, log=log, align=True, limit_spot=(float(scope.cur.get('hv') or 0) > 2500))
        summ['setup'] = info
        ro = sess.readouts()
        summ['panel_after_setup'] = {k: (ro.get('panel') or {}).get(k) for k in ('hvMeta', 'spotMeta', 'lensMeta',
                                                                                 'stageMeta', 'detMeta')}
        log(f"  panel: {summ['panel_after_setup']}")
        guard()

        # ---- 2. survey --------------------------------------------------------------------------------------------
        log.phase('survey', sess, scope)
        K = HC.field_K(scope)
        m_s = scope.clip('mag', HC.mag_for(K, 1.25e-3, 1024))
        found = None
        positions = [(0.0, 0.0)]
        sv = None
        for attempt in range(2):
            pix_s = K / m_s / 1024
            dw = HC.dwell_for_dose(scope, scope.probe_current, pix_s, dose=HC.SAFE_DOSE)
            dw = max(dw, 1e-6) if scope.has('dwell') else None
            sv = HC.survey(scope, m_s, positions if attempt == 0 else 9, log=log,
                           scan_kw={'dwell': float(min(dw, 4e-6))} if dw else {},
                           extra_kw={'focus': float(scope.wd)} if scope.wd else None)
            for fr in sv['frames']:
                img, ro = fr['img'], fr['ro']
                if attempt == 0 and fr is sv['frames'][0]:
                    img, ro, ex = HC.check_exposure(scope, img, log=log)
                    fr['img'], fr['ro'] = img, ro
                res = find_lens_and_square(img, ro['pixel'])
                log(f"  survey frame at {HC.stage_of(ro)}: lens {res['lens']}, squares {[tuple(round(t, 1) for t in s_) for s_ in res['squares'][:3]]}")
                if res['square'] is not None and (found is None or (res['lens'] is not None and found[2] is None)):
                    u, v, side, _ = res['square']
                    found = (HC.stage_of_pixel(ro, (u, v), None, img.shape), side * ro['pixel'], res['lens'], img, ro,
                             (u, v, side))
            if found:
                break
        if not found:
            raise HC.Stop('test area (bright square beside the metalens) not found in the survey')
        sq_stage, side_m, lens, img_s, ro_s, uvs = found
        summ['survey'] = dict(square_stage=sq_stage, side_m=side_m, lens_px=lens, square_px=uvs, mag=ro_s['mag'])
        log(f'  test area at stage ({sq_stage[0] * 1e6:.1f}, {sq_stage[1] * 1e6:.1f}) um, side {side_m * 1e6:.1f} um')
        log.image('survey', img_s, marks=[(uvs[0], uvs[1], uvs[2] / 2)] + ([(lens[0], lens[1], lens[2] / 2)] if lens
                                                                          else []), caption='survey')
        guard()

        # ---- 3. zoom onto the square + coarse focus -------------------------------------------------------------
        log.phase('zoom_square', sess, scope)

        def refocus(scope_, img_, ro_, det_):
            u_, v_, s_ = det_
            roi = (u_ - 0.3 * s_, v_ - 0.3 * s_, u_ + 0.3 * s_, v_ + 0.3 * s_)
            fb = HC.focus_bracket(scope_, HC.make_metric('gradient', roi=roi, smooth=1), n_each_side=2, n_avg=1,
                                  log=log, alpha=5e-3, max_frames=5, max_extend=1, max_widen=0)
            summ.setdefault('focus', []).append(dict(stage='zoom', mag=float(ro_['mag']), **_slim(fb)))
            return None
        z = HC.goto_and_zoom(scope, sq_stage, side_m, 560, square_detector(), log=log, refocus_fn=refocus,
                             refocus_ratio=3.9)
        summ['zoom_square'] = {k: z.get(k) for k in ('found', 'uv', 'size_px', 'target', 'mag', 'trace', 'residuals')}
        if not z['found']:
            raise HC.Stop('lost the test area during the zoom')
        centre = z['target']
        side_px = z['size_px'] or 560
        side_m = side_px * z['ro']['pixel']
        img, ro = z['img'], z['ro']
        roi = (img.shape[1] / 2 - 0.3 * side_px, img.shape[0] / 2 - 0.3 * side_px,
               img.shape[1] / 2 + 0.3 * side_px, img.shape[0] / 2 + 0.3 * side_px)
        fb = HC.focus_bracket(scope, HC.make_metric('gradient', roi=roi, smooth=1), n_each_side=2, n_avg=1, log=log,
                              max_frames=5, max_extend=1, max_widen=0)
        summ.setdefault('focus', []).append(dict(stage='square', mag=float(ro['mag']), **_slim(fb)))
        img, ro = scope.frame()
        img, ro, _ = HC.check_exposure(scope, img, log=log)
        log.image('square', img, caption=f"test area {ro['mag']:.0f}x")
        guard()

        # ---- 4. pillar-scale ladder -----------------------------------------------------------------------------
        log.phase('pitch_ladder', sess, scope)
        ensure_frame_time(scope, log)
        lo_m, hi_m = scope.lim('mag')
        mag = float(ro['mag'])
        m_focus = mag
        pitch = None
        ladder = []
        prev = None                      # (pitch [m], mag) of the previous ladder frame
        n_stig = 0 if (do_stig and scope.has('stigX')) else 99
        m_iso = iso_metric(smooth=1)
        for step_i in range(10):
            pl = lattice_pitch(img)
            # (strength >= 0.6: a real lattice / stripes, not a weak moire); a 2nd pass only if still 1-D stripes
            if pl and pl['pitch'] >= 8 and pl['strength'] >= 0.6 and n_stig < 1 and (
                    not pl['two_d'] or anisotropy(img) > 0.3):
                # astigmatism turns a pillar lattice into stripes: correct it as soon as the lattice shows, with the
                # direction-aware metric (smallest of 4 directional gradient energies), symmetric brackets + refocus
                log(f'  stig pass {n_stig + 1} on the resolved pattern ({mag:.0f}x, anisotropy {anisotropy(img):.2f}, '
                    f"2-D {pl['two_d']})")
                st = HC.stig_bracket(scope, m_iso, step=0.15, n_each_side=2, n_avg=1, rounds=1, log=log,
                                     max_frames=12, max_extend=3, max_widen=0)
                summ.setdefault('stig_ladder', []).append(dict(mag=mag, before=st['before'], after=st['after'],
                                           passes=[_slim(p_) for p_ in st['passes']]))
                fb = HC.focus_bracket(scope, m_iso, n_each_side=2, n_avg=1, log=log, max_frames=5, max_extend=1,
                                      max_widen=0)
                summ.setdefault('focus', []).append(dict(stage='ladder_after_stig', mag=mag, **_slim(fb)))
                n_stig += 1
                img, ro, _, _ = frame_nocharge(scope, log)
                pl = lattice_pitch(img)
                log(f'  after stig: anisotropy {anisotropy(img):.2f}')
            pm = pl['pitch'] * ro['pixel'] if pl else None
            ladder.append(dict(mag=mag, pitch_px=pl and pl['pitch'], pitch_m=pm, strength=pl and pl['strength'],
                               two_d=pl and pl['two_d'], anisotropy=anisotropy(img)))
            log(f"  {mag:.0f}x: lattice {pl}" + (f" = {pm * 1e9:.0f} nm" if pm else ''))
            if debug_frames:
                log.image(f'ladder_{step_i}', img, caption=f"{mag:.0f}x lattice {pl and round(pl['pitch'], 1)}")
            # a point-sampled lattice below Nyquist shows a moire 'pitch': accept only a 2-D lattice whose pitch is
            # the same in metres on two magnifications
            if pl and pl['two_d'] and pl['pitch'] >= LADDER_PITCH_PX and prev and abs(pm - prev[0]) <= 0.12 * pm:
                pitch = pl
                break
            if pl and pl['pitch'] >= 8:
                factor = min(2.5, max(1.5, 1.05 * LADDER_PITCH_PX / pl['pitch']))
            else:
                factor = 2.5
            prev = (pm, mag) if (pm and pl['two_d']) else None
            new = scope.clip('mag', mag * factor)
            if new <= mag * 1.01:
                break
            scope.set(mag=new, stageX=float(centre[0]), stageY=float(centre[1]))
            img, ro, _, _ = frame_nocharge(scope, log)
            mag = float(ro['mag'])
            if mag / m_focus >= 3.9:
                fb = HC.focus_bracket(scope, m_iso, n_each_side=2, n_avg=1, log=log, max_frames=5, max_extend=1,
                                      max_widen=0)
                summ.setdefault('focus', []).append(dict(stage='ladder', mag=mag, **_slim(fb)))
                m_focus = mag
                img, ro, _, _ = frame_nocharge(scope, log)
                img, ro, _ = HC.check_exposure(scope, img, log=log)
            guard()
        if pitch is None:
            raise HC.Stop('pillar lattice not resolved on the magnification ladder (see ladder_*.png with --debug-frames)')
        summ['ladder'] = ladder
        if debug_frames:
            log.image('ladder_last', img, caption=f"{ro['mag']:.0f}x")
        pitch_px = pitch['pitch'] if pitch else None
        # coarse size from the lattice-cell average (every pillar of the frame in one high-SNR profile, median per
        # bin = dust-proof); per-pillar fits are the fallback
        mc = measure_cell(img, pitch)
        mf = dict(pillars=[])                           # review: was a NameError in the log line when mc is ok
        if mc.get('ok'):
            cs = dict(ok=True, rb_m=mc['rb'] * ro['pixel'], rt_m=mc['rt'] * ro['pixel'], ring_px_med=mc['ring_px'],
                      angle=pillar_angle(mc['rt'] * ro['pixel'], mc['rb'] * ro['pixel']), n=-1, method='cell')
        else:
            log(f"  cell average failed ({mc.get('reason')}); per-pillar fits instead")
            mf = measure_frame(img, ro['pixel'], pitch_px=pitch_px, max_pillars=10)
            cs = combine([dict(p, pixel=ro['pixel']) for p in mf['pillars']])
        log(f"  coarse pillars at {ro['mag']:.0f}x: {len(mf['pillars'])} fitted; "
            + (f"r_b {cs['rb_m'] * 1e9:.0f} nm, ring {cs['ring_px_med']:.1f} px, angle {cs['angle']:.4f} rad"
               if cs.get('ok') else f"no estimate ({cs.get('reason')})"))
        for retry in range(2):
            if cs.get('ok'):
                break
            new = scope.clip('mag', mag * 2.0)
            if new <= mag * 1.01:
                break
            log(f'  coarse sizing failed at {mag:.0f}x: zoom x2 and retry')
            scope.set(mag=new)
            img, ro, _, _ = frame_nocharge(scope, log)
            pitch_px = pitch_px * float(ro['mag']) / mag if pitch_px else None
            mag = float(ro['mag'])
            pl_r = lattice_pitch(img)
            mc = measure_cell(img, pl_r) if pl_r else dict(ok=False)
            if mc.get('ok'):
                cs = dict(ok=True, rb_m=mc['rb'] * ro['pixel'], rt_m=mc['rt'] * ro['pixel'],
                          ring_px_med=mc['ring_px'], angle=pillar_angle(mc['rt'] * ro['pixel'], mc['rb'] * ro['pixel']),
                          n=-1, method='cell')
            else:
                mf = measure_frame(img, ro['pixel'], pitch_px=pitch_px, max_pillars=10)
                cs = combine([dict(p, pixel=ro['pixel']) for p in mf['pillars']])
        if not cs.get('ok'):
            raise HC.Stop('pillars not resolved / not measurable on the ladder frame')
        rb_px = cs['rb_m'] / ro['pixel']
        ring_px = max(cs['ring_px_med'], 0.3)
        m_meas = pick_meas_mag(mag, ring_px, pitch_px, scope)
        summ['coarse'] = dict(mag=mag, pitch_px=pitch_px, rb_m=cs['rb_m'], rt_m=cs['rt_m'], ring_px=ring_px,
                              angle=cs['angle'], n=cs['n'], m_meas=m_meas)
        log(f'  measurement magnification {m_meas:.0f}x (x{m_meas / mag:.2f}, fold method): expected ring '
            f'{ring_px * m_meas / mag:.1f} px, pitch {(pitch_px or 0) * m_meas / mag:.0f} px')
        m_from = mag
        mag, img, ro = step_mag(scope, mag, m_meas, log, guard)
        pitch_meas = pitch_px * mag / m_from if pitch_px else None
        rguess = rb_px * mag / m_from

        # ---- 5. fine focus + stig at the measurement magnification ----------------------------------------------
        log.phase('fine_focus', sess, scope)
        meas_setup(scope, log)
        if meas_dwell and scope.has('dwell'):
            scope.set(dwell=float(meas_dwell))
        else:
            ensure_frame_time(scope, log)                 # focus frames ~0.5 s, measurement slows to ~2.5 s later
        img, ro, mag = meas_frame(scope, log)
        img, ro, _ = HC.check_exposure(scope, img, log=log)
        ff = final_focus(scope, sess, (img.shape[1] / 2.0, img.shape[0] / 2.0), min(img.shape) * 0.8, log,
                         smooth=1, do_stig=do_stig)
        summ['final_focus'] = ff
        guard()

        # ---- 6. measurement: lattice fold on SLOW frames ----------------------------------------------------------
        log.phase('measure', sess, scope)
        slow_scan(scope, log, meas_dwell)
        fov = (1024 * ro['pixel'], 768 * ro['pixel'])
        offs = [(0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6), (0.6, 0.6)]
        frames_meta, fold = [], []
        charging_seen = False
        aniso = []
        rezoomed = False
        fi = 0
        for (ox, oy) in offs:
            if len(fold) >= max(MEAS_FRAMES, n_frames) or fi >= 8:
                break
            sx, sy = centre[0] + ox * fov[0], centre[1] + oy * fov[1]
            if abs(ox * fov[0]) > 0.35 * side_m or abs(oy * fov[1]) > 0.35 * side_m:
                continue
            scope.set(stageX=float(sx), stageY=float(sy))
            img, ro, mag = meas_frame(scope, log)
            ch = bool(ro.get('charging'))
            fi += 1
            if ch:
                charging_seen = True
                log.warn(f'still charging at {ro["mag"]:.0f}x: frame not used')
                continue
            aniso.append(anisotropy(img))
            lat = lattice_pitch(img)
            mc = measure_cell(img, lat) if lat else dict(ok=False, reason='no lattice')
            if os.environ.get('CONE_DUMP'):
                np.save(os.path.join(os.environ['CONE_DUMP'], f'meas_{fi - 1}.npy'), np.asarray(img))
            if not mc.get('ok'):
                log(f"  frame {fi - 1}: fold failed ({mc.get('reason')})")
                continue
            px = float(ro['pixel'])
            ang = pillar_angle(mc['rt'] * px, mc['rb'] * px)
            row = dict(frame=fi - 1, stage=HC.stage_of(ro), mag=float(ro['mag']), angle=ang, rt_m=mc['rt'] * px,
                       rb_m=mc['rb'] * px, ring_px=float(mc['ring_px']), sigma_px=float(mc['sigma']),
                       pitch_px=float(lat['pitch']))
            log(f"  frame {fi - 1} at ({ox:+.1f},{oy:+.1f}) fov, {ro['mag']:.0f}x: fold angle {ang:.4f} rad, "
                f"r_t {row['rt_m'] * 1e9:.0f} nm, r_b {row['rb_m'] * 1e9:.0f} nm, ring {row['ring_px']:.2f} px, "
                f"sigma {row['sigma_px']:.2f} px")
            if debug_frames or fi == 1:
                log.image(f'measure_{fi - 1}', img, caption=f"{ro['mag']:.0f}x frame {fi - 1}")
            # ring still under ~1.8 px: ONE zoom-in step (capped), then measure again from scratch
            if (not rezoomed and row['ring_px'] < 1.8 and mag < MEAS_MAG_CAP * 0.95
                    and lat['pitch'] * 1.6 <= MEAS_PITCH_MAX_PX * 1.5):
                rezoomed = True
                m2 = scope.clip('mag', min(MEAS_MAG_CAP, mag * min(1.6, 2.5 / max(row['ring_px'], 0.5))))
                log(f"  ring {row['ring_px']:.2f} px is thin: zoom {mag:.0f}x -> {m2:.0f}x and restart the folds")
                mag, img, ro = step_mag(scope, mag, m2, log, guard)
                fb = HC.focus_bracket(scope, iso_metric(smooth=1), n_each_side=2, n_avg=1, log=log, max_frames=5,
                                      max_extend=1, max_widen=0)
                summ.setdefault('focus', []).append(dict(stage='rezoom', mag=mag, **_slim(fb)))
                slow_scan(scope, log, meas_dwell)
                fov = (1024 * float(ro['pixel']), 768 * float(ro['pixel']))
                frames_meta.append(dict(row, discarded='rezoom'))
                continue
            frames_meta.append(row)
            fold.append(row)
            guard()
        summ['frames'] = frames_meta
        summ['anisotropy'] = aniso
        if not fold:
            raise HC.Stop('no measurement: no usable fold frame')
        angs = np.array([f['angle'] for f in fold])
        med, mad = robust_stats(angs)
        keep = [f for f in fold if mad <= 0 or abs(f['angle'] - med) <= 3 * max(mad, 0.02 * med)]
        angs = np.array([f['angle'] for f in keep])
        ang = float(np.median(angs))
        se = float(1.2533 * np.std(angs, ddof=1) / math.sqrt(len(angs))) if len(angs) > 1 else float('inf')
        spread = float((angs.max() - angs.min()) / ang) if len(angs) > 1 else 0.0
        ring_med = float(np.median([f['ring_px'] for f in keep]))
        sig_med = float(np.median([f['sigma_px'] for f in keep]))
        res = dict(ok=True, angle=ang, se=se, rel_se=se / ang if ang > 0 else float('inf'), n=len(keep),
                   angle_mean=float(np.mean(angs)), rt_m=float(np.median([f['rt_m'] for f in keep])),
                   rb_m=float(np.median([f['rb_m'] for f in keep])), ring_px_med=ring_med, sigma_px_med=sig_med,
                   rejected=[f['frame'] for f in fold if f not in keep], method='fold', mag=float(keep[0]['mag']))
        summ['result'] = res
        frame_spread = spread
        checks = dict(
            enough_frames=len(keep) >= 3,
            precise=res['rel_se'] <= 0.04,
            frames_agree=frame_spread <= 0.15,
            ring_resolved=ring_med >= 1.5,
            # fix2: blur must be well below the ring (fake seed 23: sigma 2.6 px vs ring 3.9 px gave a consistent but
            # 26 %-biased answer; oracle-focus folds have sigma ~0.4-0.7 px and are within 2 %)
            sharp=sig_med <= SIGMA_MAX_PX and ring_med >= 2.0 * sig_med,
            plausible=0.003 <= ang <= 0.7,
            no_charging_used=True,                      # charging frames are never folded
            mean_vs_median=abs(res['angle_mean'] - ang) <= 0.05 * ang,
            round_probe=bool(aniso) and float(np.median(aniso)) <= 0.3,
        )
        summ['checks'] = checks
        summ['charging_seen'] = charging_seen
        log(f"RESULT: angle {ang:.5f} rad ({math.degrees(ang):.2f} deg) +- {se:.5f} (rel {res['rel_se']:.1%}), "
            f"{len(keep)} fold frames at {res['mag']:.0f}x, r_t {res['rt_m'] * 1e9:.1f} nm, r_b {res['rb_m'] * 1e9:.1f}"
            f" nm, ring {ring_med:.2f} px, blur sigma {sig_med:.2f} px, frame spread {frame_spread:.1%}")
        for k, v in checks.items():
            log(f'  check {k:<16} {"ok" if v else "FAILED"}')
        result = res
        # ---- 7. answer ---------------------------------------------------------------------------------------------
        if submit and not sandbox:
            if all(checks.values()):
                r = sess.submit(value=float(res['angle']))
                summ['verdict'] = r
                log(f'VERDICT: {r}')
            else:
                log.warn('checks failed: NOT submitting (rerun or inspect the frames)')
        else:
            log('no answer sent (measure-only mode; use --submit-practice to answer)')
    except HC.Stop as e:
        log.warn(f'stopped: {e}')
        summ['stopped'] = str(e)
    finally:
        try:
            st = sess.state()
            summ['run'] = st.get('run')
        except Exception:                               # noqa: BLE001
            pass
        log.phase('end', sess, scope)
        p = log.save()
        log(f'summary: {p}')
        if sandbox:
            sess.close()
    return dict(result=result, summary=summ)


def _slim(b):
    if not isinstance(b, dict):
        return b
    return {k: v for k, v in b.items() if k in ('key', 'best', 'status', 'curve', 'fit', 'step', 'frames')}


def main(argv=None):
    purge_helpers()
    ap = argparse.ArgumentParser(description='PRACTICE-ONLY pillar taper (cone angle) for ' + PRACTICE_ID)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox (no answer)')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    ap.add_argument('--hv', type=float, default=1000.0, help='accelerating voltage for the run [V]; 0 = keep start')
    ap.add_argument('--dwell', type=float, default=None, help='dwell at the measurement magnification [s]')
    ap.add_argument('--frames', type=int, default=2, help='frames per measurement position')
    ap.add_argument('--no-stig', action='store_true', help='skip the stigmator bracket')
    ap.add_argument('--debug-frames', action='store_true', help='save every measurement frame as PNG')
    a = ap.parse_args(argv)
    HC = _HC()
    try:
        c = HC.client_from_env()
    except SystemExit as e:
        print(e)
        return 2
    try:
        out = solve(c, sandbox=a.sandbox, submit=a.submit_practice, debug_frames=a.debug_frames, hv=a.hv,
                    seed=a.seed, meas_dwell=a.dwell, n_frames=a.frames, do_stig=not a.no_stig)
        return 0 if out and out.get('result') else 1
    except HC.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    finally:
        try:
            c.close()
        except Exception:                               # noqa: BLE001
            pass


def _in_ipython():
    try:
        return __IPYTHON__                              # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    rc = main()
    if not _in_ipython():
        sys.exit(rc)
