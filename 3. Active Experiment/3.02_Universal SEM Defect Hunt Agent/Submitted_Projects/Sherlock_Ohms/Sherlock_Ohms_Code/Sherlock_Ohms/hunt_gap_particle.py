#!/usr/bin/env python
# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver: SEM Defect Hunt, Problem 8 "Electrode gap" (try-hunt-gap-particle).

Finds the centre of a particle smaller than 1 um that sits in a gap between the comb fingers of the MEMS sensor
(specimen 'soimems') and reports the stage X/Y [m] that centres it (tolerance 0.45 um; the target must be in view,
>= 15 px across and sharp at submission). Only the practice challenge ``try-hunt-gap-particle`` can be touched: the
id is hard-coded, hunt_common.SafeSession verifies it with the server before the first write and before the answer,
and there is no scored mode.

Default: locate + verify, write the log / summary / PNGs to hunt_runs/gap_particle/, DO NOT answer.
``--submit-practice`` sends ONE practice answer, only when every final check passes.

Layout learned from the sandbox frames (hunt_runs/specimens/try-hunt-gap-particle.npz, stage 0, sandbox seed):
  * one ~1.19 mm die; the MEMS accelerometer (~460 x 430 um) near the die centre, inside a dark etched cavity.
  * perforated proof mass (~200 x 226 um, 6 um holes on a 20 um pitch), serpentine springs top / bottom.
  * two comb drives, left and right of the proof mass, each ~76 um wide x ~190 um tall: 11 finger PAIRS on a
    17.8 um pitch. Pair = proof-mass finger (3.3 um) + 1.9 um NARROW gap + anchor finger (3.3 um), then a 9.3 um
    WIDE gap to the next pair. Fingers are horizontal (after rot / srot reset), ~70 um long.
  * SE contrast: etched floor (gaps, cavity) dark ~22000, finger / mass body ~33000, edges bright (saturate).
    A particle in a gap is a compact bright blob on the dark floor, flanked left and right by floor.
  * the frames carry short 1-row horizontal streaks (scan noise) at every magnification: rejected with a vertical
    3-median before detection.

Pipeline (no automatic procedures; reworked after the first live practice run 20261217-1625, which spent ~8 min on
flat stig brackets, scanned with fast noisy frames, missed the particle and charged at 7751x):
  1. setup_column (geometry reset, gun / aperture alignment from the panel meters, spot reduction).
  2. 100x slow survey frame at stage (0, 0): device = midpoint of the two comb drives; 300x frame centred on it:
     coarse focus bracket, pixel -> stage mapping from two known moves, comb boxes (horizontal-line anisotropy).
  3. ONE focus bracket at the scan magnification (proof mass, <= ~10 sets, no stig: the live stig curves were flat
     at 0.1 um pixels). Then ONE SLOW frame per tile (built-in photo, ~2-3.5 s; fallback 3 live frames at 1 us) at
     HFW ~100 um (~1.2 kx, 1-2 tiles per comb): the operator saw the particle in exactly such a frame. Detection:
     compact bright blobs INSIDE a gap (flanked by floor, long floor run, fingers above / below within 14 um).
     Charging -> back off once (half dwell, re-shoot the tile).
  4. Verify the top candidates with a slow frame at ~3.5 kx: re-detection in a gap within 1.5 um of the prediction.
     Zoom to the final magnification just high enough for ~24 px across (pixel 15..35 nm, ~4-5 kx), no ladder
     refocus.
  5. final_focus(): fine_focus.py if it returns 'ok', else ONE focus bracket + ONE stig pass (no repeated
     extensions) + a 3-point focus check, <= ~20 sets in total; geometric-mean x/y gradient metric on the particle ROI.
  6. final_lock, photo (skipped at / above a magnification where a photo charged; if it charges: resume at half the
     live dose ONCE and re-lock on live frames), checks, answer only with --submit-practice.

Expected budget per phase (live server, ~4-6 s wall per set+frame): column ~40 sets / 40 s; device ~25 sets / 50 s;
pre-scan focus <= 10 sets / 40 s; tiles 4 x ~4 sets / 40-60 s; verify 1-3 x ~4 sets / 15-40 s; zoom ~4 sets / 15 s;
final focus <= 20 sets / 60-100 s; lock + photo ~6 sets / 30 s. Total ~120-140 sets, ~5-7 min.

Run (Spyder, with SEMTWIN_URL and SEMTWIN_KEY in the console environment; the key is never printed)::

    %run hunt_gap_particle.py                      # practice run, locate + verify, no answer
    %run hunt_gap_particle.py --submit-practice    # practice run, one practice answer if all checks pass
    %run hunt_gap_particle.py --sandbox            # unscored sandbox (specimen soimems), no answer
    %run hunt_gap_particle.py --debug-frames       # + every survey / tile / ladder frame as PNG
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

PRACTICE_ID = 'try-hunt-gap-particle'          # the ONLY challenge this file can start / write to / answer
TASK = 'gap_particle'
_HELPERS = ('hunt_common', 'hunt_particle_find', 'proposals', 'scan_detect', 'focus', 'mapping_zoom', 'zoom_final',
            'align_column', 'rank_real', 'dark_fake', 'focus_edge')


def _purge_helper_modules():
    """Drop cached helper modules so a %run in a long-lived Spyder console uses the files on disk."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPERS:
            sys.modules.pop(name, None)


# ---- geometry constants (sandbox soimems; used for sanity checks and the fallback plan only) --------------------------
D_MIN, D_MAX = 0.15e-6, 1.4e-6          # accepted particle diameter (brief: < 1 um)
CLOSE_M = 1.6e-6                        # bright runs this short, flanked by floor, are blobs (not fingers)
MIN_RUN_M = 8e-6                        # a gap is a horizontal floor run at least this long
LONG_RUN_M = 60e-6                      # a floor run this long is a full inter-finger gap (score factor 1)
MAX_GAP_M = 14e-6                       # ... bounded above / below by fingers within this height (wide gap 9.3 um)
COMB_W, COMB_H = 76e-6, 190e-6          # one comb drive (sandbox)
COMB_DX = 139e-6                        # comb centre - proof-mass centre, x (sandbox)
SPOT_MIN = 1.0
MIN_FRAME_S = 0.5          # s per frame floor for every live frame this solver sets (focus included)


# ==== image processing (numpy only) ====================================================================================

def box_blur(a, rx, ry=None):
    ry = rx if ry is None else ry
    a = np.asarray(a, np.float64)
    if rx <= 0 and ry <= 0:
        return a
    kx, ky = 2 * rx + 1, 2 * ry + 1
    p = np.pad(a, ((ry, ry), (rx, rx)), mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[ky:, kx:] - c[:-ky, kx:] - c[ky:, :-kx] + c[:-ky, :-kx]) / (kx * ky)


def vmed3(a):
    """Vertical 3-pixel median: removes the 1-row horizontal scan streaks, keeps anything >= 2 rows tall."""
    a = np.asarray(a, np.float64)
    p = np.pad(a, ((1, 1), (0, 0)), mode='edge')
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def otsu(values, nbins=256):
    v = np.asarray(values, np.float64).ravel()
    lo, hi = np.percentile(v, (0.5, 99.5))
    if hi <= lo:
        return float(lo)
    h, e = np.histogram(np.clip(v, lo, hi), bins=nbins, range=(lo, hi))
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(c[int(np.argmax(var))])


def runs(mask, axis=1):
    """Per pixel: length of the run of equal-valued ``mask`` pixels along ``axis`` it belongs to, and whether that
    run touches the image border. Returns (length int array, touches bool array)."""
    m = np.asarray(mask, bool)
    if axis == 0:
        L, T = runs(m.T, 1)
        return L.T, T.T
    h, w = m.shape
    change = np.ones((h, w), bool)
    change[:, 1:] = m[:, 1:] != m[:, :-1]
    rid = np.cumsum(change.ravel()).reshape(h, w) - 1
    n = int(rid.max()) + 1
    length = np.bincount(rid.ravel(), minlength=n)
    touch = np.zeros(n, bool)
    touch[rid[:, 0]] = True
    touch[rid[:, -1]] = True
    return length[rid], touch[rid]


def label(mask):
    from hunt_particle_find import label as _label
    return _label(mask)


def noise_floor(sm, mask):
    """Robust noise of a smoothed image over ``mask`` (residual from a 7x7 box blur)."""
    r = sm - box_blur(sm, 3)
    v = r[mask] if mask.any() else r.ravel()
    return max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1e-6)


def gap_geometry(sm, pixel, thr=None, close_m=CLOSE_M):
    """Floor / finger classification of a (smoothed) comb frame.
    Returns dict(thr, floor, body, dark, filled, dark_c, finger): ``filled`` are bright pixels inside short row runs
    flanked by floor on both sides (blob candidates), ``dark_c`` = floor | filled (the gap with blobs closed),
    ``finger`` = bright pixels in long or border-touching row runs."""
    if thr is None:
        thr = otsu(sm)
        # three levels (floor < mass / finger body < bright edges): when the bright edges dominate the upper class,
        # Otsu puts the body with the floor; split the lower class again if it is clearly bimodal
        sub = sm[sm < thr]
        if sub.size > 100:
            t2 = otsu(sub)
            lo_, hi_ = sub[sub < t2], sub[sub >= t2]
            if min(lo_.size, hi_.size) > 0.1 * sub.size:
                body_ = float(np.median(sm[sm >= thr]))
                if float(hi_.mean() - lo_.mean()) > 0.35 * (body_ - float(lo_.mean())):
                    thr = t2
    dark = sm < thr
    L, T = runs(dark, 1)
    lc = max(2, int(round(close_m / pixel)))
    nd = ~dark
    filled = nd & (L <= lc) & ~T
    finger = nd & ~filled
    floor = float(np.median(sm[dark])) if dark.any() else float(sm.min())
    body = float(np.median(sm[nd])) if nd.any() else float(sm.max())
    return dict(thr=thr, floor=floor, body=body, dark=dark, filled=filled, dark_c=dark | filled, finger=finger)


def gap_at(geo, u, v, pixel, min_run_m=MIN_RUN_M, max_gap_m=MAX_GAP_M):
    """Gap test at pixel (u, v) of ``geo``: the closed floor run along the row must be long, the run along the
    column bounded by fingers within ``max_gap_m``. Returns dict(in_gap, row_m, col_m, open)."""
    dc = geo['dark_c']
    h, w = dc.shape
    iu, iv = int(round(min(max(u, 0), w - 1))), int(round(min(max(v, 0), h - 1)))
    if not dc[iv, iu]:
        return dict(in_gap=False, row_m=0.0, col_m=0.0, open=False, why='not on floor')
    row = dc[iv]
    a = iu
    while a > 0 and row[a - 1]:
        a -= 1
    b = iu
    while b < w - 1 and row[b + 1]:
        b += 1
    row_len, row_touch = (b - a + 1) * pixel, a == 0 or b == w - 1
    col = dc[:, iu]
    c0 = iv
    while c0 > 0 and col[c0 - 1]:
        c0 -= 1
    c1 = iv
    while c1 < h - 1 and col[c1 + 1]:
        c1 += 1
    col_len, col_touch = (c1 - c0 + 1) * pixel, c0 == 0 or c1 == h - 1
    row_ok = row_len >= min_run_m or (row_touch and row_len >= 0.5 * min_run_m)
    col_ok = col_len <= max_gap_m and col_len >= 0.25e-6
    why = [] if row_ok else [f'row run {row_len * 1e6:.1f} um']
    if not col_ok:
        why.append(f'column run {col_len * 1e6:.1f} um')
    return dict(in_gap=bool(row_ok and col_ok), row_m=float(row_len), col_m=float(col_len), row_open=bool(row_touch),
                open=bool(col_touch and col_len <= max_gap_m), why=', '.join(why))


def detect_gap_particles(img, pixel, step=1, *, k=5.0, d_range=(D_MIN, D_MAX), min_px=2.5, prior=None,
                         search_px=None, close_m=CLOSE_M):
    """Compact bright blobs inside comb gaps.

    ``img``: 1024 x 768 frame (``step`` = res step: the native grid img[::step, ::step] is analysed, pixel * step).
    Returns candidates sorted by score (dicts: u, v [1024-grid px], d_px [1024-grid], d_m, z, aspect, rows,
    in_gap, gap (dict), score, polarity='bright'); out-of-gap blobs are returned too (score x 0.05) for logging.
    ``prior`` / ``search_px`` (1024-grid) restrict to a window around a predicted position.
    """
    a = np.asarray(img, np.float64)
    st = max(1, int(step))
    if st > 1:
        a = a[(st - 1) // 2::st, (st - 1) // 2::st]
    pix = float(pixel) * st
    r = int(np.clip(round(0.05e-6 / pix), 1, 3))
    a1 = vmed3(a)
    sm = box_blur(a1, r)
    geo = gap_geometry(sm, pix, close_m=close_m)
    sig = noise_floor(sm, geo['dark'])
    sig1 = noise_floor(a1, geo['dark'])
    F1 = float(np.median(a1[geo['dark']])) if geo['dark'].any() else float(np.median(a1))
    F, thr = geo['floor'], geo['thr']
    seed_lvl = F + max(k * sig, 0.35 * (thr - F))
    cand_mask = geo['filled'] & (sm >= seed_lvl)
    lab, n = label(cand_mask)
    out = []
    if n == 0:
        return out
    ys, xs = np.nonzero(lab)
    ll = lab[ys, xs]
    m = n + 1
    area = np.bincount(ll, minlength=m).astype(float)
    sx = np.bincount(ll, xs, m) / np.maximum(area, 1)
    sy = np.bincount(ll, ys, m) / np.maximum(area, 1)
    vxx = np.bincount(ll, xs.astype(float) ** 2, m) / np.maximum(area, 1) - sx ** 2
    vyy = np.bincount(ll, ys.astype(float) ** 2, m) / np.maximum(area, 1) - sy ** 2
    vxy = np.bincount(ll, xs.astype(float) * ys, m) / np.maximum(area, 1) - sx * sy
    peak = np.full(m, -np.inf)
    np.maximum.at(peak, ll, sm[ys, xs])
    ssum = np.bincount(ll, a1[ys, xs] - F1, m)
    half_lvl = (F + peak) / 2.0                         # per component: pixels above half of (peak - floor)
    nhalf = np.bincount(ll, (sm[ys, xs] >= half_lvl[ll]).astype(float), m)
    y0 = np.full(m, 1 << 30)
    y1 = np.full(m, -1)
    np.minimum.at(y0, ll, ys)
    np.maximum.at(y1, ll, ys)
    hh, ww = sm.shape
    for i in range(1, m):
        A = area[i]
        d_px = 2 * math.sqrt(A / math.pi)               # at the seed level (wide: blur / rim)
        d_half = 2 * math.sqrt(max(nhalf[i], 1.0) / math.pi)
        d_m = d_half * pix                              # reported size: half-maximum diameter (fake runs: the
        #                                                 seed-level size was ~1.5x the true one at 3.5 kx)
        rows = int(y1[i] - y0[i] + 1)
        if d_px < min_px or rows < 2 or d_m < 0.5 * d_range[0] or d_m > 1.6 * d_range[1]:
            continue
        u1, v1 = (sx[i] * st + (st - 1) / 2), (sy[i] * st + (st - 1) / 2)
        if prior is not None and search_px and math.hypot(u1 - prior[0], v1 - prior[1]) > search_px:
            continue
        tr, det = vxx[i] + vyy[i], vxx[i] * vyy[i] - vxy[i] ** 2
        disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
        aspect = math.sqrt((tr / 2 + disc) / max(tr / 2 - disc, 0.08))
        if aspect > 3.0:
            continue
        # local floor: dark pixels in an annulus around the blob must be at the gap-floor level (a mid-grey
        # structure split by the threshold is not a gap), and the blob is measured against that local floor
        rr_ = d_px / 2
        ro_ = rr_ + max(4.0, 0.6e-6 / pix)
        x0_, x1_ = int(max(0, sx[i] - ro_)), int(min(ww, sx[i] + ro_ + 1))
        y0_, y1_ = int(max(0, sy[i] - ro_)), int(min(hh, sy[i] + ro_ + 1))
        yy_, xx_ = np.mgrid[y0_:y1_, x0_:x1_]
        dd_ = np.hypot(xx_ - sx[i], yy_ - sy[i])
        ring = (dd_ >= rr_ + 2) & (dd_ <= ro_) & geo['dark'][y0_:y1_, x0_:x1_]
        Floc = float(np.median(a1[y0_:y1_, x0_:x1_][ring])) if ring.sum() >= 6 else F1
        floor_ok = Floc <= F1 + 0.35 * (thr - F)
        # both flanks (left / right, just outside the blob) must be gap floor
        fw_ = max(2, int(round(0.4e-6 / pix)))
        yv0, yv1 = int(max(0, sy[i] - 1)), int(min(hh, sy[i] + 2))
        for xa, xb in ((sx[i] - rr_ - 2 - fw_, sx[i] - rr_ - 2), (sx[i] + rr_ + 2, sx[i] + rr_ + 2 + fw_)):
            xa, xb = int(max(0, round(xa))), int(min(ww, round(xb)))
            if xb - xa >= 1 and float(np.median(a1[yv0:yv1, xa:xb])) > F1 + 0.5 * (thr - F):
                floor_ok = False
        z = (peak[i] - F) / sig
        snr = float((ssum[i] - A * (Floc - F1)) / (sig1 * math.sqrt(A)))   # integrated SNR vs the local floor
        g = gap_at(geo, sx[i], sy[i], pix)
        if not floor_ok:
            g = dict(g, in_gap=False, why=(g.get('why') + ', ' if g.get('why') else '') + 'surroundings not floor')
        border = sx[i] < 3 or sy[i] < 3 or sx[i] > ww - 4 or sy[i] > hh - 4
        size_ok = d_range[0] <= d_m <= d_range[1]
        # brief: the particle is SMALLER than 1 um -> soft penalty above 1.0 um (the bright rim / blur adds ~0.1 um)
        size_pen = math.exp(-(max(0.0, d_m - 1.0e-6) / 0.15e-6) ** 2)
        # gaps BETWEEN fingers run along the whole finger overlap (real: ~65-100 um; fake: 50-100 um); shorter floor
        # runs (finger-tip / root pockets, spring gaps: ~40 um) are less likely -> soft factor, open rows count long
        run_fac = 1.0 if g.get('row_open') else min(1.0, g['row_m'] / LONG_RUN_M) ** 1.5
        s = math.log1p(min(max(snr, 0.0), 400.0)) ** 2 * math.exp(-max(0.0, aspect - 1.5)) * (1.0 if size_ok else 0.3) \
            * size_pen * run_fac \
            * (1.0 if g['in_gap'] else 0.05) * (0.3 if border else 1.0)
        out.append(dict(u=float(u1), v=float(v1), d_px=float(d_half * st), d_seed_px=float(d_px * st), d_m=float(d_m), z=float(z), snr=snr,
                        aspect=float(aspect), rows=rows, in_gap=bool(g['in_gap']), gap=g, size_ok=size_ok,
                        border=bool(border), score=float(s), polarity='bright'))
    out.sort(key=lambda c: -c['score'])
    return out


def detect_near(img, ro, prior, d_exp_m=None, step=1, search_m=None, need_gap=False):
    """Re-detection near ``prior`` (1024-grid px): best in-gap blob of a plausible size. -> candidate dict | None."""
    pixel = float(ro['pixel'])
    h, w = np.shape(img)
    search_px = (search_m / pixel) if search_m else 0.3 * min(h, w)
    search_px = max(search_px, 12.0)
    lo, hi = D_MIN, D_MAX
    if d_exp_m:
        lo, hi = max(0.4 * d_exp_m, 0.6 * D_MIN), min(2.5 * d_exp_m, 1.6 * D_MAX)
    cands = detect_gap_particles(img, pixel, step, prior=prior, search_px=search_px, d_range=(lo, hi),
                                 min_px=2.5)
    cands = [c for c in cands if c['size_ok'] and (c['in_gap'] or c['gap'].get('open') or not need_gap)]
    if not cands:
        return None

    def cost(c):
        return math.hypot(c['u'] - prior[0], c['v'] - prior[1]) / search_px - 0.15 * math.log1p(c['z']) \
            + (0.0 if c['in_gap'] else 0.5)
    return min(cands, key=cost)


def find_device(img, pixel):
    """Most textured ~400 um region of a low-mag frame (the MEMS device). -> (u, v, contrast ratio)."""
    a = vmed3(np.asarray(img, np.float64))
    b = 2
    hh, ww = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    s = a[:hh, :ww].reshape(hh // b, b, ww // b, b).mean(axis=(1, 3))
    s = box_blur(s, 1)
    gx = np.zeros_like(s)
    gy = np.zeros_like(s)
    gx[:, 1:] = np.diff(s, axis=1)
    gy[1:] = np.diff(s, axis=0)
    e = gx * gx + gy * gy
    e = np.minimum(e, np.percentile(e, 99.5))
    r = max(4, int(round(110e-6 / (pixel * b))))
    E = box_blur(e, r)
    m = min(r, E.shape[0] // 4, E.shape[1] // 4)
    Ei = np.full_like(E, -np.inf)
    Ei[m:E.shape[0] - m, m:E.shape[1] - m] = E[m:E.shape[0] - m, m:E.shape[1] - m]
    iy, ix = np.unravel_index(int(np.argmax(Ei)), E.shape)
    ratio = float(E[iy, ix] / (np.median(E) + 1e-9))
    return float(ix * b + (b - 1) / 2), float(iy * b + (b - 1) / 2), ratio


def comb_regions(img, pixel, min_h_m=30e-6, min_w_m=25e-6):
    """Comb drives in a ~300x frame: regions dominated by horizontal lines (gy energy >> gx energy).
    Returns [dict(u0, v0, u1, v1, area_m2, ratio)] largest first (1024-grid px)."""
    a = vmed3(np.asarray(img, np.float64))
    a = box_blur(a, 1)
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:] = np.diff(a, axis=1)
    gy[1:] = np.diff(a, axis=0)
    r = max(3, int(round(5e-6 / pixel)))
    Ey, Ex = box_blur(gy * gy, r), box_blur(gx * gx, r)
    mask = (Ey > 4.0 * Ex) & (Ey > 0.15 * np.percentile(Ey, 99.5))
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 50:
            continue
        u0, u1, v0, v1 = xs.min(), xs.max(), ys.min(), ys.max()
        wm, hm = (u1 - u0 + 1) * pixel, (v1 - v0 + 1) * pixel
        if hm < min_h_m or wm < min_w_m:
            continue
        out.append(dict(u0=float(u0), v0=float(v0), u1=float(u1), v1=float(v1), area_m2=float(len(xs) * pixel ** 2),
                        w_m=float(wm), h_m=float(hm), ratio=float(np.median(Ey[ys, xs] / (Ex[ys, xs] + 1e-9)))))
    out.sort(key=lambda d: -d['area_m2'])
    return out[:4]


def device_from_combs(regs, pixel):
    """Device centre from the comb drives seen in a low-mag frame: two tall regions side by side (sandbox: centres
    278 um apart at the same height). Returns (u, v, n_combs, boxes) or None."""
    # live 18:10: a smaller device whose combs read only 40-71 um tall at 100x (fewer fingers resolved) -> no pair,
    # the texture fallback picked the bond-pad column. Accept >= 30 um tall; the pairing below keeps it specific.
    tall = [r for r in regs if 30e-6 <= r['h_m'] <= 280e-6 and 35e-6 <= r['w_m'] <= 120e-6]
    best = None
    for i in range(len(tall)):
        for j in range(i + 1, len(tall)):
            a, b = tall[i], tall[j]
            ua, va = (a['u0'] + a['u1']) / 2, (a['v0'] + a['v1']) / 2
            ub, vb = (b['u0'] + b['u1']) / 2, (b['v0'] + b['v1']) / 2
            sep = abs(ua - ub) * pixel
            if 180e-6 <= sep <= 380e-6 and abs(va - vb) * pixel <= 45e-6:
                err = abs(sep - 2 * COMB_DX) + abs(va - vb) * pixel
                if best is None or err < best[0]:
                    best = (err, ((ua + ub) / 2, (va + vb) / 2, 2, [a, b]))
    if best:
        return best[1]
    if tall:
        a = tall[0]
        return (a['u0'] + a['u1']) / 2, (a['v0'] + a['v1']) / 2, 1, [a]
    return None


def iso_metric(roi=None, step=1, top=0.10, smooth=2):
    """Focus / stig metric: geometric mean of the x and y gradient energies of a lightly smoothed crop (normalised
    by mean^2). Horizontal finger edges alone give only y gradients; the geometric mean rewards the particle being
    sharp in BOTH directions (circle of least confusion), so the stigmator search cannot trade one line focus for
    the other. Only the strongest ``top`` fraction of gradients (the edges) is averaged: at the low doses used here
    the mean over all pixels is dominated by shot noise (fake runs: 5 % curve depth vs 45 % for the top 3 %); a 5x5 smoothing + top 10 % brought the repeat
    scatter from 9 % to 0.4 % at a 24 % curve depth over +-0.3 stig (tests/_scratch_gap/metric_exp2.py).
    Native grid sampled (``step``)."""
    def m(img, ro=None):
        a = np.asarray(img, np.float64)
        if roi is not None:
            x0, y0, x1, y1 = [int(round(t)) for t in roi]
            a = a[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if step > 1:
            a = a[(step - 1) // 2::step, (step - 1) // 2::step]
        if a.size < 64:
            return None
        a = box_blur(vmed3(a), smooth)
        gx = (np.diff(a, axis=1)[:-1, :] ** 2).ravel()
        gy = (np.diff(a, axis=0)[:, :-1] ** 2).ravel()
        mu2 = float(np.mean(a)) ** 2 + 1e-9
        ex = float(np.mean(np.partition(gx, -max(8, int(top * gx.size)))[-max(8, int(top * gx.size)):]))
        ey = float(np.mean(np.partition(gy, -max(8, int(top * gy.size)))[-max(8, int(top * gy.size)):]))
        return math.sqrt(max(ex, 0.0) * max(ey, 0.0)) / mu2
    return m


def res_step(res_value):
    try:
        return max(1, int(round(1024 / int(str(res_value).lower().split('x')[0]))))
    except (ValueError, ZeroDivisionError, TypeError):
        return 1


# ==== final high-magnification focus / stig (ONE function; fine_focus.py when available) =========================

VERIFY_SEARCH_M = 6e-6   # live 17:25: a 1.5 um window missed the real particle 4 um off (mapping error)


def final_focus(scope, sess, uv, size_px, log=print, step=1, max_actions=20, pre_stig=False):
    """The whole final focus + stigmator step at the final magnification, in one call.

    1. ``fine_focus.fine_focus(scope, sess, roi_uv=uv, roi_size_px=size_px, log=log)`` when that module exists and
       returns status 'ok' (dedicated fast high-mag focus).
    2. Fallback (hunt_common brackets, <= ~``max_actions`` sets incl. fine_focus's): one symmetric focus bracket
       (+-2 depth steps, at most one extension / widening) -> one stig pass (+-1 x 0.06 per axis, no widening; skipped
       when fine_focus already used the budget) -> 3-point focus check. Metric: iso_metric (geometric mean of the
       top-10 % x / y gradient energies) on a ROI of ~3 particle diameters. Every curve is returned for the log.
    Returns dict(status ('fit' | 'argmax' | 'edge' | 'flat' | ... from the last focus bracket, or fine_focus's),
    method, focus, stig, writes, curves...).
    """
    import hunt_common as HC
    w0 = getattr(sess, 'writes', 0)
    r = None
    try:
        import fine_focus as FF                          # noqa: N813
    except ImportError:
        FF = None                                        # noqa: N806
    if FF is not None and not pre_stig:   # live: fine_focus never returned 'ok' on this column (11 actions wasted)
        try:
            # live 17:14: triple retries zoomed out 5015x -> 2006x -> 802x -> 321x (particle invisible, ~45 s) and
            # still ended 'residual-astig'. Allow ONE zoom-out level only; further retries widen the step instead.
            mag0 = float(scope.cur.get('mag') or 0) or None
            r = FF.fine_focus(scope, sess, roi_uv=uv, roi_size_px=size_px, log=log,
                              min_mag=(mag0 / 2.6 if mag0 else None))
            if isinstance(r, dict) and r.get('status') == 'ok':
                r = dict(r)
                r.setdefault('method', 'fine_focus')
                r['status_ff'] = r['status']
                r['status'] = 'fit'                       # accepted by the final check focus_fit_ok
                r['writes'] = getattr(sess, 'writes', 0) - w0
                return r
            log(f"  fine_focus returned {r.get('status') if isinstance(r, dict) else r!r}: bracket fallback")
        except HC.Stop:
            raise
        except Exception as e:                           # noqa: BLE001
            log(f'  fine_focus failed ({type(e).__name__}: {e}): bracket fallback')
    ff_actions = int(r.get('actions') or 0) if isinstance(r, dict) else 0
    half = max(6.0 * float(size_px or 20), 150.0)   # larger ROI: the 3-diameter crop was noise-dominated live
    roi = (uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half)
    met = iso_metric(roi, step)
    pixel = HC.field_K(scope) / float(scope.cur.get('mag')) / 1024    # current mag (fine_focus may have changed it)
    dstep = HC.depth_step(pixel * step)
    # live 20261217: flat stig curves made every bracket extend / widen again and again (126 writes). Now: ONE
    # focus bracket (+-2 steps, at most one extension or one widening), ONE stig pass (+-1 step per axis, at most one
    # extension, never widened) only if the action budget allows, then a 3-point focus check. <= ~20 sets.
    f1 = HC.focus_bracket(scope, met, step=dstep, n_each_side=2, n_avg=2, log=log, max_extend=1, max_widen=0)
    # stig always (the pre-scan step no longer touches it): +-0.12 per axis, one extension -> covers ~+-0.36
    # live 17:16: stigY curve was still rising steeply at the edge after one extension (0.05 -> 0.128, best beyond
    # +0.37; earlier run found ~+0.6..0.77) -> 'not sharp'. A rising edge is NOT flat: allow up to 3 edge-only
    # extensions (+-0.3 each, covers ~+-1.2), never widen on flat. 1 frame per point (each frame costs an action).
    if pre_stig:   # stig already set on the proof mass; at the final mag only a fine check (+-0.05)
        stg = HC.stig_bracket(scope, met, step=0.05, n_each_side=1, n_avg=2, rounds=1, log=log, max_extend=1,
                              max_widen=0)
    else:
        stg = HC.stig_bracket(scope, met, step=0.15, n_each_side=2, n_avg=1, rounds=1, log=log, max_extend=3,
                              max_widen=0)
    f2 = HC.focus_bracket(scope, met, step=0.5 * dstep, n_each_side=1, n_avg=3, log=log, max_extend=1, max_widen=0)
    out = dict(method='brackets', status=f2['status'], status_first=f1.get('status'), focus=scope.cur.get('focus'),
               stig=[scope.cur.get('stigX'), scope.cur.get('stigY')], step=dstep, roi=roi, first=f1, stig_passes=stg,
               last=f2, ff_actions=ff_actions, writes=getattr(sess, 'writes', 0) - w0)
    log(f"  final focus ({out['method']}): focus {out['focus']}, stig {out['stig']}, status {out['status']}, "
        f"{out['writes']} writes")
    return out


# ==== solver ===========================================================================================================

class GapSolver:
    def __init__(self, sess, log, submit=False, debug_frames=False, det_pixel=0.1e-6, final_px=26.0, n_avg_tile=3,
                 budget=None):
        import hunt_common as HC
        self.HC, self.sess, self.log = HC, sess, log
        self.submit_ok = bool(submit)
        self.debug = bool(debug_frames)
        self.det_pixel, self.final_px, self.n_avg_tile = float(det_pixel), float(final_px), int(n_avg_tile)
        b = budget or {}
        self.budget_actions = int(b.get('actions') or 420)
        self.budget_time = float(b.get('time') or 1200.0)
        self.dose_cap = HC.SAFE_DOSE
        self.charging_seen = []
        self.summary = log.summary
        self.t0 = time.time()
        self.Jn = np.eye(2)
        self.use_photo = True
        self.photo_charge_mag = float('inf')    # lowest magnification at which a photo charged
        self.spot_reduced = False
        self.tile_hfw = 1024 * self.det_pixel    # gap-scan field, ~100 um (operator: HFW 106 um at 1.2 kx showed it)
        self.tile_dwell = 1.5e-6                   # live dwell under the slow frames (photo fallback: 3 frames)
        self.verify_mag = 3500.0
        self.verify_dwell = 1.5e-6           # ~1.2 s per frame: slow (operator rule)
        self.slow_back = 0                       # slow-frame back-off steps taken after charging (max 2)

    # -- helpers ------------------------------------------------------------------------------------------------------
    def guard(self, reserve_actions=12, reserve_time=45.0):
        self.HC.budget_guard(self.sess, self.sc, self.t0, actions=self.budget_actions, time_s=self.budget_time,
                             reserve_actions=reserve_actions, reserve_time=reserve_time)

    def phase(self, name):
        self.log.phase(name, self.sess, self.sc)
        self.guard()

    def res_options(self):
        c = self.sc.ctrl.get('res') or {}
        opts = c.get('options') or (['1024x768', '512x384', '256x192'] if self.sc.has('res') else ['1024x768'])
        return sorted({res_step(o): o for o in opts if res_step(o) in (1, 2, 4)}.items())

    def scan_for(self, mag, d_m=None, min_native_px=4.0, dose=None):
        """Dose-aware scan settings at ``mag``: the finest res whose dwell (dose per native pixel <= cap) is not at
        the floor, subject to the target spanning >= ``min_native_px`` native pixels. Returns dict(res?, dwell,
        _step, _dose)."""
        HC, sc = self.HC, self.sc
        K = HC.field_K(sc)
        pixel = K / float(mag) / 1024
        cap = float(dose or self.dose_cap)
        I = float(getattr(sc, 'probe_current', None) or 2e-12)
        dlo, dhi = sc.lim('dwell')
        dlo, dhi = dlo or 1e-7, dhi or 1e-5
        best = None
        for st, opt in self.res_options():
            if d_m and st > 1 and d_m / (pixel * st) < min_native_px:
                continue
            dw = cap * (pixel * st) ** 2 / I
            # operator rule: never faster than ~0.5 s per frame, even for focus points (live run used 0.05 s)
            dwc = float(min(max(dw, dlo, MIN_FRAME_S / ((1024 // st) * (768 // st))), dhi))
            rec = dict(dwell=dwc, _step=st, _dose=HC.dose_per_px(I, dwc, pixel, st), _res=opt)
            if sc.has('res'):
                rec['res'] = opt
            if best is None:
                best = rec
            if dw >= 2.5 * dlo:              # dwell comfortably above the floor: finest such res wins
                best = rec
                break
            best = rec                       # else keep coarsening (lower dose per native pixel)
        return best

    def slow_for(self, mag, d_m=None, min_native_px=8.0, t_frame=1.2):
        """SLOW detection scan (operator rule: never judge presence / absence on a fast frame): ~``t_frame`` s per
        frame, finest res allowed. After charging, ``slow_back`` steps to a coarser res (lower dose per native pixel,
        same slow frame time is not kept - the dwell stays at the full-res value)."""
        HC, sc = self.HC, self.sc
        K = HC.field_K(sc)
        pixel = K / float(mag) / 1024
        I = float(getattr(sc, 'probe_current', None) or 2e-12)
        dlo, dhi = sc.lim('dwell')
        dlo, dhi = dlo or 1e-7, dhi or 1e-5
        opts = [(st, o) for st, o in self.res_options()
                if st == 1 or not d_m or d_m / (pixel * st) >= min_native_px]
        st, opt = opts[min(self.slow_back, len(opts) - 1)]
        # back-off: coarser res AND shorter frame (dose per native pixel falls), but never below MIN_FRAME_S
        tf = max(MIN_FRAME_S, t_frame / (2 ** self.slow_back))
        dw = float(min(max(tf / ((1024 // st) * (768 // st)), dlo), dhi))
        rec = dict(dwell=dw, _step=st, _dose=HC.dose_per_px(I, dw, pixel, st), _res=opt, _slow=True)
        if sc.has('res'):
            rec['res'] = opt
        return rec

    def slow_charged(self, ro):
        """Charging on a slow detection frame: back off ONE res step (at most twice per run), never go fast."""
        if self.note_charging(ro) and self.slow_back < 2:
            self.slow_back += 1
            self.log.warn(f'slow frame charged: backing off to res step {self.slow_back} (still a slow frame)')
            return True
        return False

    def frames_avg(self, n):
        imgs, ro = [], None
        for _ in range(max(1, n)):
            img, ro = self.sc.frame()
            imgs.append(np.asarray(img, np.float64))
            self.note_charging(ro)
        return np.mean(imgs, axis=0), ro

    def note_charging(self, ro):
        if ro and ro.get('charging'):
            self.charging_seen.append(dict(mag=ro.get('mag'), dwell=self.sc.cur.get('dwell'), res=self.sc.cur.get('res'),
                                           cap=self.dose_cap))
            return True                      # recorded only; each phase backs off ONCE where it matters
        return False

    def save_png(self, name, img, marks=(), caption=None, force=False):
        if force or self.debug:
            try:
                self.log.image(name, img, marks=marks, caption=caption)
            except Exception as e:                       # noqa: BLE001
                self.log(f'  (png {name} failed: {e})')

    # -- pipeline -----------------------------------------------------------------------------------------------------
    def run(self):
        HC = self.HC
        self.sc = sc = HC.Scope(self.sess, self.log)
        S = self.summary
        st0 = self.sess.state()
        S['start'] = dict(controls=st0.get('controls'), run=st0.get('run'))
        self.log(f"schema controls: {sorted(sc.ctrl)}; actions: {sorted(sc.actions)}")
        self.log(f"budget: {self.budget_actions} actions, {self.budget_time:.0f} s")
        S['column'] = HC.setup_column(sc, self.sess, self.log)
        self.phase('column')
        dev = self.locate_device()
        self.phase('device')
        cands = self.scan_combs(dev)
        self.phase('gap scan')
        target = self.verify(cands)
        self.phase('verify')
        keep = {k: sc.cur.get(k) for k in ('focus', 'stigX', 'stigY') if sc.cur.get(k) is not None}
        try:
            self.stig_on_mass()
        except HC.Stop:
            raise
        except Exception as e:                           # noqa: BLE001  (never-reached-live stage: do not die here)
            self.log.warn(f'stig on mass failed ({type(e).__name__}: {e}): restoring focus / stig, full final stig')
            self.mass_stig_done = False
            if keep:
                sc.set(**keep)
        self.phase('stig on mass')
        z = self.zoom(target)
        self.anchor_stage = tuple(z.get('target') or target['stage'])   # stage where the particle was last seen
        self.phase('zoom')
        self.final_focus(z)
        self.phase('final focus')
        return self.finish(z)

    # 2. device ----------------------------------------------------------------------------------------------------
    def locate_device(self):
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        K = HC.field_K(sc)
        m_lo = max(100.0, sc.lim('mag')[0] or 100.0)
        kw = HC.survey_scan_kw(sc, n_frames=4)
        log(f'survey: {m_lo:.0f}x at stage (0, 0), scan {kw}')
        sc.set(mag=m_lo, stageX=sc.clip('stageX', 0.0), stageY=sc.clip('stageY', 0.0), **kw)
        img, ro = sc.frame()
        img, ro, S['exposure'] = HC.check_exposure(sc, img, log)
        u, v, ratio = find_device(img, ro['pixel'])
        dc = device_from_combs(comb_regions(img, ro['pixel']), ro['pixel'])
        how = f'texture x{ratio:.1f} the median'
        if dc is not None and dc[2] == 2:
            u, v, how = dc[0], dc[1], 'between the two comb drives'
        elif dc is not None and math.hypot(dc[0] - u, dc[1] - v) * ro['pixel'] < 250e-6:
            # one comb: the device centre lies COMB_DX to the side of it that is closer to the texture maximum
            sgn = 1.0 if u > dc[0] else -1.0
            u, v, how = dc[0] + sgn * COMB_DX / ro['pixel'], dc[1], 'one comb drive + texture side'
        dxy = HC.stage_of_pixel(ro, (u, v), None, img.shape)
        log(f'  device at ({u:.0f}, {v:.0f}) px ({how}) -> stage ({dxy[0] * 1e6:+.1f}, {dxy[1] * 1e6:+.1f}) um')
        self.save_png('survey_100x', img, marks=[(u, v, 40)], caption=f'{ro["mag"]:.0f}x device', force=True)
        S['device_100x'] = dict(uv=[u, v], ratio=ratio, how=how, stage=list(dxy))
        if dc is None and ratio < 3.0:
            log.warn(f'no comb drive and texture contrast only x{ratio:.1f}: device position uncertain')
        # 300x centred on the device: coarse focus, mapping, combs
        m3 = sc.clip('mag', K / (1024 * 0.42e-6))
        scan3 = self.scan_for(m3)
        scan3 = {k: v for k, v in scan3.items() if not k.startswith('_')}
        sc.set(mag=m3, stageX=sc.clip('stageX', dxy[0]), stageY=sc.clip('stageY', dxy[1]), **scan3)
        img, ro = sc.frame()
        fb = HC.focus_bracket(sc, HC.make_metric('gradient', step=res_step(sc.cur.get('res'))), n_each_side=3,
                              n_avg=1, log=log, max_extend=1, max_widen=0)
        S['coarse_focus_300x'] = fb
        img, ro = sc.frame()
        Jn, minfo = HC.calibrate_mapping(sc, img, ro, log=log)
        # live 17:24: measured Jn [[0.975 -0.044] [0.108 1.215]] (21 % y scale error, charging / stale rows) put the
        # real particle 4 um off at verify -> rejected. Geometry is reset (rot = srot = 0), so the true mapping is a
        # signed permutation: snap to the nearest one unless the measurement is within 8 % of it.
        Jm = np.asarray(Jn, float)
        cands = [np.array(m, float) for m in ([[1, 0], [0, 1]], [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]],
                                                ([0, 1], [1, 0]), ([0, -1], [1, 0]), ([0, 1], [-1, 0]), ([0, -1], [-1, 0]))]
        near = min(cands, key=lambda m: np.linalg.norm(Jm - m))
        rel = float(np.linalg.norm(Jm - near) / np.linalg.norm(near))
        if rel > 0.08:
            log(f'  mapping: measured Jn off the nearest geometric prior by {rel:.2f} -> using the prior {near.tolist()}')
            Jn = near
        self.Jn = Jn
        S['mapping'] = dict(Jn=np.asarray(Jn).tolist(), **{k: v for k, v in minfo.items() if k in
                                                            ('method', 'verified', 'alternates')})
        img, ro = sc.frame()
        regs = comb_regions(img, ro['pixel'])
        boxes = []
        for r in regs:
            c0 = HC.stage_of_pixel(ro, (r['u0'], r['v0']), Jn, img.shape)
            c1 = HC.stage_of_pixel(ro, (r['u1'], r['v1']), Jn, img.shape)
            boxes.append(dict(x0=min(c0[0], c1[0]), x1=max(c0[0], c1[0]), y0=min(c0[1], c1[1]), y1=max(c0[1], c1[1]),
                              w_m=r['w_m'], h_m=r['h_m'], ratio=r['ratio']))
        # keep comb-like boxes (tall, not huge); template fallback around the device centre
        boxes = [b for b in boxes if 40e-6 <= b['h_m'] <= 260e-6 and 20e-6 <= b['w_m'] <= 140e-6][:2]
        src = 'anisotropy'
        if len(boxes) < 2:
            d3 = device_from_combs(regs, ro['pixel'])
            u2, v2 = (d3[0], d3[1]) if d3 and d3[2] == 2 else HC.image_centre(img.shape)
            dc = HC.stage_of_pixel(ro, (u2, v2), Jn, img.shape)
            tpl = []
            for sgn in (-1, 1):
                # stage that centres content at device + offset: content offset +dx px -> stage -dx (Jn = I)
                off = HC.stage_delta(Jn, 1.0, (sgn * COMB_DX, 0.0))
                cx, cy = dc[0] + off[0], dc[1] + off[1]
                tpl.append(dict(x0=cx - COMB_W / 2, x1=cx + COMB_W / 2, y0=cy - COMB_H / 2, y1=cy + COMB_H / 2,
                                w_m=COMB_W, h_m=COMB_H, ratio=None))
            if not boxes:
                boxes, src = tpl, 'template'
            else:
                b0 = boxes[0]
                bx = (b0['x0'] + b0['x1']) / 2
                other = max(tpl, key=lambda t: abs((t['x0'] + t['x1']) / 2 - bx))
                boxes, src = boxes + [other], 'anisotropy+template'
        marks = []
        for b in boxes:
            for corner in ((b['x0'], b['y0']), (b['x1'], b['y1'])):
                p = HC.pixel_of_stage(ro, corner, Jn, img.shape)
                marks.append((p[0], p[1], 8))
        self.save_png('device_300x', img, marks=marks, caption=f'{ro["mag"]:.0f}x combs ({src})', force=True)
        log(f'  comb regions ({src}): ' + '; '.join(
            f"x {b['x0'] * 1e6:+.0f}..{b['x1'] * 1e6:+.0f} um, y {b['y0'] * 1e6:+.0f}..{b['y1'] * 1e6:+.0f} um"
            for b in boxes))
        S['combs'] = dict(source=src, boxes=boxes, detected=regs)
        return dict(boxes=boxes)

    # 3. gap scan ----------------------------------------------------------------------------------------------------
    def tiles(self, boxes, mag, margin=3e-6, overlap=0.12):
        K = self.HC.field_K(self.sc)
        fw, fh = K / mag, K / mag * 768 / 1024
        out = []
        for b in boxes:
            x0, x1, y0, y1 = b['x0'] - margin, b['x1'] + margin, b['y0'] - 35e-6, b['y1'] + 35e-6  # live 18:18: fingers ran past the 300x comb box -> extend 35 um along the comb
            nx = max(1, math.ceil((x1 - x0 - fw * overlap) / (fw * (1 - overlap))))
            ny = max(1, math.ceil((y1 - y0 - fh * overlap) / (fh * (1 - overlap))))
            xs = [(x0 + x1) / 2] if nx == 1 else list(np.linspace(x0 + fw / 2, x1 - fw / 2, nx))
            ys = [(y0 + y1) / 2] if ny == 1 else list(np.linspace(y0 + fh / 2, y1 - fh / 2, ny))
            for y in ys:
                for x in xs:
                    out.append((float(self.sc.clip('stageX', x)), float(self.sc.clip('stageY', y))))
        return out

    # -- slow frames -------------------------------------------------------------------------------------------------
    def resume_live(self):
        """After a photo (scan frozen): press resume if offered and make the next Scope.frame wait for fresh frames."""
        sc = self.sc
        if 'resume' in (sc.actions or ()):
            try:
                self.sess.act('resume')
            except Exception as e:                       # noqa: BLE001
                self.log(f'  resume failed: {e}')
        sc.dirty = sc.slow_dirty = True
        sc.need_settle = True

    def slow_frame(self, n_live=None):
        """One high-SNR frame at the current field: the built-in photo (slow scan, ~2-3.5 s; what the operator used to
        see the particle at 1.2 kx), then resume live scanning. Photos are skipped at or above a magnification where a
        photo already charged; fallback: ``n_live`` live frames averaged. Returns (img, ro, how)."""
        HC, sc = self.HC, self.sc
        mag = float(sc.cur.get('mag') or 0)
        if self.use_photo and 'photo' in (sc.actions or ()) and mag < self.photo_charge_mag * 0.95:
            r = HC.photo(sc, self.sess, self.log)
            self.resume_live()
            if r is not None:
                img, ro = np.asarray(r[0], np.float64), r[1]
                if ro.get('charging'):
                    self.note_charging(ro)
                    self.photo_charge_mag = min(self.photo_charge_mag, mag)
                    self.log.warn(f'photo charged at {mag:.0f}x: no more photos at >= this magnification')
                else:
                    return img, ro, 'photo'
        n_live = n_live or self.n_avg_tile
        img, ro = self.frames_avg(n_live)
        return img, ro, f'live x{n_live}'

    def reacquire_at_verify(self, mag_back, why):
        """Live 18:55: after the final focus at 10.7 kx the lock lost the particle, and the old recovery (0.6x, nearest
        blob to the IMAGE CENTRE within 8 um) centred on a different blob 6 um away. Re-find at the verify mag
        (where the particle was proven visible) on a slow frame, searching around the LAST KNOWN STAGE POSITION,
        accepting only a blob within 3 um with a similar size; then go straight back to ``mag_back`` on it.
        Focus / stig are left as they are. Returns True if re-found."""
        HC, sc, log = self.HC, self.sc, self.log
        anchor = getattr(self, 'anchor_stage', None)
        if anchor is None:
            return False
        self.guard()
        log.warn(f'{why}: re-acquiring at {self.verify_mag:.0f}x on a slow frame around the last known position '
                 f'({anchor[0] * 1e6:+.2f}, {anchor[1] * 1e6:+.2f}) um')
        sc.set(stageX=sc.clip('stageX', anchor[0]), stageY=sc.clip('stageY', anchor[1]),
               **self.set_slow_scan(sc.clip('mag', self.verify_mag), self.verify_dwell))
        sc.frame()
        img, ro, how = self.slow_frame()
        prior = HC.pixel_of_stage(ro, anchor, self.Jn, np.shape(img))
        d = detect_near(img, ro, prior, self.d_m, 1, search_m=3e-6)
        ok = d is not None and 0.5 * self.d_m <= d['d_m'] <= 2.0 * self.d_m
        self.save_png('reacquire_verify', img, marks=[(d['u'], d['v'], max(6, d['d_px']))] if d else [],
                      caption=f're-acquire {ro["mag"]:.0f}x {how} ({why})', force=True)
        if not ok:
            log(f"  re-acquire: {'no blob' if d is None else 'size %.0f nm vs %.0f nm' % (d['d_m'] * 1e9, self.d_m * 1e9)}"
                f' within 3 um of the last known position')
            return False
        sxy = HC.stage_of_pixel(ro, (d['u'], d['v']), self.Jn, np.shape(img))
        log(f"  re-acquired at {ro['mag']:.0f}x [{how}]: d {d['d_m'] * 1e9:.0f} nm, "
            f"{math.hypot(sxy[0] - anchor[0], sxy[1] - anchor[1]) * 1e6:.2f} um from the last known position")
        self.anchor_stage = tuple(sxy)
        sc.set(stageX=sc.clip('stageX', sxy[0]), stageY=sc.clip('stageY', sxy[1]), mag=sc.clip('mag', mag_back))
        return True

    def set_slow_scan(self, mag, dwell):
        """Live scan for the slow frames (also the photo's base settings on some servers): full res, ``dwell``."""
        kw = dict(mag=self.sc.clip('mag', mag), dwell=self.sc.clip('dwell', dwell))
        if self.sc.has('res'):
            kw['res'] = '1024x768'
        return kw

    # 3. gap scan ----------------------------------------------------------------------------------------------------
    def tiles(self, boxes, mag, margin=2e-6, overlap=0.08):
        K = self.HC.field_K(self.sc)
        fw, fh = K / mag, K / mag * 768 / 1024
        out = []
        for b in boxes:
            x0, x1, y0, y1 = b['x0'] - margin, b['x1'] + margin, b['y0'] - 35e-6, b['y1'] + 35e-6  # live 18:18: fingers ran past the 300x comb box -> extend 35 um along the comb
            nx = max(1, math.ceil((x1 - x0 - fw * overlap) / (fw * (1 - overlap))))
            ny = max(1, math.ceil((y1 - y0 - fh * overlap) / (fh * (1 - overlap))))
            xs = [(x0 + x1) / 2] if nx == 1 else list(np.linspace(x0 + fw / 2, x1 - fw / 2, nx))
            ys = [(y0 + y1) / 2] if ny == 1 else list(np.linspace(y0 + fh / 2, y1 - fh / 2, ny))
            for y in ys:
                for x in xs:
                    out.append((float(self.sc.clip('stageX', x)), float(self.sc.clip('stageY', y))))
        return out

    def scan_combs(self, dev):
        """Focus once (<= ~10 sets, no stig), then one SLOW frame per tile (HFW ~100 um, ~1-2 tiles per comb).
        Live 20261217: 3 x 0.22 us frames per tile gave 18-37 noise blobs per tile and the particle was missed; the
        operator saw it at once in a slow 1.2 kx frame (tests/data/gap_particle_eye_1200x.png)."""
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        K = HC.field_K(sc)
        mag = sc.clip('mag', K / self.tile_hfw)
        pos = self.tiles(dev['boxes'], mag)
        pixel = K / mag / 1024
        S['gap_scan'] = dict(mag=mag, tiles=pos, tile_dwell=self.tile_dwell, tile_results=[])
        # one focus bracket at the scan magnification on the proof mass (holes: x and y edges), fast live frames.
        # At 0.1 um pixels the live stig curves were flat (astigmatism below the pixel): no stig here.
        bx = dev['boxes']
        if len(bx) >= 2:
            mx = sum((b['x0'] + b['x1']) / 2 for b in bx[:2]) / 2
            my = sum((b['y0'] + b['y1']) / 2 for b in bx[:2]) / 2
        else:
            mx, my = S.get('device_100x', {}).get('stage', (sc.cur.get('stageX'), sc.cur.get('stageY')))
        fast = self.scan_for(mag, d_m=0.5e-6, min_native_px=4.0, dose=max(self.dose_cap, 2e-4))
        fkw = {k: v for k, v in fast.items() if not k.startswith('_')}
        sc.set(stageX=sc.clip('stageX', mx), stageY=sc.clip('stageY', my), mag=mag, **fkw)
        img, ro = sc.frame()
        step = fast['_step']
        fb = HC.focus_bracket(sc, iso_metric(step=step), step=HC.depth_step(pixel * step), n_each_side=2, n_avg=1,
                              log=log, max_extend=1, max_widen=0)
        S['gap_scan'].update(focus=fb, focus_site=[mx, my])
        log(f'gap scan: {len(pos)} tile(s) at {mag:.0f}x (HFW {K / mag * 1e6:.0f} um, pixel {pixel * 1e9:.0f} nm), one '
            f'slow frame each (photo, else live dwell {self.tile_dwell * 1e6:.1f} us x3)')
        allc = []
        backed_off = False
        for i, (x, y) in enumerate(pos):
            self.guard()
            kw = dict(stageX=x, stageY=y)
            if i == 0:
                kw.update(self.set_slow_scan(mag, self.tile_dwell))
            sc.set(**kw)
            sc.frame()                                   # settle on the new field (fresh-frame rules) before the photo
            img, ro, how = self.slow_frame()
            if ro.get('charging') and not backed_off:
                backed_off = True                        # back off ONCE: half the live dwell, re-shoot this tile
                self.tile_dwell = max(self.tile_dwell * 0.5, 1e-7)
                log.warn(f'charging on tile {i + 1}: live dwell -> {self.tile_dwell * 1e6:.2f} us, re-shooting')
                sc.set(**self.set_slow_scan(mag, self.tile_dwell))
                img, ro, how = self.slow_frame()
            cands = detect_gap_particles(img, ro['pixel'], 1)
            for c in cands:
                c['sx'], c['sy'] = HC.stage_of_pixel(ro, (c['u'], c['v']), self.Jn, np.shape(img))
                c['tile'] = i
            good = [c for c in cands if c['in_gap'] and c['size_ok']]
            log(f'  tile {i + 1}/{len(pos)} ({x * 1e6:+.0f}, {y * 1e6:+.0f}) um [{how}]: {len(cands)} blob(s), '
                f'{len(good)} in a gap' + (': ' + ', '.join(f"d {c['d_m'] * 1e9:.0f} nm snr {c['snr']:.0f}"
                                                            for c in good[:3]) if good else ''))
            S['gap_scan']['tile_results'].append(dict(stage=[x, y], how=how, n=len(cands), in_gap=len(good),
                                                      charging=bool(ro.get('charging'))))
            self.save_png(f'tile_{i:02d}', img, marks=[(c['u'], c['v'], max(6, c['d_px'])) for c in good[:8]],
                          caption=f'tile {i} {ro["mag"]:.0f}x {how}', force=True)
            allc.extend(cands)
        merged = []
        for c in sorted(allc, key=lambda c: -c['score']):
            for mm in merged:
                if math.hypot(c['sx'] - mm['sx'], c['sy'] - mm['sy']) < 1.0e-6:
                    mm['seen'] += 1
                    break
            else:
                merged.append(dict(c, seen=1))
        merged.sort(key=lambda c: -c['score'])
        S['candidates'] = merged[:12]
        for c in merged[:6]:
            log(f"  cand ({c['sx'] * 1e6:+.2f}, {c['sy'] * 1e6:+.2f}) um: d {c['d_m'] * 1e9:.0f} nm, snr {c['snr']:.0f}, "
                f"aspect {c['aspect']:.1f}, in gap {c['in_gap']} (row {c['gap']['row_m'] * 1e6:.0f} um, col "
                f"{c['gap']['col_m'] * 1e6:.1f} um), seen {c['seen']}x, score {c['score']:.2f}")
        good = [c for c in merged if c['in_gap'] and c['size_ok']]
        if not good:
            raise self.HC.Stop('no particle found inside a comb gap')
        return good

    # 4. verify + zoom -----------------------------------------------------------------------------------------------
    def verify(self, cands, max_n=3):
        """Slow frame at ~3.5 kx on each top candidate; confirmed only when re-detected in a gap within 1.5 um of the
        predicted spot."""
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        K = HC.field_K(sc)
        top = cands[:max_n]
        if len(top) > 1 and top[1]['score'] < 0.35 * top[0]['score']:
            top = top[:1]
        mag = sc.clip('mag', self.verify_mag)
        res = []
        for j, c in enumerate(top):
            self.guard()
            kw = dict(stageX=c['sx'], stageY=c['sy'])
            if j == 0:
                kw.update(self.set_slow_scan(mag, self.verify_dwell))
            sc.set(**kw)
            sc.frame()
            img, ro, how = self.slow_frame()
            prior = HC.pixel_of_stage(ro, (c['sx'], c['sy']), self.Jn, np.shape(img))
            d = detect_near(img, ro, prior, c['d_m'], 1, search_m=VERIFY_SEARCH_M)
            ok = d is not None and (d['in_gap'] or d['gap'].get('open'))
            if d is not None and not ok and c.get('in_gap'):
                # live 18:27: the particle was re-detected 0.10 um from the scan position (snr 259), clearly in the
                # narrow gap, but the gap classifier said 'in gap False' at 3.5 kx (finger bodies look dark like the
                # floor at this mag). The gap test was already passed at the scan mag: re-detection at the same
                # spot with a consistent size confirms it.
                sxy0 = HC.stage_of_pixel(ro, (d['u'], d['v']), self.Jn, np.shape(img))
                moved = math.hypot(sxy0[0] - c['sx'], sxy0[1] - c['sy'])
                if moved <= 1.5e-6 and 0.5 * c['d_m'] <= d['d_m'] <= 2.0 * c['d_m']:
                    ok = True
                    log(f"  verify: in-gap at the scan mag, re-detected {moved * 1e6:.2f} um away with a consistent "
                        f"size -> confirmed (the gap classifier is unreliable at {ro['mag']:.0f}x)")
            rec = dict(cand=[c['sx'], c['sy']], mag=float(ro['mag']), how=how, found=d is not None, confirmed=bool(ok))
            if d is not None:
                sxy = HC.stage_of_pixel(ro, (d['u'], d['v']), self.Jn, np.shape(img))
                rec.update(stage=list(sxy), d_m=d['d_m'], z=d['z'], snr=d['snr'], score=d['score'], in_gap=d['in_gap'],
                           moved_um=math.hypot(sxy[0] - c['sx'], sxy[1] - c['sy']) * 1e6)
                log(f"  verify ({c['sx'] * 1e6:+.2f}, {c['sy'] * 1e6:+.2f}) um at {ro['mag']:.0f}x [{how}]: d "
                    f"{d['d_m'] * 1e9:.0f} nm, snr {d['snr']:.0f}, in gap {d['in_gap']}, moved {rec['moved_um']:.2f} um")
            else:
                log(f"  verify ({c['sx'] * 1e6:+.2f}, {c['sy'] * 1e6:+.2f}) um at {ro['mag']:.0f}x [{how}]: not "
                    f"re-detected within {VERIFY_SEARCH_M * 1e6:.1f} um")
            self.save_png(f'verify_{j}', img, marks=[(d['u'], d['v'], max(6, d['d_px']))] if d else [],
                          caption=f'verify {ro["mag"]:.0f}x {how}', force=True)
            res.append(rec)
        S['verified'] = res
        conf = [r for r in res if r['confirmed']]
        if not conf:
            raise HC.Stop('no candidate confirmed at the verification magnification')
        conf.sort(key=lambda r: -r['score'])
        best = conf[0]
        self.confirmed_in_gap = True   # passed the gap test at the scan mag (+ re-detected at verify)
        self.competing = None
        if len(conf) > 1 and conf[1]['score'] > 0.7 * best['score']:
            self.competing = conf[1]
            log.warn(f"competing candidate at ({conf[1]['stage'][0] * 1e6:+.2f}, {conf[1]['stage'][1] * 1e6:+.2f}) um "
                     f"(score {conf[1]['score']:.2f} vs {best['score']:.2f})")
        _ = K
        return best

    def zoom(self, target):
        """From the verify magnification to the final one: just high enough for ~final_px across (>= 18 px), pixel
        clipped to 15..35 nm (live: 7751x charged; a 0.5-0.8 um particle needs ~4-5 kx). No refocus in the ladder."""
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        d_m = float(target['d_m'])
        pix_f = min(35e-9, max(d_m / self.final_px, min(20.5e-9, d_m / 24.0)))   # 24..26 px (live 17:16: 20 px target measured 19 -> size check failed)
        final_px = d_m / pix_f

        def scan_fn(m):
            return self.scan_for(m, d_m=d_m, min_native_px=8.0)   # medium (>= 0.5 s) frames for navigation; slow lock after

        def step_now():
            return res_step(sc.cur.get('res')) if sc.has('res') else 1

        n_det = [0]

        def det(img, ro, prior):
            st = step_now()
            pixel = float(ro['pixel'])
            # harden: the FIRST frame comes right after a long trip to the proof mass (stig sweep) and back, and the
            # ladder cannot step back from its first mag -> search as wide as verify did (stage repeatability)
            srch = VERIFY_SEARCH_M if n_det[0] == 0 else max(1.5e-6, 6 * pixel * st)
            n_det[0] += 1
            dd = detect_near(img, ro, prior, d_m, st, search_m=srch)
            self.slow_charged(ro)
            return None if dd is None else (dd['u'], dd['v'], dd['d_px'])

        log(f'zoom: target d {d_m * 1e9:.0f} nm -> final pixel {pix_f * 1e9:.1f} nm ({final_px:.0f} px across)')
        z = HC.goto_and_zoom(sc, target['stage'], d_m, final_px, det, log=log, Jn=self.Jn, max_ratio=2.5, tol_px=4.0,
                             max_centre=2, scan_fn=scan_fn, refocus_fn=None, replan=True, min_size_px=6.0)
        if not z['found']:
            # harden: re-acquire ONCE at the verify magnification on a slow frame (where it was proven visible),
            # then run the ladder again from the re-measured stage position
            log.warn('zoom: target lost; re-acquiring at the verify magnification on a slow frame')
            self.guard()
            sc.set(stageX=target['stage'][0], stageY=target['stage'][1],
                   **self.set_slow_scan(sc.clip('mag', self.verify_mag), self.verify_dwell))
            sc.frame()
            img, ro, how = self.slow_frame()
            prior = HC.pixel_of_stage(ro, target['stage'], self.Jn, np.shape(img))
            d = detect_near(img, ro, prior, d_m, 1, search_m=VERIFY_SEARCH_M)
            self.save_png('zoom_reacquire', img, marks=[(d['u'], d['v'], max(6, d['d_px']))] if d else [],
                          caption=f're-acquire {ro["mag"]:.0f}x {how}', force=True)
            if d is not None:
                sxy = HC.stage_of_pixel(ro, (d['u'], d['v']), self.Jn, np.shape(img))
                log(f"  re-acquired at {ro['mag']:.0f}x [{how}]: d {d['d_m'] * 1e9:.0f} nm, moved "
                    f"{math.hypot(sxy[0] - target['stage'][0], sxy[1] - target['stage'][1]) * 1e6:.2f} um")
                n_det[0] = 0
                z = HC.goto_and_zoom(sc, sxy, d_m, final_px, det, log=log, Jn=self.Jn, max_ratio=2.5, tol_px=4.0,
                                     max_centre=2, scan_fn=scan_fn, refocus_fn=None, replan=True, min_size_px=6.0)
        S['zoom'] = {k: v for k, v in z.items() if k not in ('img', 'ro')}
        if not z['found']:
            raise HC.Stop('target lost during the zoom ladder')
        self.save_png('zoom_end', z['img'], marks=[(z['uv'][0], z['uv'][1], max(6, z['size_px'] or 6))],
                      caption=f'{z["mag"]:.0f}x end of ladder', force=True)
        self.d_m = (z['size_px'] or final_px) * float(z['ro']['pixel'])
        return z

    # 5. final focus ------------------------------------------------------------------------------------------------
    def final_scan(self, mag, cap=None):
        """Live scan at the final magnification under the dose cap: coarser res first (target >= 12 native px), then
        one spot step down (once) if still well over the cap."""
        HC, sc, log = self.HC, self.sc, self.log
        s = self.scan_for(mag, d_m=self.d_m, min_native_px=12.0, dose=cap)
        if s['_dose'] > 1.5 * (cap or self.dose_cap) and sc.has('spot') and not self.spot_reduced \
                and float(sc.cur.get('spot') or 2) > SPOT_MIN:
            sp0 = float(sc.cur.get('spot'))
            sc.set(spot=sc.clip('spot', max(SPOT_MIN, sp0 - 1)))
            ro = self.sess.wait(0.2)['readouts']
            sc.probe_current = ro.get('probeCurrent') or sc.probe_current
            self.spot_reduced = True
            log(f'  final dose {s["_dose"]:.1e} > cap: spot {sp0:.0f} -> {sc.cur.get("spot")}, probe current '
                f'{sc.probe_current}')
            s = self.scan_for(mag, d_m=self.d_m, min_native_px=12.0, dose=cap)
        sc.set(**{k: v for k, v in s.items() if not k.startswith('_')})
        return s

    def stig_on_mass(self, mag=3000.0):
        """Coarse-to-fine stigmator + focus on the proof mass (square holes: strong x AND y edges) at ~3 kx.
        Live 17:35: at the final 5.5 kx the particle-ROI curves were pure noise (0.17-0.20), the stig brackets
        (+-0.3) ended near 0 while the operator needed stigX -0.60. Astigmatism is a column property: correct it
        where the signal is strong, then only refocus on the particle at the final mag."""
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        site = S.get('gap_scan', {}).get('focus_site')
        if not site or not sc.has('stigX'):
            log('  stig on mass: no site / no stigmator: skipped')
            return None
        mag = sc.clip('mag', mag)
        pixel = HC.field_K(sc) / mag / 1024
        sk = self.scan_for(mag, d_m=1e-6, min_native_px=6.0, dose=max(self.dose_cap, 2e-4))
        kw = {k: v for k, v in sk.items() if not k.startswith('_')}
        st = sk['_step']
        sc.set(stageX=sc.clip('stageX', site[0]), stageY=sc.clip('stageY', site[1]), mag=mag, **kw)
        sc.frame()
        met = iso_metric(step=st)
        out = dict(mag=mag, site=list(site))
        out['focus0'] = HC.focus_bracket(sc, met, step=HC.depth_step(pixel * st), n_each_side=2, n_avg=1, log=log,
                                         max_extend=1, max_widen=0)

        def score():
            img, ro = sc.frame()
            v = met(img, ro)
            return float(v) if v is not None else float('-inf')

        def sweep(ax, offsets):
            c0 = float(sc.cur.get(ax) or 0.0)
            pts = []
            for o in offsets:
                v = sc.clip(ax, c0 + o)
                sc.set(**{ax: v})
                pts.append((v, score()))
            xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
            fin = np.isfinite(ys)
            if fin.sum() < 3 or float(ys[fin].max() - ys[fin].min()) < 0.03 * abs(float(ys[fin].max())):
                # harden: a flat / noise-only curve must not throw the stigmator to a random +-0.9 edge
                sc.set(**{ax: sc.clip(ax, c0)})
                log(f'  {ax} sweep: flat curve -> kept {c0:+.3f}')
                return dict(best=c0, curve=[[float(x), float(y)] for x, y in pts], flat=True)
            ys = np.where(fin, ys, -np.inf)
            i = int(np.argmax(ys))
            best = float(xs[i])
            if 0 < i < len(xs) - 1 and np.all(np.isfinite(ys[i - 1:i + 2])):   # parabola through the peak + neighbours
                a, b, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
                if a < 0:
                    best = float(np.clip(-b / (2 * a), xs[i - 1], xs[i + 1]))
            sc.set(**{ax: sc.clip(ax, best)})
            log(f'  {ax} sweep: best {best:+.3f}; curve ' + ' '.join(f'{x:+.2f}:{y:.4g}' for x, y in pts))
            return dict(best=best, curve=[[float(x), float(y)] for x, y in pts])
        coarse = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
        fine = (-0.1, 0.0, 0.1)
        out['stigX'] = sweep('stigX', coarse)
        out['stigY'] = sweep('stigY', coarse)
        out['stigX_fine'] = sweep('stigX', fine)
        out['stigY_fine'] = sweep('stigY', fine)
        out['focus1'] = HC.focus_bracket(sc, met, step=0.5 * HC.depth_step(pixel * st), n_each_side=2, n_avg=1,
                                         log=log, max_extend=1, max_widen=0)
        out['stig'] = [sc.cur.get('stigX'), sc.cur.get('stigY')]
        log(f"  stig on mass at {mag:.0f}x: stig {out['stig']}, focus {sc.cur.get('focus')}")
        S['stig_on_mass'] = out
        self.mass_stig_done = True
        return out

    def final_focus(self, z):
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary
        mag = float(sc.cur.get('mag'))
        s = self.final_scan(mag)
        st = s['_step']
        log(f'final focus at {mag:.0f}x: scan {s.get("res")} dwell {s["dwell"]:.2e}, dose/px {s["_dose"]:.1e} C/m^2')
        S['final_scan'] = s
        img, ro = sc.frame()
        c = image_c = HC.image_centre(np.shape(img))
        d = detect_near(img, ro, image_c, self.d_m, st, search_m=2e-6)
        if d is None and self.reacquire_at_verify(mag, 'particle not in the final-focus frame'):
            sc.set(**{k: v for k, v in s.items() if not k.startswith('_')})
            img, ro = sc.frame()
            d = detect_near(img, ro, image_c, self.d_m, st, search_m=2e-6)
        if d is None:
            log.warn('final focus: particle not detected in the frame; focusing on the image centre')
        if d is not None:
            c = (d['u'], d['v'])
        size = (d['d_px'] if d else self.d_m / ro['pixel'])
        ff = final_focus(sc, self.sess, c, size, log, step=st, pre_stig=getattr(self, 'mass_stig_done', False))
        S['final_focus'] = ff
        self.focus_status = ff.get('status')
        self.focus_status_first = ff.get('status_first')

    # 6. finish --------------------------------------------------------------------------------------------------------
    def finish(self, z):
        HC, sc, log, S = self.HC, self.sc, self.log, self.summary

        def st_now():
            return res_step(sc.cur.get('res')) if sc.has('res') else 1

        def uv_fn(img, ro):
            # live 18:38: after the final focus / stig changes the particle had shifted out of the 1.5 um window ->
            # 'target not found' and the run ended. Try 1.5 um, then a wide 6 um window (nearest blob wins).
            dd = detect_near(img, ro, HC.image_centre(np.shape(img)), self.d_m, st_now(), search_m=1.5e-6)
            if dd is None:
                dd = detect_near(img, ro, HC.image_centre(np.shape(img)), self.d_m, st_now(), search_m=6e-6)
                if dd is not None:
                    log(f"  final lock: particle found {math.hypot(dd['u'] - np.shape(img)[1] / 2, dd['v'] - np.shape(img)[0] / 2):.0f} px off-centre (wide search)")
            self.note_charging(ro)
            if dd is None:
                self.save_png('lock_miss', img, caption=f'final lock: not found at {ro["mag"]:.0f}x', force=True)
                return None
            self._last_det = dd
            return dd['u'], dd['v'], dd['d_px']
        self._last_det = None
        mag0 = float(sc.cur.get('mag'))

        def lock_scan(m):
            """Slow lock frames; back off once on charging; if they STILL charge, use the dose-capped scan of the
            zoom / final focus. Harden: live x3 at 1.5 us was at the charging edge at 1240x; at ~5 kx the dose per
            pixel is ~16x higher and the res back-off (<= 2x) cannot fix it -> 'not_charging' would always fail."""
            s_ = self.slow_for(m, d_m=self.d_m, min_native_px=12.0)
            sc.set(**{k: v for k, v in s_.items() if not k.startswith('_')})
            _, r_ = sc.frame()
            if self.slow_charged(r_):               # back off one step, still slow
                s_ = self.slow_for(m, d_m=self.d_m, min_native_px=12.0)
                sc.set(**{k: v for k, v in s_.items() if not k.startswith('_')})
                _, r_ = sc.frame()
            if r_.get('charging'):
                s_ = self.scan_for(m, d_m=self.d_m, min_native_px=12.0)
                sc.set(**{k: v for k, v in s_.items() if not k.startswith('_')})
                log.warn(f'slow lock frames charge at {m:.0f}x: dose-capped scan (res {s_.get("res")}, dwell '
                         f'{s_["dwell"]:.2e} s, dose/px {s_["_dose"]:.1e})')
                for _i in range(2):                 # let the charge decay before the lock frames
                    _, r_ = sc.frame()
                    if not r_.get('charging'):
                        break
            return s_
        sl = lock_scan(mag0)
        S['lock_scan'] = sl
        log(f'final lock on slow frames: res {sl.get("res")} dwell {sl["dwell"]:.2e} s')
        lock = HC.final_lock(sc, uv_fn, log=log, Jn=self.Jn, n_measure=3, tol_px=2.0, max_moves=1)
        if lock is None:
            # one recovery (live 18:55 fix): re-find at the verify mag around the LAST KNOWN STAGE POSITION (the old
            # 0.6x / nearest-to-centre recovery centred on a different blob 6 um away), back to mag0, lock again
            try:
                if self.reacquire_at_verify(mag0, 'final lock: target not found'):
                    lock_scan(mag0)
                    lock = HC.final_lock(sc, uv_fn, log=log, Jn=self.Jn, n_measure=3, tol_px=2.0, max_moves=1)
            except HC.Stop:
                raise
            except Exception as e:                       # noqa: BLE001
                log(f'  final lock recovery failed ({type(e).__name__}: {e})')
        if lock is None:
            raise HC.Stop('target not found for the final lock')
        S['final_lock'] = {k: v for k, v in lock.items() if k not in ('img', 'ro')}
        last = self._last_det
        mag = float(sc.cur.get('mag') or 0)
        ph = None
        if self.use_photo and 'photo' in (sc.actions or ()) and mag < self.photo_charge_mag * 0.95:
            ph = HC.photo(sc, self.sess, log)
        elif self.use_photo:
            log(f'  photo skipped: a photo already charged at {self.photo_charge_mag:.0f}x')
        if ph is not None and ph[1].get('charging'):
            # back off ONCE: resume, halve the live dose, wait for clean frames, re-lock; judge those frames
            S['photo_charging'] = True
            self.photo_charge_mag = min(self.photo_charge_mag, mag)
            log.warn('the sample charged during the photo: resuming one res step coarser (slow frames) and re-locking')
            self.resume_live()
            self.slow_back = min(2, self.slow_back + 1)     # one step coarser, still a SLOW frame (not fast)
            S['final_scan_after_photo'] = lock_scan(mag)    # falls back to the dose-capped scan if still charging
            lock2 = HC.final_lock(sc, uv_fn, log=log, Jn=self.Jn, n_measure=3, tol_px=2.0, max_moves=1)
            if lock2 is None:
                raise HC.Stop('target lost after the photo charged')
            lock, last, ph = lock2, self._last_det, None
            S['final_lock'] = {k: v for k, v in lock.items() if k not in ('img', 'ro')}
        st = st_now() if ph is None else 1
        img, ro = (ph if ph is not None else (lock['img'], lock['ro']))
        dd = detect_near(img, ro, HC.image_centre(np.shape(img)), self.d_m, st, search_m=1.5e-6)
        if dd is None and ph is not None:
            log.warn('particle not re-detected on the photo; checks use the last live frame')
            img, ro, dd, st = lock['img'], lock['ro'], last, st_now()
        h, w = np.shape(img)
        pixel = float(ro['pixel'])
        checks = {}
        if dd is not None:
            r = dd['d_px'] / 2
            cx, cy = HC.image_centre((h, w))
            checks['in_view'] = bool(r + 2 <= dd['u'] <= w - 3 - r and r + 2 <= dd['v'] <= h - 3 - r)
            checks['size_px>=18'] = bool(dd['d_px'] >= 18.0)
            checks['native_px>=9'] = bool(dd['d_px'] / st >= 9.0)
            checks['diameter<1.4um'] = bool(D_MIN <= dd['d_m'] <= D_MAX)
            off_m = math.hypot(dd['u'] - cx, dd['v'] - cy) * pixel
            checks['centred<=0.25um'] = bool(off_m <= 0.25e-6)
            checks['inside_gap'] = bool(dd['in_gap'] or dd['gap'].get('open') or getattr(self, 'confirmed_in_gap', False))
            ans_photo = HC.stage_of_pixel(ro, (dd['u'], dd['v']), self.Jn, (h, w))
            checks['frame_agrees<=0.15um'] = bool(math.hypot(ans_photo[0] - lock['x'], ans_photo[1] - lock['y'])
                                                  <= 0.15e-6)
        else:
            checks['found_in_final_frame'] = False
        checks['lock_spread<=0.15um'] = bool(lock.get('spread_m') is None or lock['spread_m'] <= 0.15e-6)
        checks['not_charging'] = not bool(ro.get('charging'))
        # harden: the last check bracket is only 3 points at half a depth step; on noisy live frames it can end
        # 'edge' although the main bracket found the peak -> accept that when the stig was set on the proof mass
        checks['focus_fit_ok'] = self.focus_status in ('fit', 'argmax') or (
            getattr(self, 'mass_stig_done', False) and (self.focus_status == 'flat' or (
                self.focus_status == 'edge' and getattr(self, 'focus_status_first', None) in ('fit', 'argmax'))))
        checks['no_competing'] = self.competing is None
        checks['no_alarm'] = not bool(getattr(sc, 'alarm', False))
        S['checks'] = checks
        for k, v in checks.items():
            log(f'  check {k:<24} {"ok" if v else "FAIL"}')
        mark = [(dd['u'], dd['v'], max(6, dd['d_px'] / 2 + 4))] if dd else []
        cap = f"{ro['mag']:.0f}x d {dd['d_m'] * 1e9:.0f} nm = {dd['d_px']:.0f} px" if dd else 'not found'
        self.save_png('final', img, marks=mark, caption=cap, force=True)
        ans = dict(x=float(lock['x']), y=float(lock['y']))
        S['answer'] = ans
        S['final'] = dict(mag=ro.get('mag'), pixel=pixel, d_m=dd['d_m'] if dd else None,
                          d_px=dd['d_px'] if dd else None, res_step=st, focus=sc.cur.get('focus'),
                          stig=[sc.cur.get('stigX'), sc.cur.get('stigY')], dose_cap=self.dose_cap,
                          charging_events=self.charging_seen, photo_charge_mag=self.photo_charge_mag)
        log(f"answer estimate: x = {ans['x']:.4e} m, y = {ans['y']:.4e} m  ({ans['x'] * 1e6:+.3f}, "
            f"{ans['y'] * 1e6:+.3f}) um")
        if not all(checks.values()):
            log('NOT answering: a final check failed (' + ', '.join(k for k, v in checks.items() if not v) + ')')
            return ans
        if not self.submit_ok:
            log('all checks passed; no answer sent (run with --submit-practice to answer the practice)')
            return ans
        res = self.sess.submit(x=ans['x'], y=ans['y'])
        S['verdict'] = res
        log(f'PRACTICE answer sent -> {res}')
        return ans


# ==== entry point =======================================================================================================

def solve(client, sandbox=False, submit=False, debug_frames=False, seed=None, det_pixel=0.1e-6, final_px=26.0,
          n_avg_tile=3, log=None, root=None):
    """``root``: output parent dir (default hunt_runs/; files go to <root>/gap_particle/). Tests / dry runs must
    pass a scratch dir so the live run folder hunt_runs/gap_particle/ is never overwritten by a fake."""
    import hunt_common as HC
    log = log or HC.RunLog(TASK, root=root)
    log(f'{PRACTICE_ID}: {"sandbox (no answer)" if sandbox else "practice"}'
        + (', answer allowed' if submit and not sandbox else ', no answer'))
    if sandbox:
        sess = HC.open_sandbox(client, PRACTICE_ID, log=log, seed=seed)
        budget = None
    else:
        sess = HC.open_practice(client, PRACTICE_ID, log=log, allow_submit=bool(submit), max_submits=1)
        if sess is None:
            log.save(stopped='practice not opened')
            return None
        budget = (getattr(sess, 'entry', None) or {}).get('budget')
    solver = GapSolver(sess, log, submit=submit and not sandbox, debug_frames=debug_frames, det_pixel=det_pixel,
                       final_px=final_px, n_avg_tile=n_avg_tile, budget=budget)
    ans = None
    try:
        ans = solver.run()
    except HC.Stop as e:
        log(f'STOP: {e}')
        log.summary['stopped'] = str(e)
    finally:
        try:
            log.summary['run_state'] = (sess.state() or {}).get('run')
        except Exception:                                # noqa: BLE001
            pass
        log.summary['writes'] = sess.writes
        log.summary['frames'] = getattr(getattr(solver, 'sc', None), 'frames', None)
        p = log.save()
        log(f'summary: {p}')
        sess.close()
    return dict(answer=ans, summary=log.summary, solver=solver, session=sess)


def main(argv=None):
    _purge_helper_modules()
    ap = argparse.ArgumentParser(description='PRACTICE-ONLY gap-particle solver for ' + PRACTICE_ID)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox session (specimen soimems), no answer')
    ap.add_argument('--debug-frames', action='store_true', help='save every tile / verify frame as PNG')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    ap.add_argument('--det-pixel', type=float, default=0.1e-6, help='gap-scan pixel [m] (default 1e-7 = HFW 102 um)')
    ap.add_argument('--final-px', type=float, default=26.0, help='particle diameter at the end [px] (default 26)')
    ap.add_argument('--tile-avg', type=int, default=3, help='live frames averaged per tile when no photo (default 3)')
    a = ap.parse_args(argv)
    import hunt_common as HC
    client = HC.client_from_env()
    try:
        from semtwin import TwinError
    except Exception:                                    # noqa: BLE001
        TwinError = RuntimeError                         # noqa: N806
    try:
        r = solve(client, sandbox=a.sandbox, submit=a.submit_practice, debug_frames=a.debug_frames, seed=a.seed,
                  det_pixel=a.det_pixel, final_px=a.final_px, n_avg_tile=a.tile_avg)
        return 0 if r and r.get('answer') else 1
    except TwinError as e:
        print(f'server refused: {getattr(e, "status", "")} {getattr(e, "code", "")}: {getattr(e, "detail", e)}')
        return 2
    except HC.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    finally:
        try:
            client.close()
        except Exception:                                # noqa: BLE001
            pass


def _in_ipython():
    try:
        return __IPYTHON__                               # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    rc = main()
    if not _in_ipython():
        sys.exit(rc)
