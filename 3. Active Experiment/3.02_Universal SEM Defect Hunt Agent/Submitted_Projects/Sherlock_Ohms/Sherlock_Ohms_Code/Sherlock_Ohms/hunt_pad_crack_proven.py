# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver for ``try-hunt-pad-crack`` ("Cracked pad", specimen soimems).

Task: find the MIDDLE of a narrow crack in a gold contact pad; answer stage X, Y [m] within 1.5 um; at submission
the target must be in view, >= 15 px across and sharp. Start: stage off centre, tilted, rotated; column misaligned;
out of focus; dust and other defects; automatic corrections locked.

Pipeline (built on hunt_common.py; the parts that worked on the particle task are reused as is):
  1. open the practice run (hard-coded id; the scored id is refused by hunt_common.SafeSession) or a sandbox
  2. setup_column: geometry reset (tilt/rot/srot/beam shift -> 0, focus = stage wd), gun + aperture alignment from
     the panel meters, spot reduction (dose)
  3. low-mag slow survey (100x, whole stage range in ~4 frames) + mapping calibration; gold pads = bright, square,
     25-130 um compact regions (traces removed by a morphological opening); a crack hint is looked for in each pad
  4. first pad: zoom ladder (<= 2.5x per step, re-detection, centring) with a coarse focus bracket on the way, then a
     symmetric focus bracket on the pad at the inspection magnification (pad ~ 70 % of the frame height)
  5. every pad inspected at that scale (one stage move each): crack = thin elongated DARK line inside the pad
     (oriented line filter on a vertically median-filtered darkness map, anisotropy and elongation checks; compact
     dust is rejected, lines parallel to and hugging the pad edge are penalised); fallback 2x2 tiles at 2x mag
  6. final magnification: the crack spans ~50 px (30-60 px: >= 15 px across, and a blur limit in px is easiest
     to meet at a modest mag); a zoom out from the inspection mag = one move + re-detection (ladder if zooming in)
  7. final focus in ONE function ``final_focus``: fine_focus.fine_focus when that shared module exists and returns
     'ok', else hunt_common brackets (focus +-3 depth steps, stig +-1 step/axis, refocus if stig moved; <= ~16
     sets), gradient metric around the crack, curves logged; NO practice-specific focus priors
  8. final_lock on the crack midpoint, photo, re-measure on the photo, checks, answer only with --submit-practice

Spyder:  %run hunt_pad_crack.py                (locate + verify)
         %run hunt_pad_crack.py --submit-practice (send 1 answer)
         %run ... --sandbox  (unscored sandbox dry run, never answers)     --debug-frames (save annotated PNGs)
Needs SEMTWIN_URL / SEMTWIN_KEY in the environment (the key is never printed or logged).
Logs: hunt_runs/pad_crack/ (log.txt, summary.json, PNGs).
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

_HELPERS = ('hunt_common', 'hunt_particle_find', 'proposals', 'scan_detect', 'focus', 'mapping_zoom', 'zoom_final',
            'align_column', 'rank_real', 'focus_edge', 'focus_finish', 'fine_focus')


def _purge_helper_modules():
    """Spyder %run keeps modules cached between runs: drop them so the files on disk are used."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPERS:
            sys.modules.pop(name, None)


if __name__ == '__main__':
    _purge_helper_modules()

import hunt_common as HC  # noqa: E402

try:                                                   # shared fast high-mag focus (optional, built separately)
    import fine_focus as FF  # noqa: E402
except ImportError:
    FF = None

PRACTICE_ID = 'try-hunt-pad-crack'           # hard-coded; the scored id 'hunt-pad-crack' is refused by HC
TASK = 'pad_crack'
BUDGET = dict(time=1200.0, actions=420, answers=3)
TOLERANCE = 1.5e-6           # [m]
MIN_SIZE_PX = 15             # target >= 15 px across at submission

# survey / pads
SURVEY_MAX_PIXEL = 1.5e-6    # [m] survey pixel (100x on this instrument: 1.24 um)
PAD_SIZE_RANGE = (25e-6, 130e-6)   # [m] side of a contact pad (sandbox soimems: ~50-75 um)
MAX_PADS = 20
INSPECT_FRAC = 0.70          # pad side spans this fraction of the frame height when inspected
INSPECT_MAG_MAX = 3000.0

# crack detector
P_WORK = 0.12e-6             # [m] working pixel of the crack detector (images are block-averaged to it)
LINE_LEN = 15                # [work px] oriented line filter length
N_ANG = 12                   # orientations (15 deg)
K_LINE = 5.0                 # line threshold [robust sd above the median response]
CRACK_MIN_LEN = 4e-6         # [m]
CRACK_MIN_ELONG = 5.0
CRACK_MAX_WIDTH = 1.5e-6      # [m] 'narrow' crack; wider dark lines (comb gaps, trenches) are rejected
CRACK_MIN_DEPTH = 3.0         # crack darker than both sides by >= this many noise sd (smoothed)
EDGE_PARALLEL_DEG = 10.0
EDGE_BAND_FRAC = 0.15

# final
FINAL_LEN_PX = 36            # crack length at the answer [px]: 18-40 px (>= 15 required; review: no over-zoom)
FINAL_SPAN = 0.55            # (final_len_px helper) max fraction of the frame the crack may span
FINAL_MIN_LEN_PX = 30
FINAL_MAX_LEN_PX = 600
DWELL_FAST = 1.0e-6
DWELL_MIN_NAV = 0.65e-6      # floor for focus / navigation frames: ~0.5 s per 1024x768 frame
DWELL_SLOW = 2.0e-6          # 1024x768 -> ~1.6 s/frame: every detect / verify frame is a slow frame
TILE_MAG_MAX = 4000.0        # review: fallback tiles never zoom past this (charging seen live at ~7700x)
COMPETE_RATIO = 0.67         # a second crack with score >= this x the best one = competing candidate
USE_PHOTO = True
DETECTOR = 'bse'             # gold pads: strong Z contrast in BSE (missing_pillars_v7 also images in BSE)


# ======================================================================================================================
# image helpers (pure numpy, offline-testable)
# ======================================================================================================================

def _H():
    return HC._H()


def to_grid(img):
    """Image on the 1024 x 768 grid (block-repeat a reduced-resolution frame) as float64."""
    a = np.asarray(img, np.float64)
    h, w = a.shape[:2]
    if w < 1024 and 1024 % w == 0 and h * (1024 // w) == 768:
        s = 1024 // w
        a = np.repeat(np.repeat(a, s, 0), s, 1)
    return a


def block_mean(a, ds):
    ds = int(max(1, ds))
    if ds == 1:
        return np.asarray(a, np.float64)
    h, w = a.shape
    h2, w2 = h // ds, w // ds
    return a[:h2 * ds, :w2 * ds].reshape(h2, ds, w2, ds).mean(axis=(1, 3))


def vmed3(a):
    """Median over 3 rows: removes the 1-row scan streaks ('dashes') seen in every live/sandbox frame."""
    p = np.pad(a, ((1, 1), (0, 0)), mode='edge')
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def erode(mask, r):
    r = int(r)
    if r <= 0:
        return mask.copy()
    return _H().box_blur(mask.astype(np.float64), r) > 1 - 1e-9


def dilate(mask, r):
    r = int(r)
    if r <= 0:
        return mask.copy()
    return _H().box_blur(mask.astype(np.float64), r) > 1e-9


def otsu(values, bins=256):
    v = np.asarray(values, np.float64).ravel()
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return lo, 0.0
    h, e = np.histogram(v, bins=bins, range=(lo, hi))
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    i = int(np.argmax(between))
    return float(c[i]), float(m1[i] - m0[i])


def robust_sd(x):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0:
        return 1.0
    return max(1.4826 * float(np.median(np.abs(x - np.median(x)))), 1e-9)


def _shift(a, dy, dx):
    """a shifted so that out[y, x] = a[y + dy, x + dx] (edge clamped)."""
    h, w = a.shape
    dy, dx = int(np.clip(dy, 1 - h, h - 1)), int(np.clip(dx, 1 - w, w - 1))
    if dy == 0 and dx == 0:
        return a
    out = np.empty_like(a)
    sy0, sy1 = max(0, dy), min(h, h + dy)            # source rows
    ty0 = max(0, -dy)
    sx0, sx1 = max(0, dx), min(w, w + dx)
    tx0 = max(0, -dx)
    out[ty0:ty0 + (sy1 - sy0), tx0:tx0 + (sx1 - sx0)] = a[sy0:sy1, sx0:sx1]
    if ty0 > 0:
        out[:ty0] = out[ty0]
    if ty0 + (sy1 - sy0) < h:
        out[ty0 + (sy1 - sy0):] = out[ty0 + (sy1 - sy0) - 1]
    if tx0 > 0:
        out[:, :tx0] = out[:, tx0:tx0 + 1]
    if tx0 + (sx1 - sx0) < w:
        out[:, tx0 + (sx1 - sx0):] = out[:, tx0 + (sx1 - sx0) - 1:tx0 + (sx1 - sx0)]
    return out


def valley_filter(sm, sig, offsets=(3, 6), length=LINE_LEN, n_ang=N_ANG):
    """Oriented symmetric-valley response. For each orientation theta: valley depth
    D = min(sm(x + d n), sm(x - d n)) - sm(x) (n = normal, best over ``offsets`` d), in noise units, clipped, then
    averaged along theta over ``length`` px. A step edge (bright on one side only) and wide dark areas give ~0;
    a narrow dark line with bright on BOTH sides gives D > 0 along its length.
    Returns (R_max, R_perp, angle index, angles)."""
    angs = np.arange(n_ang) * math.pi / n_ang
    half = (length - 1) / 2.0
    ts = np.linspace(-half, half, int(length))
    resp = []
    for a in angs:
        c, s = math.cos(a), math.sin(a)
        nx, ny = -s, c
        D = None
        for d in offsets:
            p = _shift(sm, int(round(d * ny)), int(round(d * nx)))
            m = _shift(sm, -int(round(d * ny)), -int(round(d * nx)))
            Dd = np.minimum(p, m) - sm
            D = Dd if D is None else np.maximum(D, Dd)
        z = np.clip(D / sig, -2.0, 8.0)
        acc = np.zeros_like(z)
        for t in ts:
            acc += _shift(z, int(round(t * s)), int(round(t * c)))
        resp.append(acc / len(ts))
    R = np.stack(resp)
    k = np.argmax(R, axis=0)
    rmax = np.take_along_axis(R, k[None], 0)[0]
    perp = np.take_along_axis(R, ((k + n_ang // 2) % n_ang)[None], 0)[0]
    return rmax, perp, k, angs


# ---- pads ------------------------------------------------------------------------------------------------------------

def detect_pads(img, pixel, size_range=PAD_SIZE_RANGE, k=6.0, border=2, n_levels=14):
    """Gold contact pads in a low-mag frame: bright, compact, square regions of side within ``size_range`` [m].

    Multi-threshold (MSER-like, robust to a platform / substrate background of any level): the smoothed frame is
    thresholded at ``n_levels`` levels between its median and 99.9th percentile; at each level a morphological
    opening removes wire traces narrower than ~half the smallest pad; components with side in range, fill >= 0.6
    and bbox aspect 0.55..1.8 are kept if brighter than the ring around them by > ``k`` noise sigmas. Duplicates
    across levels are merged (best contrast x fill). Returns dicts sorted by score, coordinates on the 1024 grid:
    u, v, size_m, w_px, h_px, box (x0, y0, x1, y1), contrast (sigma), fill, aspect, border, score."""
    H = _H()
    a = to_grid(img)
    ds = max(1, int(size_range[0] / pixel / 8))
    b = vmed3(block_mean(a, ds))
    pw = pixel * ds
    s = H.box_blur(b, 2)
    sig = max(robust_sd(s - H.box_blur(s, 3)) * 1.2, H.noise_sigma(b) / 6.0, 1e-6)
    h, w = b.shape
    r_open = max(1, int(0.25 * size_range[0] / pw))
    lo_px, hi_px = size_range[0] / pw, size_range[1] / pw
    lv = np.linspace(np.percentile(s, 50), np.percentile(s, 99.9), n_levels + 2)[1:-1]
    found = []
    for T in lv:
        mask = s > T
        mask = dilate(erode(mask, r_open), r_open) & mask
        lab, n = H.label(mask)
        if n == 0:
            continue
        st = H.region_stats(lab, n)
        for i in range(1, n + 1):
            area = st['area'][i]
            if not (0.5 * lo_px ** 2 <= area <= 1.3 * hi_px ** 2):
                continue
            x0, y0, x1, y1 = int(st['x0'][i]), int(st['y0'][i]), int(st['x1'][i]), int(st['y1'][i])
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            side = math.sqrt(area) * pw
            if not (size_range[0] <= side <= size_range[1]):
                continue
            fill = area / float(bw * bh)
            aspect = bw / float(bh)
            if fill < 0.6 or not (0.55 <= aspect <= 1.8):
                continue
            m = max(3, int(0.3 * max(bw, bh)))
            X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m + 1), min(h, y1 + m + 1)
            inner = s[y0:y1 + 1, x0:x1 + 1][lab[y0:y1 + 1, x0:x1 + 1] == i]
            outer_box = s[Y0:Y1, X0:X1]
            ring = np.ones(outer_box.shape, bool)
            ring[y0 - Y0:y1 - Y0 + 1, x0 - X0:x1 - X0 + 1] = False
            if ring.sum() < 10:
                continue
            ring_v = np.median(outer_box[ring])
            contrast = float((np.median(inner) - ring_v) / sig)
            if contrast < k:
                continue
            on_border = x0 <= border or y0 <= border or x1 >= w - 1 - border or y1 >= h - 1 - border
            squareness = min(aspect, 1 / aspect)
            score = contrast * fill * squareness * (0.5 if on_border else 1.0)
            g = lambda q: (q + 0.5) * ds - 0.5          # noqa: E731  work px -> grid px
            found.append(dict(u=float(g(st['cx'][i])), v=float(g(st['cy'][i])), size_m=float(side),
                              w_px=float(bw * ds), h_px=float(bh * ds),
                              box=[float(x0 * ds), float(y0 * ds), float((x1 + 1) * ds - 1), float((y1 + 1) * ds - 1)],
                              contrast=contrast, fill=float(fill), aspect=float(aspect), border=bool(on_border),
                              score=float(score)))
    found.sort(key=lambda d: -d['score'])
    out = []
    for d in found:                                   # same pad at several levels: keep the best
        if any(math.hypot(d['u'] - o['u'], d['v'] - o['v']) < 0.5 * max(o['w_px'], o['h_px']) for o in out):
            continue
        out.append(d)
    return out


def segment_pad(img, pixel, prior=None, hb_m=1.2e-6, min_sep=6.0):
    """Bright pad region in a zoomed frame (pad = large fraction of the field): Otsu threshold of a heavily blurred
    image (closes the crack and dust), component containing / nearest ``prior`` (grid px; default centre), holes
    filled. Returns (mask on the 1024 grid, info) - info['whole'] True when the frame is not bimodal (pad fills it)."""
    H = _H()
    a = to_grid(img)
    ds = max(1, int(round(P_WORK / pixel)))
    b = vmed3(block_mean(a, ds))
    r = max(3, int(round(hb_m / (pixel * ds))))
    hb = H.box_blur(b, r)
    thr, sep = otsu(hb[::2, ::2])
    sig = max(H.noise_sigma(b) / (2 * r + 1), 1e-6)
    hi = hb > thr
    frac = float(hi.mean())
    info = dict(threshold=thr, separation_sigma=float(sep / sig), bright_frac=frac, ds=ds)
    if sep < min_sep * sig or sep < 0.05 * max(float(np.median(hb)), 1.0) or frac > 0.97 or frac < 0.03:
        m = np.ones_like(hi)
        info['whole'] = True
    else:
        lab, n = H.label(hi)
        h, w = hi.shape
        if prior is None:
            prior = HC.image_centre()
        py = int(np.clip(round((prior[1] + 0.5) / ds - 0.5), 0, h - 1))
        px = int(np.clip(round((prior[0] + 0.5) / ds - 0.5), 0, w - 1))
        L = lab[py, px]
        if L == 0:
            ys, xs = np.nonzero(lab)
            j = int(np.argmin((ys - py) ** 2 + (xs - px) ** 2))
            L = lab[ys[j], xs[j]]
        m = H.fill_holes(lab == L)
        info['whole'] = False
        ys, xs = np.nonzero(m)
        info['box'] = [float(xs.min() * ds), float(ys.min() * ds), float((xs.max() + 1) * ds - 1),
                       float((ys.max() + 1) * ds - 1)]
        info['area_frac'] = float(m.mean())
    info['mask_ds'] = m
    return m, info


def pad_near(img, ro, prior, exp_size_px=None, search_frac=0.45):
    """Detect for goto_and_zoom: the pad nearest ``prior`` -> (u, v, size_px) or None. Uses the multi-threshold
    ``detect_pads`` with a size range around the expected side (robust to platform / substrate levels)."""
    pixel = float(ro['pixel'])
    if exp_size_px:
        rng = (0.6 * exp_size_px * pixel, 1.6 * exp_size_px * pixel)
    else:
        rng = PAD_SIZE_RANGE
    pads = detect_pads(img, pixel, size_range=rng, k=4.0, border=-1)
    pads = [p for p in pads if math.hypot(p['u'] - prior[0], p['v'] - prior[1]) <= search_frac * 1024]
    if not pads:
        return None
    p = min(pads, key=lambda p: math.hypot(p['u'] - prior[0], p['v'] - prior[1]))
    return p['u'], p['v'], math.sqrt(p['w_px'] * p['h_px'])


# ---- cracks ----------------------------------------------------------------------------------------------------------

def _geom(xs, ys, wts):
    """Principal axis and ends of a pixel set (ends = mean of the pixels within 2 px of the extreme projections)."""
    wsum = float(wts.sum())
    cx, cy = float((xs * wts).sum() / wsum), float((ys * wts).sum() / wsum)
    dx, dy = xs - cx, ys - cy
    C = np.array([[np.sum(wts * dx * dx), np.sum(wts * dx * dy)], [np.sum(wts * dx * dy), np.sum(wts * dy * dy)]])
    ev, evec = np.linalg.eigh(C / wsum)
    e = evec[:, 1]
    proj = dx * e[0] + dy * e[1]
    pmin, pmax = float(proj.min()), float(proj.max())
    end0, end1 = proj <= pmin + 2.0, proj >= pmax - 2.0
    P0 = np.array([xs[end0].mean(), ys[end0].mean()])
    P1 = np.array([xs[end1].mean(), ys[end1].mean()])
    return dict(xs=xs, ys=ys, w=wts, e=e, P0=P0, P1=P1, extent=float(np.hypot(*(P1 - P0))), c=np.array([cx, cy]))


def _link_fragments(comps, L, max_ang_deg=20.0):
    """Join collinear pieces of one crack (a jagged crack, dust on it or a faint stretch splits it): two pieces are
    joined when their axes agree within ``max_ang_deg``, the nearest ends are < max(2 L, 0.3 x the longer extent)
    apart, and the gap direction agrees with the axes (for gaps > 3 px)."""
    comps = list(comps)
    changed = True
    while changed and len(comps) > 1:
        changed = False
        for a in range(len(comps)):
            for b in range(a + 1, len(comps)):
                A, B = comps[a], comps[b]
                if (A['extent'] < 4 and B['extent'] < 4) or not (A.get('seeded') or B.get('seeded')):
                    continue
                cosab = abs(float(A['e'] @ B['e']))
                if cosab < math.cos(math.radians(max_ang_deg)):
                    continue
                ends = [(np.hypot(*(p - q)), p, q) for p in (A['P0'], A['P1']) for q in (B['P0'], B['P1'])]
                g, p, q = min(ends, key=lambda t: t[0])
                if g > max(2.5 * L, 0.3 * max(A['extent'], B['extent'])):
                    continue
                if g > 3:
                    d = (q - p) / g
                    ref = A['e'] if A['extent'] >= B['extent'] else B['e']
                    if abs(float(d @ ref)) < math.cos(math.radians(30.0)):
                        continue
                xs = np.concatenate([A['xs'], B['xs']])
                ys = np.concatenate([A['ys'], B['ys']])
                ws = np.concatenate([A['w'], B['w']])
                comps[a] = _geom(xs, ys, ws)
                comps[a]['seeded'] = bool(A.get('seeded') or B.get('seeded'))
                comps.pop(b)
                changed = True
                break
            if changed:
                break
    return comps


def _trim_blob_ends(G, bin_px=2.0, factor=2.5):
    """Drop thick stretches at the ends of a crack component (a dust grain sitting on / next to a crack end makes
    the response blob wider there and would pull the end - hence the midpoint - outwards)."""
    xs, ys, w = G['xs'], G['ys'], G['w']
    e = G['e']
    nrm = np.array([-e[1], e[0]])
    pr = (xs - G['c'][0]) * e[0] + (ys - G['c'][1]) * e[1]
    pp = (xs - G['c'][0]) * nrm[0] + (ys - G['c'][1]) * nrm[1]
    b = np.floor((pr - pr.min()) / bin_px).astype(int)
    nb = int(b.max()) + 1
    if nb < 6:
        return G
    lo = np.full(nb, np.inf)
    hi = np.full(nb, -np.inf)
    np.minimum.at(lo, b, pp)
    np.maximum.at(hi, b, pp)
    spread = np.where(np.isfinite(lo), hi - lo + 1, np.nan)
    med = float(np.nanmedian(spread))
    thick = spread > factor * max(med, 2.0)
    i0, i1 = 0, nb - 1
    q = max(2, nb // 4)
    for j in range(q, -1, -1):                       # last thick bin of a mostly-thick end run
        if thick[j] and np.mean(thick[:j + 1]) >= 0.5:
            i0 = j + 1
            break
    for j in range(nb - 1 - q, nb):
        if thick[j] and np.mean(thick[j:]) >= 0.5:
            i1 = j - 1
            break
    if i0 == 0 and i1 == nb - 1:
        return G
    keep = (b >= i0) & (b <= i1)
    if keep.sum() < 6:
        return G
    G2 = _geom(xs[keep], ys[keep], w[keep])
    G2['trimmed'] = (i0, nb - 1 - i1)
    return G2


def detect_cracks(img, pixel, prior=None, pad_mask=None, search_px=None, min_len_m=CRACK_MIN_LEN, width_m=None,
                  p_work=P_WORK, line_len=LINE_LEN, k_line=K_LINE, debug=False):
    """Narrow dark cracks inside a bright pad.

    The frame is block-averaged to the working pixel (``p_work``) and median-filtered over 3 rows (scan streaks).
    Inside the pad (``segment_pad`` unless a grid ``pad_mask`` is given) an oriented symmetric-valley filter
    (``valley_filter``: darker than BOTH sides at +-d across, averaged ``line_len`` px along) gives the line
    response R; step edges (pad border, frame ring, moat), wide dust and the flat pad give ~0, compact dust responds
    in every direction (low anisotropy). Hysteresis: seeds R > median + ``k_line`` robust sd, grown over
    R > median + 2.5 sd with anisotropy > 0.3. Each component: principal axis, ends = mean of the pixels at the
    extreme projections (the filter smears both ends equally, so the midpoint is unbiased), midpoint = mean of the
    ends, width from the perpendicular intensity profile. Kept when length >= ``min_len_m`` and elongation
    >= CRACK_MIN_ELONG.

    Returns (list of cracks sorted by score, info). Crack dict (1024-grid px unless noted): u, v (midpoint), p0, p1
    (ends), length_px, width_px, length_m, width_m, angle (rad, image axes), snr, aniso, elong, score, edge_parallel,
    box (x0, y0, x1, y1).
    """
    H = _H()
    a = to_grid(img)
    ds = max(1, int(round(p_work / pixel)))
    b = vmed3(block_mean(a, ds))
    pw = pixel * ds
    h, w = b.shape
    if pad_mask is None:
        _, pinfo = segment_pad(img, pixel, prior)
        pm = pinfo['mask_ds']
    else:
        pm = block_mean(np.asarray(pad_mask, np.float64), ds) > 0.5 if ds > 1 else np.asarray(pad_mask, bool)
        pinfo = dict(whole=False, ds=ds)
    if width_m:
        dw = max(2, int(round(0.5 * width_m / pw)) + 2)
        offsets = (dw, 2 * dw) if dw <= 6 else (dw,)
    else:
        offsets = (3, 6)
    L = int(line_len)
    sm = H.box_blur(b, 1)
    sig = max(H.noise_sigma(b) / 3.0, 1e-6)
    dmax = max(offsets)
    margin = L // 2 + dmax + 1
    frame = np.zeros((h, w), bool)
    frame[margin:h - margin, margin:w - margin] = True
    interior = erode(pm, max(3, dmax // 2)) & frame
    if search_px is not None and prior is not None:
        yy, xx = np.mgrid[0:h, 0:w]
        pu, pv = (prior[0] + 0.5) / ds - 0.5, (prior[1] + 0.5) / ds - 0.5
        interior &= (xx - pu) ** 2 + (yy - pv) ** 2 <= (search_px / ds) ** 2
    info = dict(ds=ds, work_pixel=pw, offsets=list(offsets), line_len=L, pad_whole=bool(pinfo.get('whole')),
                interior_frac=float(interior.mean()))
    if interior.sum() < 4 * L * L:
        info['reason'] = 'pad interior too small'
        return [], info
    rmax, rperp, kidx, angs = valley_filter(sm, sig, offsets, L)
    rv = rmax[interior]
    med, rsd = float(np.median(rv)), robust_sd(rv)
    thr = max(med + k_line * rsd, 1.0)
    aniso_map = (rmax - rperp) / np.maximum(rmax, 1e-9)
    seed = (rmax > thr) & (aniso_map > 0.5) & interior
    grow = (rmax > max(med + 2.5 * rsd, 0.5)) & (aniso_map > 0.3) & interior
    info.update(noise_sd=sig, r_median=med, r_sd=rsd, r_thr=thr, n_seed=int(seed.sum()))
    lab, n = H.label(grow)
    keep = np.unique(lab[seed])
    keep = keep[keep > 0]
    comps = []
    st_ = H.region_stats(lab, n)
    for i in keep:
        if st_['area'][i] < 6:
            continue
        ys, xs = np.nonzero(lab[int(st_['y0'][i]):int(st_['y1'][i]) + 1, int(st_['x0'][i]):int(st_['x1'][i]) + 1] == i)
        ys, xs = ys + int(st_['y0'][i]), xs + int(st_['x0'][i])
        G = _geom(xs, ys, np.maximum(rmax[ys, xs], 1e-6))
        G['seeded'] = True
        comps.append(G)
    comps = _link_fragments(comps, L)
    info['n_fragments'] = int(len(keep))
    cracks = []
    for G in comps:
        xs, ys, wts = G['xs'], G['ys'], G['w']
        if len(xs) < max(6, L // 2):
            continue
        # ends at HALF the core response: the along-line average falls to 1/2 exactly where the window is centred
        # on the true end (unbiased ends; the low hysteresis level reaches ~L/2 beyond them)
        rv0 = rmax[ys, xs]
        core_r = float(np.median(rv0[rv0 >= np.median(rv0)]))
        sub = rv0 >= 0.5 * core_r
        if sub.sum() >= 6:
            G = _geom(xs[sub], ys[sub], wts[sub])
            G = _trim_blob_ends(G)
        e, P0, P1 = G['e'], G['P0'], G['P1']
        nrm = np.array([-e[1], e[0]])
        mid = 0.5 * (P0 + P1)
        extent = float(np.hypot(*(P1 - P0)))
        length_w = max(1.0, extent)
        # width: perpendicular darkness profile (aligned on the minimum) around the middle third
        prof = []
        hb = 3 * dmax
        pr_ = (xs - mid[0]) * e[0] + (ys - mid[1]) * e[1]
        rv_ = rmax[ys, xs]
        for t in np.linspace(-extent / 4, extent / 4, 9):
            sel_ = np.abs(pr_ - t) <= 1.5
            if not sel_.any():
                continue
            k_ = int(np.argmax(np.where(sel_, rv_, -np.inf)))
            q = np.array([xs[k_], ys[k_]], float)
            line = []
            for sidx in range(-hb, hb + 1):
                xq, yq = int(round(q[0] + sidx * nrm[0])), int(round(q[1] + sidx * nrm[1]))
                line.append(sm[yq, xq] if 0 <= xq < w and 0 <= yq < h else np.nan)
            line = np.array(line, float)
            if np.isfinite(line).sum() < hb:
                continue
            j = int(np.nanargmin(line[hb - dmax:hb + dmax + 1])) + hb - dmax
            sh = np.full(2 * hb + 1, np.nan)
            lo_, hi_ = max(0, j - hb), min(2 * hb + 1, j + hb + 1)
            sh[hb - (j - lo_):hb + (hi_ - j)] = line[lo_:hi_]
            prof.append(sh)
        width_w = None
        depth = None
        if prof:
            with np.errstate(all='ignore'):
                pr = np.nanmean(np.array(prof), axis=0)
            core = pr[hb]
            side = np.nanmedian(np.concatenate([pr[:max(1, hb - 2 * dmax)], pr[min(len(pr) - 1, hb + 2 * dmax):]]))
            depth = float(side - core)
            if depth > 0:
                width_w = float(np.sum(pr <= core + 0.5 * depth))
        aniso = float(np.mean(aniso_map[ys, xs]))
        snr = float(np.mean(rmax[ys, xs]) / rsd)
        length_m = length_w * pw
        ang = math.atan2(e[1], e[0]) % math.pi
        g = lambda q: (np.asarray(q, float) + 0.5) * ds - 0.5   # noqa: E731
        elong = length_w / max(width_w or 1.0, 1.0)
        c = dict(u=float(g(mid[0])), v=float(g(mid[1])), p0=g(P0).tolist(), p1=g(P1).tolist(),
                 length_px=float(length_w * ds), width_px=(float(width_w * ds) if width_w else None),
                 length_m=float(length_m), width_m=(float(width_w * pw) if width_w else None), angle=float(ang),
                 snr=snr, aniso=aniso, elong=float(elong), depth_sigma=(depth / sig if depth else None),
                 n_px=int(len(xs)))
        c['box'] = [min(c['p0'][0], c['p1'][0]), min(c['p0'][1], c['p1'][1]),
                    max(c['p0'][0], c['p1'][0]), max(c['p0'][1], c['p1'][1])]
        too_wide = width_w is not None and width_w * pw > CRACK_MAX_WIDTH
        if length_m < min_len_m or elong < CRACK_MIN_ELONG or not (depth and depth / sig >= CRACK_MIN_DEPTH) \
                or too_wide:
            c['rejected'] = (f"length {length_m * 1e6:.1f} um / elong {elong:.1f} / depth "
                             f"{(depth or 0) / sig:.1f} sd / width {(width_w or 0) * pw * 1e6:.2f} um")
            if debug:
                cracks.append(c)
            continue
        c['edge_parallel'] = _edge_parallel(c, pm, ds)
        c['score'] = float(snr * aniso * math.sqrt(max(length_w, 1.0) / L) * (0.2 if c['edge_parallel'] else 1.0))
        cracks.append(c)
    cracks.sort(key=lambda d: (('rejected' in d), -d.get('score', 0.0)))
    info['n_components'] = int(len(comps))
    return cracks, info


def _edge_parallel(c, pm, ds):
    """True when the crack runs parallel (< EDGE_PARALLEL_DEG) to a pad side and stays within EDGE_BAND_FRAC of the
    pad size from it (e.g. the gap between a pad and its frame ring), measured on the pad mask bbox."""
    ys, xs = np.nonzero(pm)
    if len(xs) == 0 or pm.all():
        return False
    x0, x1, y0, y1 = xs.min() * ds, (xs.max() + 1) * ds, ys.min() * ds, (ys.max() + 1) * ds
    size = max(x1 - x0, y1 - y0)
    band = EDGE_BAND_FRAC * size
    ang = math.degrees(c['angle']) % 180
    P = np.array([c['p0'], c['p1'], [c['u'], c['v']]])
    if min(ang, 180 - ang) < EDGE_PARALLEL_DEG:            # horizontal
        if np.all(P[:, 1] - y0 < band) or np.all(y1 - P[:, 1] < band):
            return True
    if abs(ang - 90) < EDGE_PARALLEL_DEG:                 # vertical
        if np.all(P[:, 0] - x0 < band) or np.all(x1 - P[:, 0] < band):
            return True
    return False


def best_crack(img, ro, prior=None, search_px=None, width_m=None, min_len_m=CRACK_MIN_LEN, exp_len_m=None):
    """Best crack near ``prior``. With ``exp_len_m`` the line filter is shortened (~1/5 of the expected length in
    working px, 7..15) so a crack only ~50 px long keeps unbiased ends."""
    pixel = float(ro['pixel'])
    L = LINE_LEN
    if exp_len_m:
        pw = pixel * max(1, int(round(P_WORK / pixel)))
        L = int(np.clip(round(0.2 * exp_len_m / pw), 7, LINE_LEN)) | 1
    cr, info = detect_cracks(img, pixel, prior=prior, search_px=search_px, width_m=width_m,
                             min_len_m=min_len_m, line_len=L)
    cr = [c for c in cr if 'rejected' not in c]
    if prior is not None and cr:
        # nearest strong one to the prior among those with >= 50 % of the best score
        top = cr[0]['score']
        near = [c for c in cr if c['score'] >= 0.5 * top]
        near.sort(key=lambda c: math.hypot(c['u'] - prior[0], c['v'] - prior[1]))
        return near[0], cr, info
    return (cr[0] if cr else None), cr, info


def final_len_px(angle, span=FINAL_SPAN, lo=FINAL_MIN_LEN_PX, hi=FINAL_MAX_LEN_PX):
    """Crack length [px] at which the whole crack spans ``span`` of the frame for its orientation."""
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    lim = min(span * 1024 / max(c, 1e-6), span * 768 / max(s, 1e-6))
    return float(np.clip(lim, lo, hi))


def crack_in_view(c, shape=(768, 1024), margin=8):
    h, w = shape[:2]
    return all(margin <= p[0] <= w - 1 - margin and margin <= p[1] <= h - 1 - margin for p in (c['p0'], c['p1']))


# ======================================================================================================================
# pipeline
# ======================================================================================================================

class PadCrack:
    def __init__(self, sess, scope, log, submit=False, debug_frames=False, max_survey_frames=16):
        self.sess, self.sc, self.log = sess, scope, log
        self.submit = submit
        self.debug = debug_frames
        self.max_survey_frames = max_survey_frames
        self.S = log.summary
        self.t0 = time.time()
        self.Jn = np.eye(2)
        self.width_m = None

    # -- helpers
    def guard(self, reserve_actions=10):
        HC.budget_guard(self.sess, self.sc, self.t0, actions=BUDGET['actions'], time_s=BUDGET['time'],
                        reserve_actions=reserve_actions)

    def scan_for(self, mag, slow=False):
        sc = self.sc
        pix = HC.field_K(sc) / float(mag) / 1024
        I = getattr(sc, 'probe_current', None) or (sc.last_ro or {}).get('probeCurrent')
        charging = bool(getattr(sc, 'charging', False) or (sc.last_ro or {}).get('charging'))
        if slow and not charging:
            d = DWELL_SLOW                                  # review: decisions only from slow high-SNR frames
        else:
            d = HC.dwell_for_dose(sc, I, pix) if I else (DWELL_SLOW if slow else DWELL_FAST)
            d = min(d, DWELL_SLOW if slow else DWELL_FAST)
            # never faster than ~0.5 s per 1024x768 frame (user rule: < 0.4 s/frame is too noisy), even for focus
            d = max(d, DWELL_FAST if slow else DWELL_MIN_NAV)
        lo = sc.lim('dwell')[0] or 1e-7
        kw = {'dwell': float(max(d, lo))}
        if sc.has('res') and sc.cur.get('res') != '1024x768':
            kw['res'] = '1024x768'
        if I and HC.dose_per_px(I, kw['dwell'], pix) > HC.SAFE_DOSE * 1.01:
            kw['_dose_warning'] = True
        return kw

    def img(self, name, img, marks=(), caption=None, always=False):
        if self.debug or always:
            try:
                self.log.image(name, img, marks, caption)
            except Exception as e:                          # noqa: BLE001
                self.log(f'  (png {name} failed: {e})')

    def mag_for_pad(self, size_m):
        m = HC.mag_for(HC.field_K(self.sc), size_m, INSPECT_FRAC * 768)   # pad side = INSPECT_FRAC of the height
        return float(self.sc.clip('mag', min(INSPECT_MAG_MAX, m)))

    # -- run
    def run(self):
        sc, log, S = self.sc, self.log, self.S
        ro = self.sess.readouts()
        S['start'] = dict(stage=ro.get('stage'), mag=ro.get('mag'), focus=ro.get('focus'),
                          detector=sc.cur.get('detector'), controls={k: sc.cur.get(k) for k in (
                              'mag', 'focus', 'stageX', 'stageY', 'tilt', 'rot', 'srot', 'spot', 'dwell', 'hv',
                              'stigX', 'stigY', 'contrast', 'brightness', 'detector', 'res') if k in sc.cur})
        log(f"start: {S['start']}")
        if ro.get('touchAlarm'):
            raise HC.Stop('touch alarm at the start: not moving anything')
        S['column'] = HC.setup_column(sc, self.sess, log)
        opts = (sc.ctrl.get('detector') or {}).get('options') or ()
        if DETECTOR and sc.has('detector') and sc.cur.get('detector') != DETECTOR and (not opts or DETECTOR in opts):
            sc.set(detector=DETECTOR)
            log(f'  detector -> {DETECTOR}')
        S['detector'] = sc.cur.get('detector')
        log.phase('column', self.sess, sc)
        pads = self.survey()
        self.guard()
        cands = self.inspect_pads(pads)
        self.guard()
        best = self.choose(cands)
        z = self.zoom_to_crack(best)
        self.guard(reserve_actions=40)
        self.final_focus(z)
        self.guard(reserve_actions=12)
        return self.finish()

    # -- 3. survey
    def survey(self):
        sc, log, S = self.sc, self.log, self.S
        K = HC.field_K(sc)
        mag = sc.clip('mag', max(sc.lim('mag')[0] or 20.0, K / (1024 * SURVEY_MAX_PIXEL)))
        pix = K / mag / 1024
        grid = HC.plan_grid(sc, pix, None, self.max_survey_frames)
        scan_kw = HC.survey_scan_kw(sc, n_frames=len(grid) + 3)
        sc.set(mag=mag, stageX=float(grid[0][0]), stageY=float(grid[0][1]),
               **({'reduced': False} if sc.has('reduced') else {}), **scan_kw)
        img0, ro0 = sc.frame()
        img0, ro0, ex = HC.check_exposure(sc, img0, log)
        ro0 = ro0 or sc.last_ro
        S['exposure_survey'] = ex
        self.Jn, minfo = HC.calibrate_mapping(sc, img0, ro0, log)
        S['mapping'] = {k: v for k, v in minfo.items() if k in ('method', 'verified', 'variant', 'J_meas', 'ok')}
        S['mapping']['Jn'] = self.Jn.tolist()
        log(f"  mapping {S['mapping']}")

        def det(img, ro):
            pads = detect_pads(img, float(ro['pixel']))
            for p in pads:
                p['hint'] = self.crack_hint(img, ro, p)
            return pads
        sv = HC.survey(sc, mag, grid, det, log=log, scan_kw={}, Jn=self.Jn)
        merged = merge_pads(sv['detections'])
        S['survey'] = dict(mag=mag, pixel=pix, positions=sv['positions'], scan_kw=scan_kw, n_raw=len(sv['detections']),
                           pads=[{k: v for k, v in p.items() if k not in ('box',)} for p in merged[:MAX_PADS]])
        for i, p in enumerate(merged[:MAX_PADS]):
            log(f"  pad {i}: ({p['sx'] * 1e6:.1f}, {p['sy'] * 1e6:.1f}) um, side {p['size_m'] * 1e6:.0f} um, contrast "
                f"{p['contrast']:.0f} sd, fill {p['fill']:.2f}, seen {p['seen']}x, hint "
                f"{'%.1f' % p['hint']['score'] if p.get('hint') else '-'}, score {p['score']:.1f}")
        if self.debug:
            for i, f in enumerate(sv['frames']):
                self.img(f'survey_{i}', f['img'], [(d['u'], d['v'], max(d['w_px'], d['h_px']) / 2)
                                                   for d in f['detections']], f'survey {i}')
        else:
            f = max(sv['frames'], key=lambda f: len(f['detections']))
            self.img('survey', f['img'], [(d['u'], d['v'], max(d['w_px'], d['h_px']) / 2) for d in f['detections']],
                     'survey (most pads)', always=True)
        log.phase('survey', self.sess, sc)
        if not merged:
            raise HC.Stop('no gold pad found in the survey')
        return merged[:MAX_PADS]

    def crack_hint(self, img, ro, pad):
        """Crack visible already in the survey frame? (only a ranking bonus; usually too narrow at 100x)."""
        try:
            a = to_grid(img)
            x0, y0, x1, y1 = [int(round(q)) for q in pad['box']]
            mask = np.zeros(a.shape, bool)
            mask[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
            cr, _ = detect_cracks(a, float(ro['pixel']), pad_mask=mask, min_len_m=6e-6, line_len=7, k_line=6.0)
            cr = [c for c in cr if 'rejected' not in c and not c.get('edge_parallel')]
            return dict(score=cr[0]['score'], u=cr[0]['u'], v=cr[0]['v'], length_m=cr[0]['length_m']) if cr else None
        except Exception:                                   # noqa: BLE001
            return None

    # -- 4./5. inspect pads
    def inspect_pads(self, pads):
        sc, log, S = self.sc, self.log, self.S
        big = float(np.median(sorted(p['size_m'] for p in pads)[-max(1, len(pads) // 2):]))
        # crack hints first, then pads of the common (large) contact-pad size, then the rest; best score first
        order = sorted(range(len(pads)), key=lambda i: (pads[i].get('hint') is None,
                                                          pads[i]['size_m'] < 0.75 * big,
                                                          -(pads[i]['hint'] or {}).get('score', 0.0)
                                                          if pads[i].get('hint') else -pads[i]['score']))
        S['inspections'] = []
        cands = []
        first = True
        for rank_i, i in enumerate(order):
            p = pads[i]
            self.guard(reserve_actions=60)
            mag = self.mag_for_pad(p['size_m'])
            ok = False
            if first:
                img, ro, ok = self.first_pad(p, mag)
                first = not ok
            if not ok:
                sc.set(stageX=float(p['sx']), stageY=float(p['sy']), mag=mag, **self.scan_kw(mag, slow=True))
                img, ro = sc.frame()
            rec = self.inspect_frame(img, ro, p, i)
            S['inspections'].append(rec['log'])
            cands += rec['cracks']
        if not any('rejected' not in c for c in cands):
            log('  no crack at the inspection scale: 2x2 tiles at 2x magnification on the best pads')
            for i in order[:4]:
                p = pads[i]
                mag = sc.clip('mag', min(TILE_MAG_MAX, 2 * self.mag_for_pad(p['size_m'])))
                fov_w = HC.field_K(sc) / mag
                fov_h = fov_w * 768 / 1024
                for kx in (-1, 1):
                    for ky in (-1, 1):
                        self.guard(reserve_actions=60)
                        sx, sy = p['sx'] + kx * 0.22 * fov_w, p['sy'] + ky * 0.22 * fov_h
                        sc.set(stageX=float(sx), stageY=float(sy), mag=mag, **self.scan_kw(mag, slow=True))
                        img, ro = sc.frame()
                        rec = self.inspect_frame(img, ro, p, i, tile=(kx, ky))
                        S['inspections'].append(rec['log'])
                        cands += rec['cracks']
                if any('rejected' not in c for c in cands):
                    break
        log.phase('inspect', self.sess, sc)
        return cands

    def scan_kw(self, mag, slow=False):
        kw = self.scan_for(mag, slow)
        if kw.pop('_dose_warning', False) and not getattr(self, '_dose_warned', False):
            self._dose_warned = True
            self.log.warn(f'dose per pixel above {HC.SAFE_DOSE:g} C/m^2 at {mag:.0f}x even at the shortest dwell')
        return kw

    def first_pad(self, p, mag):
        """Zoom ladder onto the first pad with a coarse refocus, then a symmetric focus bracket on the pad."""
        sc, log, S = self.sc, self.log, self.S
        pix0 = float(sc.last_ro['pixel'])
        exp_px = p['size_m'] / pix0
        final_px = INSPECT_FRAC * 768

        def detect(img, ro, prior):
            e = p['size_m'] / float(ro['pixel'])
            return pad_near(img, ro, prior, exp_size_px=e)

        def refocus(scope, img, ro, d):
            u, v, s = d
            roi = (u - 0.75 * s, v - 0.75 * s, u + 0.75 * s, v + 0.75 * s)
            fb = bracket(scope, 'focus', HC.make_metric('gradient', roi=roi), None, None, n_each_side=2, n_avg=1,
                         max_extend=0, log=log)
            S.setdefault('focus_ladder', []).append(fb)
            return None
        z = HC.goto_and_zoom(sc, (p['sx'], p['sy']), p['size_m'], final_px, detect, log=log, Jn=self.Jn,
                             tol_px=12.0, max_centre=1, scan_fn=lambda m: self.scan_kw(m, slow=True),
                             refocus_fn=None, min_size_px=exp_px * 0.5)   # review: ONE pre-scan bracket only
        S['first_pad_zoom'] = {k: z[k] for k in ('found', 'uv', 'size_px', 'target', 'mag', 'trace', 'residuals')}
        if not z['found']:
            log.warn('first pad lost in the zoom ladder; trying the next pad')
            return None, None, False
        p['sx'], p['sy'] = z['target']
        img, ro = z['img'], z['ro']
        img, ro2, ex = HC.check_exposure(sc, img, log)
        ro = ro2 or ro
        S['exposure_inspect'] = ex
        u, v, s = z['uv'][0], z['uv'][1], z['size_px']
        roi = (u - 0.6 * s, v - 0.6 * s, u + 0.6 * s, v + 0.6 * s)
        fb = bracket(sc, 'focus', HC.make_metric('gradient', roi=roi), None, None, n_each_side=2, n_avg=1,
                     max_extend=0, log=log)               # flat = keep (live lesson); <= 5 writes
        S['focus_inspect'] = fb
        log(f"  inspection focus {fb['best'] * 1e3:.4f} mm ({fb['status']})")
        img, ro = sc.frame()
        log.phase('first pad + focus', self.sess, sc)
        return img, ro, True

    def inspect_frame(self, img, ro, pad, idx, tile=None):
        log = self.log
        prior = HC.pixel_of_stage(ro, (pad['sx'], pad['sy']), self.Jn, np.shape(img))
        cr, info = detect_cracks(img, float(ro['pixel']), prior=prior)
        good = [c for c in cr if 'rejected' not in c]
        if len(good) >= 4:                                 # many lines in one view = a pattern (comb, grating)
            for c in good:
                c['score'] *= 0.2
                c['pattern'] = True
            log(f'  ({len(good)} line candidates in one view: treated as a pattern, scores x0.2)')
        for c in good:
            c['sx'], c['sy'] = HC.stage_of_pixel(ro, (c['u'], c['v']), self.Jn, np.shape(img))
            c['pad'] = idx
            c['mag'] = float(ro['mag'])
        tag = f'pad {idx}' + (f' tile {tile}' if tile else '')
        log(f"  {tag} at {ro['mag']:.0f}x: {len(good)} crack candidate(s)" +
            (f"; best len {good[0]['length_m'] * 1e6:.1f} um, width "
             f"{(good[0]['width_m'] or 0) * 1e6:.2f} um, snr {good[0]['snr']:.1f}, aniso {good[0]['aniso']:.2f}, "
             f"score {good[0]['score']:.1f}{' EDGE-PARALLEL' if good[0]['edge_parallel'] else ''}" if good else '')
            + (f" (pad fills the frame)" if info.get('pad_whole') else ''))
        self.img(f'inspect_pad{idx}' + (f'_{tile[0]}{tile[1]}' if tile else ''), img,
                 [(c['u'], c['v'], max(6.0, c['length_px'] / 2)) for c in good[:3]], tag)
        rec = dict(pad=idx, tile=tile, mag=float(ro['mag']), info={k: v for k, v in info.items()},
                   cracks=[{k: v for k, v in c.items()} for c in good[:4]])
        return dict(log=rec, cracks=good)

    def choose(self, cands):
        log, S = self.log, self.S
        good = sorted([c for c in cands if 'rejected' not in c], key=lambda c: -c['score'])
        merged = []
        for c in good:                                      # same crack seen twice (tiles): keep the best
            if any(math.hypot(c['sx'] - m['sx'], c['sy'] - m['sy']) < max(2e-6, 0.5 * m['length_m']) for m in merged):
                continue
            merged.append(c)
        S['crack_candidates'] = [{k: c[k] for k in ('sx', 'sy', 'length_m', 'width_m', 'snr', 'aniso', 'score',
                                                    'pad', 'edge_parallel', 'angle')} for c in merged[:8]]
        if not merged:
            raise HC.Stop('no crack found on any pad')
        best = merged[0]
        others = [c for c in merged[1:] if c['pad'] != best['pad'] or
                  math.hypot(c['sx'] - best['sx'], c['sy'] - best['sy']) > best['length_m']]
        self.competing = [c for c in others if c['score'] >= COMPETE_RATIO * best['score']]
        S['competing'] = [{k: c[k] for k in ('sx', 'sy', 'score', 'pad')} for c in self.competing]
        log(f"best crack: pad {best['pad']}, ({best['sx'] * 1e6:.2f}, {best['sy'] * 1e6:.2f}) um, length "
            f"{best['length_m'] * 1e6:.1f} um, width {(best['width_m'] or 0) * 1e6:.2f} um, score {best['score']:.1f}; "
            f"{len(self.competing)} competing")
        self.width_m = best['width_m']
        return best

    # -- 6. go to the final magnification on the crack
    def zoom_to_crack(self, best):
        """Final mag: the crack spans ~FINAL_LEN_PX (30-60 px: >= 15 px across, and the blur limit in px is easiest
        to meet at a modest mag). Usually a zoom OUT from the inspection mag: one move + re-detection; a zoom in
        uses the ladder."""
        sc, log, S = self.sc, self.log, self.S
        K = HC.field_K(sc)
        state = dict(len_m=best['length_m'])

        def detect(img, ro, prior):
            pixel = float(ro['pixel'])
            search = max(40.0, 1.0 * state['len_m'] / pixel)
            c, _, _ = best_crack(img, ro, prior=prior, search_px=search, width_m=self.width_m,
                                 min_len_m=min(CRACK_MIN_LEN, 0.4 * state['len_m']), exp_len_m=state['len_m'])
            if c is None:
                return None
            state['len_m'] = c['length_m']
            state['last'] = c
            return c['u'], c['v'], c['length_px']
        mf = sc.clip('mag', HC.mag_for(K, best['length_m'], FINAL_LEN_PX))
        m_now = float(sc.cur.get('mag'))
        S['final_mag_plan'] = dict(mag=mf, len_px=FINAL_LEN_PX, from_mag=m_now)
        if mf <= 1.05 * m_now:
            z = None
            target = (best['sx'], best['sy'])
            for m in (mf, min(m_now, 1.6 * mf), m_now):
                sc.set(stageX=float(target[0]), stageY=float(target[1]), mag=float(m), **self.scan_kw(m, slow=True))
                img, ro = sc.frame()
                prior = HC.pixel_of_stage(ro, target, self.Jn, np.shape(img))
                d = detect(img, ro, prior)
                log(f"  final mag {ro['mag']:.0f}x: crack " + (f"at ({d[0]:.0f},{d[1]:.0f}) px, {d[2]:.0f} px long"
                                                              if d else 'NOT found'))
                if d is not None:
                    tgt = HC.stage_of_pixel(ro, d[:2], self.Jn, np.shape(img))
                    z = dict(found=True, img=img, ro=ro, uv=(d[0], d[1]), size_px=d[2], target=tgt,
                             mag=float(ro['mag']), trace=[], residuals=[])
                    break
            if z is None:
                raise HC.Stop('crack not re-found at the final magnification')
        else:
            z = HC.goto_and_zoom(sc, (best['sx'], best['sy']), best['length_m'], FINAL_LEN_PX, detect, log=log,
                                 Jn=self.Jn, tol_px=3.0, max_centre=2, scan_fn=lambda m: self.scan_kw(m, slow=True),
                                 min_size_px=20.0)
            if not z['found']:
                raise HC.Stop('crack lost in the final zoom ladder')
        S['zoom'] = {k: z.get(k) for k in ('found', 'uv', 'size_px', 'target', 'mag', 'trace', 'residuals')}
        self.crack = state.get('last')
        self.img('zoom_final', z['img'], [(z['uv'][0], z['uv'][1], z['size_px'] / 2)], f"zoom {z['mag']:.0f}x")
        log.phase('zoom', self.sess, sc)
        return z

    # -- 7. final focus (ONE function: fine_focus.py when present, else hunt_common brackets)
    def final_focus(self, z):
        sc, log, S = self.sc, self.log, self.S
        c = self.crack
        uv = (c['u'], c['v'])
        size_px = max(c['length_px'], 20.0)
        r = final_focus(sc, self.sess, uv, size_px, log)
        self.metric = r['metric']
        self.focus_peak = r.get('metric_peak')
        S['final_focus'] = {k: v for k, v in r.items() if k != 'metric'}
        log.phase('final focus', self.sess, sc)

    # -- 8. lock, photo, checks, answer
    def finish(self):
        sc, log, S = self.sc, self.log, self.S
        state = dict(len_m=self.crack['length_m'])

        def uv_fn(img, ro):
            c, _, _ = best_crack(img, ro, prior=HC.image_centre(np.shape(img)),
                                 search_px=max(60.0, 0.8 * state['len_m'] / float(ro['pixel'])),
                                 width_m=self.width_m, min_len_m=min(CRACK_MIN_LEN, 0.4 * state['len_m']),
                                 exp_len_m=state['len_m'])
            if c is None:
                return None
            state['c'] = c
            return c['u'], c['v']
        skw = {k: v for k, v in self.scan_kw(float(sc.cur.get('mag')), slow=True).items()
               if sc.cur.get(k) != v}
        if sc.has('reduced') and sc.cur.get('reduced'):
            skw['reduced'] = False
        if skw:
            sc.set(**skw)                                   # review: lock / verify on slow full frames
        lock = HC.final_lock(sc, uv_fn, log=log, Jn=self.Jn, n_measure=2, tol_px=1.5)
        if lock is None:
            raise HC.Stop('crack not found at the final lock')
        S['final_lock'] = {k: v for k, v in lock.items() if k not in ('img', 'ro')}
        img, ro = lock['img'], lock['ro']
        live_metric = self.metric(img, ro)
        ph = HC.photo(sc, self.sess, log) if USE_PHOTO else None
        if ph is not None:
            img, ro = ph
        c, cr_all, _ = best_crack(img, ro, prior=HC.image_centre(np.shape(img)),
                                  search_px=max(60.0, 0.8 * state['len_m'] / float(ro['pixel'])), width_m=self.width_m,
                                  min_len_m=min(CRACK_MIN_LEN, 0.4 * state['len_m']), exp_len_m=state['len_m'])
        pix = float(ro['pixel'])
        ans = (lock['x'], lock['y'])
        checks = {}
        if c is not None:
            meas = HC.stage_of_pixel(ro, (c['u'], c['v']), self.Jn, np.shape(img))
            d_photo = math.hypot(meas[0] - ans[0], meas[1] - ans[1])
            cx, cy = HC.image_centre(np.shape(img))
            off_m = math.hypot(c['u'] - cx, c['v'] - cy) * pix
            checks['crack_measurable'] = True
            checks['in_view'] = crack_in_view(c, np.shape(img))
            checks[f'size_px>={MIN_SIZE_PX}'] = c['length_px'] >= MIN_SIZE_PX
            checks['centred<=0.75um'] = off_m <= 0.5 * TOLERANCE
            checks['photo_agrees<=0.75um'] = d_photo <= 0.5 * TOLERANCE
            S['final_crack'] = {k: c[k] for k in ('u', 'v', 'p0', 'p1', 'length_px', 'width_px', 'length_m', 'width_m',
                                                  'angle', 'snr', 'aniso', 'score')}
            S['final_crack'].update(offset_m=off_m, photo_vs_lock_m=d_photo)
        else:
            checks['crack_measurable'] = False
        checks['focus_ok'] = S['final_focus'].get('status') in ('ok', 'flat')
        m_now = self.metric(img, ro) if ph is None else live_metric
        checks['focus_at_peak'] = bool(self.focus_peak and m_now and m_now >= 0.85 * self.focus_peak)
        checks['lock_spread<=0.5um'] = lock['spread_m'] is None or lock['spread_m'] <= 0.5e-6
        checks['not_charging'] = not bool(ro.get('charging')) and not getattr(sc, 'charging', False)
        checks['no_competing'] = not self.competing
        checks['no_alarm'] = not getattr(sc, 'alarm', False) and not ro.get('touchAlarm')
        S['checks'] = checks
        S['answer'] = dict(x=ans[0], y=ans[1], mag=float(ro['mag']), pixel=pix, focus=sc.cur.get('focus'),
                           stigX=sc.cur.get('stigX'), stigY=sc.cur.get('stigY'), metric_live=live_metric,
                           metric_peak=self.focus_peak, width_px=(c or {}).get('width_px'),
                           length_px=(c or {}).get('length_px'))
        marks = [(c['u'], c['v'], max(6.0, c['length_px'] / 2)), (c['p0'][0], c['p0'][1], 4),
                 (c['p1'][0], c['p1'][1], 4)] if c else []
        self.img('final', img, marks, f"final {ro['mag']:.0f}x  answer ({ans[0] * 1e6:.2f}, {ans[1] * 1e6:.2f}) um",
                 always=True)
        log(f"answer estimate: x = {ans[0]:.4e} m, y = {ans[1]:.4e} m at {ro['mag']:.0f}x; crack "
            + (f"{c['length_px']:.0f} px long, {c['width_px'] or 0:.1f} px wide" if c else 'NOT measured'))
        for k, v in checks.items():
            log(f'  check {k:28s} {"ok" if v else "FAILED"}')
        log.phase('checks', self.sess, sc)
        if not self.submit:
            log('locate + verify only (no answer sent; use --submit-practice to answer)')
            return S
        if not all(checks.values()):
            log.warn('checks failed: NOT answering')
            return S
        r = self.sess.submit(x=float(ans[0]), y=float(ans[1]))
        S['verdict'] = r
        log(f'PRACTICE answer sent -> {r}')
        return S


FF_BUDGET = 8                # fine_focus set() budget; + fallback (<= 11) keeps the final phase <= 20 writes
GAIN_MIN = 0.03              # a bracket / stig move must improve the metric by >= 3 % or the old value is kept


def bracket(scope, key, metric, centre, step, n_each_side=2, n_avg=2, max_extend=0, log=print):
    """Capped symmetric bracket (review fix for the live 260-write focus spiral). <= 2n+1 points (+ n once on an
    'edge' result when ``max_extend``); NO step widening; a flat curve (< 3 % / within noise) or a peak gaining
    < GAIN_MIN over the start value keeps the start value. The start point costs no write; one final set.
    Worst-case writes: 2n + 1 (+ n with an extension). Returns dict(key, best, status, curve, writes)."""
    w0 = getattr(scope.s, 'writes', 0)
    if centre is None:
        centre = float(scope.cur.get(key) or 0.0)
    if step is None:
        ro = getattr(scope, 'last_ro', None) or scope.s.readouts()
        step = HC.depth_step(float(ro['pixel']))
    centre, step = float(centre), float(step)
    samples = {}

    def sweep(c):
        for x in sorted(set(scope.clip(key, c + k * step) for k in range(-n_each_side, n_each_side + 1))):
            if any(abs(x - q) <= 1e-9 * max(1.0, abs(x)) for q in samples):
                continue
            if abs(x - float(scope.cur.get(key) or 0.0)) > 1e-12 * max(1.0, abs(x)):
                scope.set(**{key: float(x)})
            vals = [m for m in (metric(*scope.frame()) for _ in range(max(1, n_avg))) if m is not None
                    and np.isfinite(m)]
            samples[float(x)] = vals
            if getattr(scope, 'alarm', False):
                return
    sweep(centre)
    res = None
    for ext in range(max_extend + 1):
        pts = [(x, float(np.mean(v))) for x, v in samples.items() if v]
        if len(pts) < 3:
            res = dict(best=centre, status='too few valid points')
            break
        noise = float(np.median([np.std(v) / math.sqrt(len(v)) for v in samples.values() if len(v) > 1] or [0.0]))
        res = HC.analyse_curve([q[0] for q in pts], [q[1] for q in pts], noise=noise)
        if res['status'] == 'edge' and ext < max_extend:
            sweep(res['best'] + res['direction'] * step * n_each_side)
            continue
        break
    best = float(res.get('best') if res.get('best') is not None else centre)
    m0 = [float(np.mean(v)) for x, v in samples.items() if v and abs(x - centre) <= 1e-9 * max(1.0, abs(x))]
    mb = [float(np.mean(v)) for x, v in samples.items() if v]
    if res['status'] in ('flat', 'too few valid points') or (m0 and mb and max(mb) < (1 + GAIN_MIN) * m0[0]):
        best = centre                                       # flat / < 3 % gain: keep the current value
        if res['status'] not in ('flat', 'too few valid points'):
            res['status'] = 'kept'                          # current value is (within 3 %) the peak
    if samples:
        best = min(max(best, min(samples)), max(samples))
    best = scope.clip(key, best)
    if abs(best - float(scope.cur.get(key) or 0.0)) > 1e-12 * max(1.0, abs(best)):
        scope.set(**{key: float(best)})
    curve = [dict(x=x, mean=(float(np.mean(v)) if v else None), n=len(v)) for x, v in sorted(samples.items())]
    log(f"  {key} bracket: {len(curve)} pts, best {best:.6g} ({res['status']}); "
        + ' '.join(f"{c['x']:.5g}:{c['mean']:.4g}" for c in curve if c['mean'] is not None))
    return dict(key=key, best=best, status=res['status'], curve=curve, centre=centre, step=step,
                writes=getattr(scope.s, 'writes', 0) - w0)


def final_focus(scope, sess, uv, size_px, log=print):
    """The WHOLE final high-mag focus / stig step (<= 20 writes). fine_focus.fine_focus (budget FF_BUDGET) accepted
    only on status 'ok'; otherwise exactly ONE focus bracket (5 points, one extension) + ONE stig pass (3 points per
    axis, kept only for a >= 3 % gain). No loops. Returns dict(status, source, focus, stigX, stigY, metric,
    metric_peak, ...)."""
    roi = (uv[0] - 0.75 * size_px - 20, uv[1] - 0.75 * size_px - 20, uv[0] + 0.75 * size_px + 20,
           uv[1] + 0.75 * size_px + 20)
    metric = HC.make_metric('gradient', roi=roi)
    w0 = getattr(sess, 'writes', 0)
    if FF is not None:
        try:
            r = FF.fine_focus(scope, sess, roi_uv=uv, roi_size_px=size_px, log=log, budget_actions=FF_BUDGET)
            if isinstance(r, dict) and r.get('status') == 'ok':
                r = dict(r, source='fine_focus', metric=metric, roi=roi)
                try:
                    img, ro = scope.frame()
                    r.setdefault('metric_peak', metric(img, ro))
                except Exception:                           # noqa: BLE001
                    pass
                log(f"  final focus (fine_focus): {({k: r.get(k) for k in ('focus', 'stigX', 'stigY', 'status')})}")
                return r
            log(f"  fine_focus returned {r.get('status') if isinstance(r, dict) else r!r}: one bracket + one stig pass")
        except Exception as e:                              # noqa: BLE001
            log(f'  fine_focus failed ({type(e).__name__}: {e}): one bracket + one stig pass')
    ro = getattr(scope, 'last_ro', None) or sess.readouts()
    dstep = HC.depth_step(float(ro['pixel']))
    fb = bracket(scope, 'focus', metric, None, dstep, n_each_side=2, n_avg=1, max_extend=1, log=log)
    st = []
    if fb['status'] in ('fit', 'argmax', 'edge'):            # focus moved: stig pass is justified; else skip it
        for ax in ('stigX', 'stigY'):
            if scope.has(ax):
                st.append(bracket(scope, ax, metric, None, 0.08, n_each_side=1, n_avg=1, max_extend=0, log=log))
    allc = [p['mean'] for b in [fb] + st for p in b['curve'] if p['mean'] is not None]
    peak = max(allc, default=None)
    status = 'ok' if fb['status'] in ('fit', 'argmax', 'kept') else fb['status']
    log(f"  final focus (brackets): focus {scope.cur.get('focus') * 1e3:.4f} mm ({fb['status']}), stig "
        f"{[(b['key'], b['best'], b['status']) for b in st]}, writes {getattr(sess, 'writes', 0) - w0}")
    return dict(status=status, source='brackets', focus=scope.cur.get('focus'), stigX=scope.cur.get('stigX'),
                stigY=scope.cur.get('stigY'), metric=metric, metric_peak=peak, roi=roi, depth_step=dstep,
                coarse=fb, stig=st, bracket_status=fb['status'], writes=getattr(sess, 'writes', 0) - w0)


def merge_pads(dets, tol_frac=0.5):
    """Merge pad detections from overlapping survey frames (stage distance < tol_frac x side): keep the one most
    inside its frame (not on the border, best score); 'seen' = number of frames."""
    out = []
    for d in sorted(dets, key=lambda d: (d['border'], -d['score'])):
        for m in out:
            if math.hypot(d['sx'] - m['sx'], d['sy'] - m['sy']) < tol_frac * max(d['size_m'], m['size_m']):
                m['seen'] += 1
                if d.get('hint') and (not m.get('hint') or d['hint']['score'] > m['hint']['score']):
                    m['hint'] = d['hint']
                break
        else:
            out.append(dict(d, seen=1))
    out.sort(key=lambda d: -d['score'])
    return out


# ======================================================================================================================
# entry points
# ======================================================================================================================

def solve(client, sandbox=False, submit=False, debug_frames=False, root=None, echo=print, seed=None):
    """Run once. ``client``: semtwin Client (or a test double). Returns the summary dict."""
    if submit and sandbox:
        raise HC.SafetyError('--submit-practice and --sandbox exclude each other')
    log = HC.RunLog(TASK, root=root, echo=echo)
    log.summary.update(practice_id=PRACTICE_ID, mode='sandbox' if sandbox else 'practice', submit=bool(submit))
    sess = None
    try:
        if sandbox:
            sess = HC.open_sandbox(client, PRACTICE_ID, log=log, seed=seed)
        else:
            sess = HC.open_practice(client, PRACTICE_ID, log=log, allow_submit=submit, max_submits=1)
        if sess is None:
            log.summary['stopped'] = 'practice not started'
            return log.summary
        sc = HC.Scope(sess, log)
        p = PadCrack(sess, sc, log, submit=submit, debug_frames=debug_frames)
        try:
            p.run()
        except HC.Stop as e:
            log.summary['stopped'] = str(e)
            log(f'STOPPED: {e}')
        log.summary.update(writes=sess.writes, frames=sc.frames, submits=len(sess.submits))
        try:
            run = dict(sess.state().get('run') or {})
            log.summary['run_state'] = run
            log(f"server run state: {run}")
        except Exception:                                   # noqa: BLE001
            pass
        return log.summary
    finally:
        path = log.save()
        log(f'summary: {path}')
        if sess is not None:
            sess.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=f'PRACTICE-ONLY cracked-pad locator for {PRACTICE_ID}')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if every check passes')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox dry run (never answers)')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    ap.add_argument('--debug-frames', action='store_true', help='save annotated PNGs of every stage to hunt_runs/pad_crack')
    a = ap.parse_args(argv)
    from semtwin import TwinError
    c = HC.client_from_env()
    try:
        s = solve(c, sandbox=a.sandbox, submit=a.submit_practice, debug_frames=a.debug_frames, seed=a.seed)
        return 0 if (s.get('answer') and not s.get('stopped')) else 1
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 2
    except HC.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    finally:
        try:
            c.close()
        except Exception:                                   # noqa: BLE001
            pass


def _in_ipython():
    try:
        return __IPYTHON__                                  # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    rc = main()
    if not _in_ipython():
        sys.exit(rc)
