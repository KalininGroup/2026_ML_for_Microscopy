# SPDX-License-Identifier: CECILL-B
"""Shared stepped-window navigation for the PRACTICE-ONLY ASIC tasks (try-hunt-track-crack: open M4 wire,
try-hunt-track-short: M3 short). Task scripts: hunt_track_crack.py, hunt_track_short.py. They import this module and
keep their own layer choice and defect checks; everything instrument-related goes through hunt_common (SafeSession,
Scope, setup_column, focus brackets, goto_and_zoom, final_lock, photo, RunLog).

PUBLIC API (stable)
-------------------
Pipeline (subclass AsicHunt, set ``layer`` and ``detector``; see hunt_track_crack.py for a complete example):
  class AsicHunt(sess, scope, log, args, practice_id)
      layer = 'M4' | 'M3'             target layer
      final_px = 32.0                 min target dimension [px] at the final mag
      detector(wf, lay, pixel) -> [cand]   TASK SUPPLIED (staticmethod or method). wf: WireFrame (wires run along
                                      axis 0 of wf.W), lay: wire_layout dict, pixel [m]. Each cand dict needs
                                      a (along px), c (across px) in wire-frame coords, size_px (min dimension),
                                      extent_px (max dimension), len_px, score (float), ok (bool), why (str),
                                      checks (dict). asic_nav adds u, v (image px), sx, sy (stage), pixel.
      final_checks(img, ro, det, last, lock, fb) -> {name: bool}   (override to add task checks; call super())
      run(submit=False) -> result dict | None
      steps (callable one by one): setup(), survey_window(), window_model(), scan(), finish(cand)
      after window_model(): self.model = dict(axis 'x'|'y' (bands stacked along), bands=[band], layers={'M1'..'M4':
          band index}, along_stage=(lo, hi) [m], top_end, rule, ...); band = dict(orient 'v'|'h' (wire direction in
          the image), edge0/edge1/centre (stage xy), lo_px/hi_px, pitch_m, width_m, gap_m, slope, layer, axis)
      target_band(), neighbour_band(i), scan_pixel(band), scan_positions(band, pixel)  (stepping along the wires)
  run_main(practice_id, task_dir, hunt_cls, argv=None, client=None, description='')  shared CLI main()
      flags: --submit-practice | --sandbox, --debug-frames, --detector {bse,etd,keep}, --layer-order {auto,lo,hi},
             --no-stig, --final-stig, --stig-step, --seed
  purge_modules()   drop cached helper modules (call at the top of a script, before importing asic_nav)
Image analysis (pure numpy, offline-testable):
  find_window(img, pixel, log, R=None) -> dict(box, centre, axis, bands=[{lo, hi, orient}], score) | None
  WireFrame(img, roi, orient, slope)   .W (de-skewed, along x across), .to_img(a, c), .from_img(u, v), .margin
  estimate_slope(img, roi, orient) -> (slope, quality)
  wire_layout(wf, pixel) -> dict(P, wires=[{s, e, c, w, partial}], gaps=[{s, e, c, w, left, right}], pitch, width,
                                 m_lvl, g_lvl, contrast, noise_px, snr, pitch_m, width_m, gap_m) | None
  strip_profile(wf, c0, c1), thirds(s, e), smooth_radius(noise_px, contrast, strip_w, pixel), runs(mask), box1, rsig
  detect_in_roi(img, roi, orient, pixel, detector, slope=None) -> (cands with u, v, wf, layout)
  wire_metric([(roi, orient, slope), ...]) -> metric fn for hunt_common focus/stig brackets
  scan_kw(scope, mag), mag_for_pixel(scope, pixel), focus_step(ro), parse_dof(ro), band_pixels, roi_for_band

Specimen layout (learned offline from the sandbox frames hunt_runs/specimens/try-hunt-track-*.npz, 100x, rot 0,
etd 15 kV; both files are the same sandbox capture, no defects visible at 100x)
-------------------------------------------------------------------------------------------------------------
* The 'asic' chip is ~1.19 mm square, centred near stage (0, 0); pad rows at the top and bottom edges, a seal ring.
* The stepped window is a ~240 x 400 um rectangle (thin bright border) right of the chip centre (sandbox: frame
  centre at stage (0,0), window at pixels u 752..946, v 182..505 of the 100x frame, i.e. ~stage (-420, +50) um with
  the documented mapping dStage = -offset * pixel). Inside it, five bands side by side (stacked along x), each
  ~46 um wide and 400 um long (100x estimates, +-1 px = 1.24 um):
      A  horizontal wires, pitch ~3.7 um, wires ~1.5-2 um (finest)     -> M1
      B  vertical wires,   pitch ~6.5 um, wires ~3 um, lower contrast  -> M2
      C  horizontal wires, pitch ~9.5 um, wires ~5 um, gaps ~4.5 um;
         SE shows bright wire edges and a dimmer wire centre            -> M3
      D  vertical wires,   pitch ~5.0 um, wires ~2.5 um, gaps ~2.5 um, highest contrast -> M4
      E  featureless (~50 um, no metal exposed: the un-opened top step), then the window border
  Wire directions alternate layer to layer. M4 is the striped band next to the featureless band, M3 the next one;
  the finest pitch (M1) is at the other end. Both rules agree on the sandbox; the code uses them in this order
  (featureless end, then finest-pitch end, then the sandbox orientation) and logs which one decided.
* Wires are bright (metal) on a dark dielectric in the SE frames; BSE gives material contrast (metal bright, dust and
  carbon dark), so the solvers switch to BSE by default (--detector keep / etd to change).
* Charging: sandbox frames at 15 kV showed row streaks at ~2.7e-3 C/m^2, slight at 3e-4; 8e-5 is used.

Pipeline (AsicHunt.run):
  setup_column -> detector -> 100x coarse focus bracket + window detection (orientation energy; grid survey if not
  in the first frame) -> mapping calibration -> window frame at ~0.3 um/px: precise bands, pitches, border, layer
  assignment -> column tune at the scan mag on the boundary of the target band and its neighbour (both wire
  directions: focus, stigX, stigY brackets with a wire-profile metric) -> scan frames stepped along the target band
  -> task detector per frame -> zoom ladder with re-detection + refocus brackets -> final focus bracket -> final_lock
  -> photo -> checks -> answer only with --submit-practice.
Dose: every frame keeps the dose per native pixel <= hunt_common.SAFE_DOSE (8e-5 C/m^2) through the dwell.
No practice-specific focus priors: brackets are symmetric around the current value with DoF-based steps.
"""
from __future__ import annotations

import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hunt_common as HC  # noqa: E402

LAYERS = ('M1', 'M2', 'M3', 'M4')
SURVEY_MAG = 100.0


# ---- small image helpers -------------------------------------------------------------------------------------------

def box1(a, r, axis):
    """Mean over a (2r+1) window along ``axis`` (edge-normalised)."""
    a = np.asarray(a, np.float64)
    r = int(r)
    if r <= 0:
        return a
    n = a.shape[axis]
    z = np.zeros_like(np.take(a, [0], axis=axis))
    c = np.cumsum(np.concatenate([z, a], axis=axis), axis=axis)
    idx = np.arange(n)
    lo = np.clip(idx - r, 0, n)
    hi = np.clip(idx + r + 1, 0, n)
    s = np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)
    shape = [1] * a.ndim
    shape[axis] = n
    return s / (hi - lo).astype(np.float64).reshape(shape)


def blur2(a, r):
    return box1(box1(a, r, 0), r, 1)


def rsig(x):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0:
        return 0.0
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m))) + 1e-12


def runs(mask):
    """Contiguous True runs of a 1-D mask: list of (start, end_exclusive)."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def otsu(x, nbins=128):
    x = np.asarray(x, np.float64).ravel()
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        return float(lo)
    h, e = np.histogram(np.clip(x, lo, hi), bins=nbins, range=(lo, hi))
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(c[int(np.argmax(var))])


def parse_dof(ro):
    """Depth of field [m] from the lens panel text ('DoF ~ 295 um'), or None."""
    txt = str(((ro or {}).get('panel') or {}).get('lensMeta') or '')
    m = re.search(r'DoF\s*\S?\s*([0-9.]+)\s*(nm|µm|um|mm)', txt)
    if not m:
        return None
    return float(m.group(1)) * {'nm': 1e-9, 'µm': 1e-6, 'um': 1e-6, 'mm': 1e-3}[m.group(2)]


def focus_step(ro, frac=0.4):
    """Focus bracket step at the current mag: ``frac`` x the panel DoF, bounded to [0.5, 3] x the generic
    hunt_common.depth_step (no column-specific prior)."""
    ds = HC.depth_step(float(ro['pixel']))
    dof = parse_dof(ro)
    if dof is None:
        return ds
    return float(min(max(frac * dof, 0.5 * ds), 3.0 * ds))


# ---- orientation analysis / window detection ----------------------------------------------------------------------

def orient_maps(img, R):
    """Local directional energies: Ex (horizontal gradients -> vertical wires), Ey (vertical gradients -> horizontal
    wires), averaged over a (2R+1)^2 box."""
    a = np.asarray(img, np.float64)
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:] = np.diff(a, axis=1) ** 2
    gy[1:, :] = np.diff(a, axis=0) ** 2
    return blur2(gx, R), blur2(gy, R)


def merge_aligned(comps, gap_m, pixel):
    """Merge striped components that sit side by side (overlap >= 60 % along one axis, gap <= ``gap_m`` across):
    bands with weak / untextured content (e.g. wide bright bus bars) must not split the window."""
    comps = [dict(c, box=list(c['box'])) for c in comps]
    g = gap_m / pixel
    changed = True
    while changed:
        changed = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i]['box'], comps[j]['box']
                ok = False
                for k in (0, 1):                     # k = stacking axis (0: x, 1: y)
                    al0, al1 = 1 - k, 3 - k          # along-axis indices
                    ov = min(a[al1], b[al1]) - max(a[al0], b[al0])
                    la, lb = a[al1] - a[al0], b[al1] - b[al0]
                    shorter, longer = min(la, lb), max(la, lb)
                    gap = max(a[k], b[k]) - min(a[k + 2], b[k + 2])
                    # side by side, similar length along (bands of one window share their along extent)
                    if ov >= 0.6 * shorter and shorter >= 0.6 * longer and gap <= g:
                        ok = True
                if ok:
                    comps[i]['box'] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    comps[i]['n'] += comps[j]['n']
                    comps.pop(j)
                    changed = True
                    break
            if changed:
                break
    return comps


def _main_chain(bands, gap_frac=0.5, gap_m=None):
    """Longest chain of adjacent bands (gaps < gap_frac x the median band width): drops the window border and
    stray striped patches separated from the staircase by the featureless band."""
    if len(bands) < 2:
        return bands
    bw = float(np.median([b['hi'] - b['lo'] for b in bands]))
    chains, cur = [], [bands[0]]
    for b in bands[1:]:
        if b['lo'] - cur[-1]['hi'] < gap_frac * bw:
            cur.append(b)
        else:
            chains.append(cur)
            cur = [b]
    chains.append(cur)
    return max(chains, key=lambda c: (len(c), sum(b['hi'] - b['lo'] for b in c)))


def _bands_of(o, tex, T, box, pixel, R, band_min_m, thr=0.06):
    u0, v0, u1, v1 = box
    sub_o = o[v0:v1, u0:u1] * tex[v0:v1, u0:u1]
    cand = {}
    for axis, prof, off in (('x', sub_o.mean(axis=0), u0), ('y', sub_o.mean(axis=1), v0)):
        p = box1(prof, max(1, R // 2), 0)
        bands = []
        for sgn, orient in ((1, 'v'), (-1, 'h')):
            for s, e in runs(sgn * p > thr):
                if (e - s) * pixel >= band_min_m:
                    tsub = T[v0:v1, u0 + s:u0 + e] if axis == 'x' else T[v0 + s:v0 + e, u0:u1]
                    bands.append(dict(lo=int(s + off), hi=int(e + off), orient=orient,
                                      strength=float(np.mean(np.abs(p[s:e]))),
                                      energy=float(tsub.mean()) if tsub.size else 0.0))
        if bands:                                    # featureless band with a weak noise bias: not wires
            emax = max(b['energy'] for b in bands)
            bands = [b for b in bands if b['energy'] >= 0.2 * emax or b['strength'] >= 0.3]
        bands.sort(key=lambda b: b['lo'])
        bands = _main_chain(bands)
        alt = sum(1 for i in range(1, len(bands)) if bands[i]['orient'] != bands[i - 1]['orient'])
        cand[axis] = (alt, bands)
    axis = 'x' if cand['x'][0] >= cand['y'][0] else 'y'
    return axis, cand[axis][0], cand[axis][1]


def find_window(img, pixel, log=print, min_um=60.0, max_um=900.0, R=None, band_min_m=22e-6, allow_partial=False,
                merge_gap_m=45e-6):
    """Find the stepped window in a frame: a region striped in BOTH directions with alternating bands.

    Returns dict(box=(u0, v0, u1, v1) px, centre=(u, v), axis ('x'|'y' = direction the bands are stacked along),
    bands=[dict(lo, hi, orient 'v'|'h', strength)] along that axis (px), score, alternations) or None.
    The thin window border lines and bands narrower than ``band_min_m`` are ignored. ``allow_partial``: when no
    alternating region exists, return the best single striped band (flag 'partial') - the finer layers can be
    unresolved at 100x."""
    a = np.asarray(img, np.float64)
    R = int(R or max(3, round(8e-6 / pixel)))
    Ex, Ey = orient_maps(a, R)
    T = Ex + Ey
    o = (Ex - Ey) / (T + 1e-9)
    floor = float(np.percentile(T, 10))  # noise floor (background / featureless areas)
    tex = T > min(2.5 * floor, 1.3 * float(np.median(T))) if floor > 0 else T > 1.3 * float(np.median(T))
    quiet = ~tex
    o = o - (float(np.median(o[quiet])) if quiet.sum() > 100 else 0.0)   # scan-noise bias (row streaks)
    striped = (np.abs(o) > 0.25) & tex
    closed = blur2(striped.astype(np.float64), R) > 0.35
    lab, n = HC._H().label(closed)
    comps = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 50:
            continue
        bx = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        if max(bx[2] - bx[0], bx[3] - bx[1]) * pixel * 1e6 > max_um or \
                min(bx[2] - bx[0], bx[3] - bx[1]) * pixel < 12e-6:
            continue
        comps.append(dict(box=bx, n=len(xs)))
    comps = merge_aligned(comps, gap_m=merge_gap_m, pixel=pixel)
    found, partial = [], []
    for cp in comps:
        u0, v0, u1, v1 = cp['box']
        wu, wv = (u1 - u0) * pixel * 1e6, (v1 - v0) * pixel * 1e6
        if min(wu, wv) < band_min_m * 1e6 or max(wu, wv) < min_um or max(wu, wv) > max_um:
            continue
        tsel = tex[v0:v1, u0:u1]
        oo = o[v0:v1, u0:u1][tsel]
        if oo.size < 50:
            continue
        fp, fn = float(np.mean(oo > 0.25)), float(np.mean(oo < -0.25))
        fill = float(tsel.mean())
        box = (int(u0), int(v0), int(u1), int(v1))
        axis, alt, bands = _bands_of(o, tex, T, box, pixel, R, band_min_m)
        if min(fp, fn) < 0.05 or len(bands) < 2 or alt < 1:
            # one striped band only (the finer layers unresolved at this pixel): keep as a partial window when it
            # is band-like (>= 22 um wide, >= 150 um long); the window frame at higher mag resolves the rest
            if max(wu, wv) >= 150 and fill > 0.5 and max(fp, fn) > 0.2:
                orient = 'v' if fp > fn else 'h'
                axis = 'x' if wv > wu else 'y'
                lo, hi = (box[0], box[2]) if axis == 'x' else (box[1], box[3])
                partial.append(dict(box=box, score=float(cp['n'] * max(fp, fn) * fill), frac=(fp, fn), fill=fill,
                                    axis=axis, alternations=0, partial=True,
                                    bands=[dict(lo=lo, hi=hi, orient=orient, strength=max(fp, fn), energy=0.0)]))
            continue
        if axis == 'x':
            box = (bands[0]['lo'], box[1], bands[-1]['hi'], box[3])
        else:
            box = (box[0], bands[0]['lo'], box[2], bands[-1]['hi'])
        u0, v0, u1, v1 = box
        if min(u1 - u0, v1 - v0) * pixel * 1e6 < min_um:
            continue
        score = cp['n'] * max(min(fp, fn), 0.05) * fill
        found.append(dict(box=box, score=float(score), frac=(fp, fn), fill=fill, axis=axis,
                          bands=bands, alternations=alt))
    if not found:
        if not (allow_partial and partial):
            return None
        best = max(partial, key=lambda f: f['score'])
        u0, v0, u1, v1 = best['box']
        best.update(centre=((u0 + u1 - 1) / 2.0, (v0 + v1 - 1) / 2.0), R=R)
        log(f"  window (partial: one striped band only): box {best['box']}")
        return best
    best = max(found, key=lambda f: (min(f['alternations'], 3), f['score']))
    u0, v0, u1, v1 = best['box']
    best.update(centre=((u0 + u1 - 1) / 2.0, (v0 + v1 - 1) / 2.0), R=R)
    log(f"  window: box {best['box']} ({(u1 - u0) * pixel * 1e6:.0f} x {(v1 - v0) * pixel * 1e6:.0f} um), "
        f"bands along {best['axis']}: " + ' '.join(f"{b['orient']}[{b['lo']}:{b['hi']}]" for b in best['bands']))
    return best


def border_distance(img, axis, edge, outward, band_w, along_lo, along_hi, k=6.0):
    """Distance [px] from a band edge to the first thin bright line (window border) going ``outward`` (+1/-1) along
    the stacking ``axis``, searched up to 1.6 band widths. None when no line is found."""
    a = np.asarray(img, np.float64)
    along_lo, along_hi = int(max(0, along_lo)), int(along_hi)
    prof = a[along_lo:along_hi, :].mean(axis=0) if axis == 'x' else a[:, along_lo:along_hi].mean(axis=1)
    n = len(prof)
    L = int(max(4, 1.6 * band_w))
    idx = [int(edge + outward * d) for d in range(1, L)]
    idx = [i for i in idx if 0 <= i < n]
    if len(idx) < 4:
        return None
    vals = prof[idx]
    base = np.median(vals)
    noise = rsig(np.diff(vals)) / math.sqrt(2) + 1e-9
    top = np.percentile(vals, 99)
    for d, i in enumerate(idx, start=1):
        if prof[i] - base > k * noise and prof[i] > base + 0.5 * (top - base):
            return d
    return None


# ---- wire frames -------------------------------------------------------------------------------------------------

class WireFrame:
    """A ROI of an image re-sampled so that the wires run along axis 0 ('a' = along) and axis 1 is across ('c'),
    de-skewed by ``slope`` (across drift per along pixel). Maps wire-frame points back to image pixels."""

    def __init__(self, img, roi, orient, slope=0.0):
        h, w = np.shape(img)
        u0, v0, u1, v1 = [int(round(t)) for t in roi]
        u0, u1 = max(0, u0), min(w, u1)
        v0, v1 = max(0, v0), min(h, v1)
        self.roi = (u0, v0, u1, v1)
        self.orient = orient
        a = np.asarray(img, np.float64)[v0:v1, u0:u1]
        self.raw = a if orient == 'v' else a.T
        self.na, self.nc = self.raw.shape
        self.a_mid = (self.na - 1) / 2.0
        self.set_slope(slope)

    def set_slope(self, slope):
        self.slope = float(slope)
        if self.na == 0 or self.nc == 0:
            self.W, self.margin = self.raw, 0
            return self
        sh = self.slope * (np.arange(self.na) - self.a_mid)
        cc = np.arange(self.nc)[None, :] + sh[:, None]
        c0 = np.floor(cc).astype(int)
        f = cc - c0
        rows = np.arange(self.na)[:, None]
        self.W = self.raw[rows, np.clip(c0, 0, self.nc - 1)] * (1 - f) + \
            self.raw[rows, np.clip(c0 + 1, 0, self.nc - 1)] * f
        self.margin = int(math.ceil(abs(self.slope) * self.na / 2.0)) + 1
        return self

    def to_img(self, a, c):
        cr = c + self.slope * (a - self.a_mid)
        u0, v0 = self.roi[:2]
        if self.orient == 'v':
            return u0 + cr, v0 + a
        return u0 + a, v0 + cr

    def from_img(self, u, v):
        u0, v0 = self.roi[:2]
        a, cr = (v - v0, u - u0) if self.orient == 'v' else (u - u0, v - v0)
        return a, cr - self.slope * (a - self.a_mid)


def estimate_slope(img, roi, orient, max_slope=0.05, n=21):
    """Wire slope (across px per along px) maximising the variance of the along-averaged profile."""
    wf = WireFrame(img, roi, orient, 0.0)
    if wf.na < 16 or wf.nc < 16:
        return 0.0, 0.0
    step = max(1, wf.na // 256)
    raw = wf.raw[::step]
    na = raw.shape[0]
    a_mid = (na - 1) / 2.0
    m = int(math.ceil(max_slope * step * na / 2.0)) + 1
    if wf.nc - 2 * m < 8:
        m = max(1, wf.nc // 4)
    rows = np.arange(na)[:, None]

    def score(s):
        sh = s * step * (np.arange(na) - a_mid)
        cc = np.arange(wf.nc)[None, :] + sh[:, None]
        c0 = np.floor(cc).astype(int)
        f = cc - c0
        A = raw[rows, np.clip(c0, 0, wf.nc - 1)] * (1 - f) + raw[rows, np.clip(c0 + 1, 0, wf.nc - 1)] * f
        return float(np.var(A[:, m:wf.nc - m].mean(axis=0)))
    ss = np.linspace(-max_slope, max_slope, n)
    v = np.array([score(s) for s in ss])
    i = int(np.argmax(v))
    best = float(ss[i])
    if 0 < i < n - 1:
        den = v[i - 1] - 2 * v[i] + v[i + 1]
        if den < 0:
            best = float(ss[i] + 0.5 * (v[i - 1] - v[i + 1]) / den * (ss[1] - ss[0]))
    q = float((v.max() - np.median(v)) / (v.max() + 1e-12))
    return best, q


def wire_layout(wf, pixel=None, min_w_px=2):
    """Wires in a WireFrame: along-median profile, Otsu split metal (bright) / dielectric, runs.

    Returns dict(P, thr, wires=[dict(s, e, c, w, partial)], gaps=[dict(s, e, c, w, left, right)], pitch, width,
    m_lvl, g_lvl, contrast, noise_px (single-pixel noise), snr, slope [, pitch_m, width_m, gap_m]) or None."""
    W = wf.W
    m = wf.margin
    if wf.nc - 2 * m < 6 or wf.na < 8:
        return None
    P = np.median(W, axis=0)
    core = P[m:wf.nc - m]
    thr = otsu(core)
    metal = P > thr
    metal[:m] = False
    metal[wf.nc - m:] = False
    merged = []
    for s, e in runs(metal):
        if merged and s - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    rr = [(s, e) for s, e in merged if e - s >= min_w_px]
    if len(rr) < 2:
        return None
    wires = [dict(s=s, e=e, c=(s + e - 1) / 2.0, w=e - s, partial=bool(s <= m + 1 or e >= wf.nc - m - 1))
             for s, e in rr]
    gaps = [dict(s=wires[i]['e'], e=wires[i + 1]['s'], c=(wires[i]['e'] + wires[i + 1]['s'] - 1) / 2.0,
                 w=wires[i + 1]['s'] - wires[i]['e'], left=i, right=i + 1) for i in range(len(wires) - 1)]
    full = [x for x in wires if not x['partial']] or wires
    cs = np.array([x['c'] for x in wires])
    pitch = float(np.median(np.diff(cs))) if len(cs) > 1 else None
    width = float(np.median([x['w'] for x in full]))

    def inner(s, e):
        k = 1 if e - s > 3 else 0
        return P[s + k:e - k]
    mv = np.concatenate([inner(x['s'], x['e']) for x in full])
    gv = np.concatenate([inner(g['s'], g['e']) for g in gaps]) if gaps else np.array([])
    m_lvl = float(np.median(mv))
    g_lvl = float(np.median(gv)) if len(gv) else float(np.min(core))
    noise_px = rsig(np.diff(W[:, m:wf.nc - m], axis=0)) / math.sqrt(2)
    contrast = m_lvl - g_lvl
    out = dict(P=P, thr=thr, wires=wires, gaps=gaps, pitch=pitch, width=width, m_lvl=m_lvl, g_lvl=g_lvl,
               contrast=contrast, noise_px=noise_px, snr=contrast / (noise_px + 1e-9), slope=wf.slope)
    if pixel:
        out.update(pitch_m=pitch * pixel if pitch else None, width_m=width * pixel,
                   gap_m=(pitch - width) * pixel if pitch else None)
    return out


def strip_profile(wf, c0, c1):
    """Along-profile: mean of W columns [c0, c1) (None if empty)."""
    c0, c1 = int(max(0, c0)), int(min(wf.nc, c1))
    if c1 <= c0:
        return None
    return wf.W[:, c0:c1].mean(axis=1)


def thirds(s, e):
    """Three sub-strips (start, end) of [s, e); for runs narrower than 3 px they overlap (each >= 1 px)."""
    w = e - s
    if w >= 3:
        k = w / 3.0
        return [(s, int(round(s + k))), (int(round(s + k)), int(round(s + 2 * k))), (int(round(s + 2 * k)), e)]
    return [(s, s + 1), (s, e), (e - 1, e)]


def smooth_radius(noise_px, contrast, strip_w, pixel, z_noise=0.12, max_m=0.3e-6):
    """Along-smoothing radius [px] that brings the z noise of a strip profile to ~``z_noise``, capped at max_m."""
    if contrast <= 0:
        return 1
    need = (noise_px / (contrast * z_noise)) ** 2 / max(1, strip_w)
    r = int(math.ceil(max(0.0, (need - 1) / 2.0)))
    rmax = max(1, int(round(max_m / pixel))) if pixel else 3
    return int(min(r, rmax))


def detect_in_roi(img, roi, orient, pixel, detector, slope=None, **kw):
    """Wire frame + slope + layout for ``roi``, then ``detector(wf, layout, pixel, **kw) -> [cand]`` (wire-frame
    coordinates 'a', 'c'); every candidate gets image pixels 'u', 'v'. Returns (cands, wf, layout)."""
    if slope is None:
        slope, _ = estimate_slope(img, roi, orient)
    wf = WireFrame(img, roi, orient, slope)
    lay = wire_layout(wf, pixel)
    if lay is None and not getattr(detector, 'accepts_no_layout', False):
        return [], wf, None
    cands = detector(wf, lay, pixel, **kw) or []
    for c in cands:
        c['u'], c['v'] = (float(t) for t in wf.to_img(c['a'], c['c']))
        c['orient'] = orient
    return cands, wf, lay


# ---- focus metric -------------------------------------------------------------------------------------------------

def _profile_sharp(p):
    p = np.asarray(p, np.float64)
    if p.size < 8:
        return 0.0
    d = np.diff(p)
    return float(np.mean(d * d) / (np.mean(p) ** 2 + 1e-9))


def wire_metric(parts):
    """Focus / stig metric fn (img, ro) -> float from wire profiles. ``parts``: list of (roi, orient, slope); each
    part's along-averaged profile sharpness (mean squared derivative / mean^2) is summed. Use one 'v' and one 'h'
    part for the stigmator (blur in x and in y both lower it)."""
    def m(img, ro=None):
        tot = 0.0
        for roi, orient, slope in parts:
            wf = WireFrame(img, roi, orient, slope)
            mm = wf.margin
            if wf.nc - 2 * mm < 8:
                continue
            tot += _profile_sharp(wf.W[:, mm:wf.nc - mm].mean(axis=0))
        return tot
    return m


# ---- stage helpers ------------------------------------------------------------------------------------------------

MIN_FRAME_S = 0.5          # operator rule: never scan faster than ~0.4 s / frame (noise picks up as blobs)
MAX_FLOOR_DOSE = 3e-4      # the frame-time floor may raise the dose up to this (charging seen from ~4e-4)


def scan_kw(scope, mag, dose=HC.SAFE_DOSE, max_frame_s=3.0, res='1024x768', min_frame_s=MIN_FRAME_S):
    """Scan controls for ``mag``: full res, dwell for the dose limit (and a frame-time cap), never faster than
    ``min_frame_s`` per frame unless that would exceed MAX_FLOOR_DOSE."""
    K = HC.field_K(scope)
    pixel = K / float(mag) / 1024
    I = getattr(scope, 'probe_current', None) or (getattr(scope, 'last_ro', None) or {}).get('probeCurrent')
    d = HC.dwell_for_dose(scope, I, pixel, 1, dose)
    d = min(d, max_frame_s / (1024 * 768 * 1.1))
    if min_frame_s:
        d = max(d, min(min_frame_s / (1024 * 768 * 1.1), HC.dwell_for_dose(scope, I, pixel, 1, MAX_FLOOR_DOSE)))
    kw = {'dwell': scope.clip('dwell', d)}
    if scope.has('res'):
        kw['res'] = res
    if scope.has('reduced') and scope.cur.get('reduced'):
        kw['reduced'] = False
    return kw


def slow_scan_kw(scope, frame_s, res='1024x768'):
    """SLOW scan controls by FRAME TIME (not by a dose cap): dwell = frame_s / (1024 * 768 * 1.1), full res, never
    faster than MIN_FRAME_S. The dose is policed by the charging read-out (one back-off step), not a fixed cap: the
    live 2.5e-4 cap gave 0.41 us / 0.35 s frames at 53 nm (snr 1.2) and the track-crack scan failed on noise."""
    t = max(float(frame_s), MIN_FRAME_S)
    kw = {'dwell': scope.clip('dwell', t / (1024 * 768 * 1.1))}
    if scope.has('res'):
        kw['res'] = res
    if scope.has('reduced') and scope.cur.get('reduced'):
        kw['reduced'] = False
    return kw


DETECT_FRAME_BACKOFF_S = 1.5   # slow scan frame after ONE charging back-off step (still >= 1 s)


DETECT_DOSE = 2.5e-4      # [C/m^2 / native px] slow, high-SNR detection frames (charging seen from ~4e-4; one
#                           back-off step to HC.SAFE_DOSE when the charging readout trips)


def capped_bracket(scope, key, metric_fn, step, n_each_side=3, max_frames=9, log=print, label=None, flat_frac=0.03,
                   centre=None, **kw):
    """ONE bracket of ``key``: at most ``max_frames`` fresh frames, at most one extension, no widening. A flat curve
    (spread < ``flat_frac`` of the mean) or a failed fit keeps the start value. Returns the control_bracket dict plus
    'gain' (best / start-value metric - 1, None if unknown)."""
    c0 = float(scope.cur.get(key) or 0.0) if centre is None else float(centre)
    r = HC.control_bracket(scope, key, metric_fn, c0, float(step), n_each_side=n_each_side, n_avg=1,
                           max_extend=1, max_widen=0, max_frames=max_frames, log=log, label=label or key, **kw)
    ms = [c['mean'] for c in r['curve'] if c['mean'] is not None]
    spread = (max(ms) - min(ms)) / (abs(float(np.mean(ms))) + 1e-12) if len(ms) >= 3 else 0.0
    m0 = [c['mean'] for c in r['curve'] if c['mean'] is not None and abs(c['x'] - c0) <= 1e-9 * max(1.0, abs(c0))]
    r['gain'] = (max(ms) / m0[0] - 1.0) if (m0 and m0[0] > 0) else None
    r['no_gain'] = r['gain'] is not None and r['gain'] < flat_frac     # optimum ~ start value: stop iterating
    if spread < flat_frac or r['status'] in ('flat', 'too few valid points'):
        scope.set(**{key: scope.clip(key, c0)})
        log(f'  {label or key}: flat curve (spread {spread:.1%}) -> keep {c0:.6g}')
        r.update(best=c0, kept=True, no_gain=True)
    return r


def mag_for_pixel(scope, pixel):
    return scope.clip('mag', HC.field_K(scope) / (float(pixel) * 1024))


def band_pixels(ro, band, Jn, shape):
    """Across range [px] of a band (stage-coordinate model) in the frame with read-outs ``ro``."""
    p0 = HC.pixel_of_stage(ro, band['edge0'], Jn, shape)
    p1 = HC.pixel_of_stage(ro, band['edge1'], Jn, shape)
    k = 0 if band['axis'] == 'x' else 1
    lo, hi = sorted((p0[k], p1[k]))
    return lo, hi


def roi_for_band(ro, band, Jn, shape, shrink_px=3, along=None):
    """ROI (u0, v0, u1, v1) of the part of ``band`` in this frame (optionally limited along to (lo, hi) px)."""
    h, w = shape[:2]
    lo, hi = band_pixels(ro, band, Jn, shape)
    lo, hi = lo + shrink_px, hi - shrink_px
    if band['axis'] == 'x':
        a0, a1 = (0, h) if along is None else along
        return (max(0, lo), max(0, a0), min(w, hi), min(h, a1))
    a0, a1 = (0, w) if along is None else along
    return (max(0, a0), max(0, lo), min(w, a1), min(h, hi))


# ---- the shared pipeline -----------------------------------------------------------------------------------------

class AsicHunt:
    """Shared pipeline; see the module docstring (PUBLIC API)."""

    layer = 'M4'
    final_px = 32.0
    scan_px_per_width = 12.0          # scan pixel = min(width / this, pitch / 24), clipped to scan_pixel_range
    scan_pixel_range = (0.04e-6, 0.25e-6)
    final_pixel_min = 20e-9          # ~6000x max: higher mags charged the gap sample and made 'sharp' harder
    final_pixel_max = 0.12e-6
    scan_frame_s = None              # None: dose-capped scan frames (legacy detect_kw); float: SLOW scan frames [s]
    tune_frame_s = None              # None: legacy column-tune frames; float: column tune on frames of this length [s]
    # zoom ladder / focus / lock by FRAME TIME (None: legacy dose-capped frames, which get fast at high mag). Operator
    # rule: never < 0.4 s; 0.5-1 s to track / focus; 1-3.5 s for a deciding frame. One back-off notch on charging.
    ladder_frame_s = None            # zoom-ladder steps (tracking the known candidate) [s]
    focus_frame_s = None             # ladder refocus + final focus / stig brackets [s]
    confirm_frame_s = None           # final lock / confirm frames after the final focus [s]
    final_stig_step = None           # float: final-mag stig check = 3-point +-step bracket per axis (else legacy)
    coarse_stig = False              # column tune: coarse stig sweep 0, +-0.3, +-0.6, +-0.9 then +-0.1 (gap lesson)

    def detector(self, wf, lay, pixel):              # task supplied
        raise NotImplementedError

    def __init__(self, sess, scope, log, args, practice_id):
        self.sess, self.sc, self.log, self.args = sess, scope, log, args
        self.pid = practice_id
        self.S = log.summary
        self.Jn = np.eye(2)
        self.t0 = time.time()
        self.budget = dict(actions=420, time=1200.0)
        b = (getattr(sess, 'entry', None) or {}).get('budget') or {}
        self.budget.update({k: float(b[k]) for k in ('actions', 'time') if b.get(k)})
        self.dbg = bool(getattr(args, 'debug_frames', False))
        self.state = {}
        self.detect_dose = DETECT_DOSE
        self.slow_backoff = False                       # one back-off step of the slow frames after charging

    # -- utilities
    def guard(self):
        HC.budget_guard(self.sess, self.sc, self.t0, actions=self.budget['actions'], time_s=self.budget['time'],
                        reserve_actions=12, reserve_time=60.0)

    def phase(self, name):
        self.log.phase(name, self.sess, self.sc)
        self.guard()

    def snap(self, name, img, marks=(), caption=None, force=False):
        if self.dbg or force:
            try:
                self.log.image(name, img, marks=marks, caption=caption)
            except Exception as e:                      # noqa: BLE001
                self.log(f'  (png {name} failed: {e})')

    def frame(self):
        img, ro = self.sc.frame()
        self.sc.last_ro = ro
        if ro.get('charging'):
            self.log.warn(f"charging reported at {float(ro.get('mag') or 0):.0f}x")
            if self.detect_dose > HC.SAFE_DOSE:         # ONE back-off step (no repeated halving)
                self.detect_dose = HC.SAFE_DOSE
                self.log.warn(f'  detection dose -> {HC.SAFE_DOSE:.1e} C/m^2 (one step back)')
            if (self.scan_frame_s or self.tune_frame_s or self.ladder_frame_s or self.focus_frame_s
                    or self.confirm_frame_s) and not self.slow_backoff:
                self.slow_backoff = True
                self.log.warn(f'  slow scan / tune frames -> <= {DETECT_FRAME_BACKOFF_S:.1f} s (one step back)')
        return img, ro

    def slow_frame_s(self, t):
        return min(t, DETECT_FRAME_BACKOFF_S) if self.slow_backoff else t

    def hi_frame_s(self, t):
        """Zoom / focus / lock frame time after ONE charging back-off notch: 0.6x, never below MIN_FRAME_S."""
        return max(MIN_FRAME_S, 0.6 * float(t)) if self.slow_backoff else float(t)

    def focus_kw(self, mag):
        """Focus-bracket frames: ``focus_frame_s`` by frame time, else the legacy dose-capped scan_kw."""
        if self.focus_frame_s:
            return slow_scan_kw(self.sc, self.hi_frame_s(self.focus_frame_s))
        return scan_kw(self.sc, mag)

    def confirm_kw(self, mag):
        """Final lock / confirm frames: ``confirm_frame_s`` by frame time, else the legacy detect_kw."""
        if self.confirm_frame_s:
            return slow_scan_kw(self.sc, self.hi_frame_s(self.confirm_frame_s))
        return self.detect_kw(mag)

    def scan_frame_kw(self, mag):
        """Scan-tile controls: SLOW frames of ``scan_frame_s`` (one back-off after charging); legacy detect_kw when
        ``scan_frame_s`` is None (subclasses that patch scan_kw keep their behaviour)."""
        if self.scan_frame_s:
            return slow_scan_kw(self.sc, self.slow_frame_s(self.scan_frame_s))
        return self.detect_kw(mag)

    def detect_kw(self, mag):
        """SLOW high-SNR scan controls for every frame a decision is made from (scan, band measure, zoom ladder,
        lock): dwell for ``self.detect_dose`` (frame <= 3.5 s). Fast frames only for bracket points."""
        return scan_kw(self.sc, mag, dose=self.detect_dose, max_frame_s=3.5,
                       min_frame_s=1.0 if self.detect_dose > HC.SAFE_DOSE else MIN_FRAME_S)

    # -- 1. column
    def setup(self):
        sc, log = self.sc, self.log
        ro = self.sess.readouts()
        log(f"start: mag {ro.get('mag')}, detector {sc.cur.get('detector')}, hv {sc.cur.get('hv')}, "
            f"stage {ro.get('stage')}, focus {ro.get('focus')}, stig ({sc.cur.get('stigX')}, {sc.cur.get('stigY')})")
        self.S['start'] = dict(readouts={k: ro.get(k) for k in ('mag', 'focus', 'stage', 'probeCurrent', 'hv')},
                               controls={k: sc.cur.get(k) for k in ('detector', 'hv', 'spot', 'stigX', 'stigY',
                                                                    'contrast', 'brightness', 'res', 'dwell')})
        self.S['setup'] = HC.setup_column(sc, self.sess, log)
        det = getattr(self.args, 'detector', 'bse')
        if det in ('bse', 'etd') and sc.has('detector') and sc.cur.get('detector') != det:
            opts = sc.ctrl['detector'].get('options') or [det]
            if det in opts:
                sc.set(detector=det)
                log(f'  detector -> {det}')
        self.phase('setup')

    # -- 2. low-mag survey for the window
    def survey_window(self):
        sc, log = self.sc, self.log
        mag = sc.clip('mag', SURVEY_MAG)
        kw = HC.survey_scan_kw(sc, n_frames=8)
        pix = HC.field_K(sc) / mag / 1024
        kw['dwell'] = min(kw['dwell'], HC.dwell_for_dose(sc, getattr(sc, 'probe_current', None), pix, 1))
        lo, hi = sc.lim('stageX')
        x0, y0 = (0.0, 0.0) if (lo is None or lo <= 0 <= hi) else (float(sc.cur.get('stageX', 0.0)),
                                                                   float(sc.cur.get('stageY', 0.0)))
        sc.set(stageX=x0, stageY=y0, mag=mag, **kw)
        img, ro = self.frame()
        img, ro, ex = HC.check_exposure(sc, img, log)
        self.S['survey_exposure'] = ex
        self.snap('survey_100x', img)
        win = find_window(img, ro['pixel'], log, allow_partial=True)
        if win is None or win.get('partial'):
            # the ONE focus bracket before the window is confirmed (focus = stage wd is usually fine at 100x)
            fb = capped_bracket(sc, 'focus', HC.make_metric('hf', r_lo=1, r_hi=3), focus_step(ro, 0.35),
                                n_each_side=3, max_frames=9, log=log)
            self.S['focus_100x'] = fb
            img, ro = self.frame()
            w1 = find_window(img, ro['pixel'], log, allow_partial=True)
            if w1 is not None and (win is None or not w1.get('partial')):
                win = w1
        frames = [(img, ro, win)]
        if win is None:
            log('  window not in the first 100x frame: grid survey')
            for (x, y) in HC.plan_grid(sc, ro['pixel'], self.Jn, 9):
                self.guard()
                sc.set(stageX=float(x), stageY=float(y))
                im2, ro2 = self.frame()
                w2 = find_window(im2, ro2['pixel'], log, allow_partial=True)
                frames.append((im2, ro2, w2))
                if w2 is not None and w2.get('alternations', 0) >= 2:
                    break
        found = [f for f in frames if f[2] is not None]
        if not found:
            raise HC.Stop('stepped window not found at 100x')
        img, ro, win = max(found, key=lambda f: (not f[2].get('partial'), f[2]['score']))
        self.S['window_100x'] = {k: v for k, v in win.items() if k != 'R'}
        self.snap('window_100x', img, marks=[(win['centre'][0], win['centre'][1], 30)], force=True)
        try:
            Jn, info = HC.calibrate_mapping(sc, img, ro, log=log)
            if info.get('verified') and np.all(np.isfinite(Jn)) and abs(np.linalg.det(Jn) - 1) < 0.2:
                self.Jn = np.asarray(Jn, float)
            else:
                log('  mapping not verified: identity used')
            self.S['mapping'] = dict(Jn=self.Jn.tolist(), method=info.get('method'), verified=info.get('verified'))
        except HC.Stop:
            raise
        except Exception as e:                          # noqa: BLE001
            log(f'  mapping calibration failed ({e}): identity')
        u0, v0, u1, v1 = win['box']
        self.win_lo = dict(img_shape=img.shape, ro=ro, win=win,
                           centre=HC.stage_of_pixel(ro, win['centre'], self.Jn, img.shape),
                           corners=[HC.stage_of_pixel(ro, p, self.Jn, img.shape) for p in ((u0, v0), (u1, v1))])
        log(f"  window centre at stage ({self.win_lo['centre'][0] * 1e6:.1f}, {self.win_lo['centre'][1] * 1e6:.1f}) um")
        self.phase('survey')
        return win

    # -- 3. window frame: precise bands, layers
    def window_model(self):
        sc, log = self.sc, self.log
        win = self.win_lo['win']
        pix_lo = self.win_lo['ro']['pixel']
        u0, v0, u1, v1 = win['box']
        across_m = ((u1 - u0) if win['axis'] == 'x' else (v1 - v0)) * pix_lo
        n_px = 1024 if win['axis'] == 'x' else 768
        across_m = max(across_m, 260e-6)           # frame the whole staircase (+ featureless band) around what was seen
        pixel = max(0.15e-6, min(0.45e-6, 1.25 * across_m / n_px))
        mag = mag_for_pixel(sc, pixel)
        cx, cy = self.win_lo['centre']
        sc.set(stageX=float(cx), stageY=float(cy), mag=mag, **scan_kw(sc, mag))
        img, ro = self.frame()
        img, ro, _ = HC.check_exposure(sc, img, log)
        st = focus_step(ro, 0.4)
        m = HC.make_metric('hf', r_lo=1, r_hi=4)
        fb = capped_bracket(sc, 'focus', m, 2 * st, n_each_side=3, max_frames=9, log=log)
        self.S['focus_window'] = dict(coarse=fb)
        img, ro = self.frame()
        model = self.analyse_window(img, ro)
        if model.get('source') == 'refound' and not fb.get('kept'):   # window confirmed + coarse curve peaked
            self.S['focus_window']['fine'] = capped_bracket(sc, 'focus', m, 0.7 * st, n_each_side=2, max_frames=5,
                                                            log=log)
            img, ro = self.frame()
        ax = model['axis']
        self.snap('window', img, force=True,
                  marks=[(((b['lo_px'] + b['hi_px']) / 2, img.shape[0] / 2, 12) if ax == 'x'
                          else (img.shape[1] / 2, (b['lo_px'] + b['hi_px']) / 2, 12)) for b in model['bands']],
                  caption=' '.join(f"{b.get('layer', '?')}:{b['orient']}" for b in model['bands']))
        self.model = model
        self.phase('window')
        return model

    def analyse_window(self, img, ro):
        log = self.log
        pixel = float(ro['pixel'])
        win = find_window(img, pixel, log, R=max(3, round(3e-6 / pixel)))
        lo_win = self.win_lo['win']
        source = 'refound'
        if win is None or len(win['bands']) < min(2, len(lo_win['bands'])):
            log.warn('window not re-found at the window magnification: using the 100x band positions')
            win = self.project_low_bands(ro, img.shape)
            source = 'projected from 100x'
            if win is None:
                raise HC.Stop('window lost: the 100x bands do not project into the window frame')
        axis = win['axis']
        u0, v0, u1, v1 = win['box']
        al0, al1 = (v0, v1) if axis == 'x' else (u0, u1)
        mal = int(0.1 * (al1 - al0))
        bands = []
        for b in win['bands']:
            lo, hi = b['lo'], b['hi']
            sh = max(2, int(0.08 * (hi - lo)))
            roi = (lo + sh, al0 + mal, hi - sh, al1 - mal) if axis == 'x' else (al0 + mal, lo + sh, al1 - mal, hi - sh)
            slope, q = estimate_slope(img, roi, b['orient'])
            lay = wire_layout(WireFrame(img, roi, b['orient'], slope), pixel)
            rec = dict(lo_px=lo, hi_px=hi, orient=b['orient'], slope=slope, slope_q=q, axis=axis)
            if lay:
                rec.update(pitch_m=lay.get('pitch_m'), width_m=lay.get('width_m'), gap_m=lay.get('gap_m'),
                           n_wires=len(lay['wires']), snr=lay['snr'], m_lvl=lay['m_lvl'], g_lvl=lay['g_lvl'])
            mid_al = (al0 + al1) / 2.0
            e0, e1 = ((lo, mid_al), (hi, mid_al)) if axis == 'x' else ((mid_al, lo), (mid_al, hi))
            rec['edge0'] = HC.stage_of_pixel(ro, e0, self.Jn, img.shape)
            rec['edge1'] = HC.stage_of_pixel(ro, e1, self.Jn, img.shape)
            rec['centre'] = tuple(float(t) for t in (np.array(rec['edge0']) + np.array(rec['edge1'])) / 2)
            bands.append(rec)
        bw = float(np.median([b['hi_px'] - b['lo_px'] for b in bands]))
        d_lo = border_distance(img, axis, bands[0]['lo_px'], -1, bw, al0 + mal, al1 - mal)
        d_hi = border_distance(img, axis, bands[-1]['hi_px'], +1, bw, al0 + mal, al1 - mal)
        top_end = rule = None
        lo_open = d_lo is not None and d_lo > 0.5 * bw
        hi_open = d_hi is not None and d_hi > 0.5 * bw
        if lo_open != hi_open:
            top_end, rule = ('lo' if lo_open else 'hi'), f'featureless band (border distance lo {d_lo}, hi {d_hi} px)'
        if top_end is None:
            p0, p1 = bands[0].get('pitch_m'), bands[-1].get('pitch_m')
            if p0 and p1 and abs(p0 - p1) > 0.15 * max(p0, p1):
                top_end = 'hi' if p0 < p1 else 'lo'
                rule = f'finest pitch end is M1 ({p0 * 1e6:.2f} vs {p1 * 1e6:.2f} um)'
        if top_end is None:
            top_end, rule = 'hi', 'sandbox orientation (M4 at the +axis end)'
        override = getattr(self.args, 'layer_order', 'auto')
        if override in ('lo', 'hi'):
            top_end, rule = override, 'command-line override'
        order = list(range(len(bands)))
        if top_end == 'hi':
            order = order[::-1]
        for k, i in enumerate(order[:4]):
            bands[i]['layer'] = ('M4', 'M3', 'M2', 'M1')[k]
        layers = {b['layer']: i for i, b in enumerate(bands) if 'layer' in b}
        alt_ok = all(bands[i]['orient'] != bands[i + 1]['orient'] for i in range(len(bands) - 1))
        lo_c = self.win_lo['corners']
        k_al = 1 if axis == 'x' else 0
        along = tuple(sorted((float(lo_c[0][k_al]), float(lo_c[1][k_al]))))
        model = dict(axis=axis, bands=bands, layers=layers, top_end=top_end, rule=rule, along_stage=along, source=source,
                     border=dict(lo=d_lo, hi=d_hi, band_px=bw), alternating=alt_ok, pixel=pixel)
        log('  layers: ' + ', '.join(f"{b.get('layer', '-')}={b['orient']} pitch {(b.get('pitch_m') or 0) * 1e6:.2f} "
                                     f"um width {(b.get('width_m') or 0) * 1e6:.2f} um" for b in bands)
            + f'; rule: {rule}; alternating {alt_ok}')
        self.S['window_model'] = model
        if len(bands) != 4:
            log.warn(f'{len(bands)} striped bands found (expected 4): layer labels may be off')
        return model

    def project_low_bands(self, ro, shape):
        """The 100x window (box + bands) mapped into the current frame through the stage mapping."""
        lw, lro = self.win_lo['win'], self.win_lo['ro']
        shp = self.win_lo['img_shape']
        axis = lw['axis']
        u0, v0, u1, v1 = lw['box']
        mid = ((v0 + v1) / 2.0) if axis == 'x' else ((u0 + u1) / 2.0)

        def proj(p):
            st = HC.stage_of_pixel(lro, p, self.Jn, shp)
            return HC.pixel_of_stage(ro, st, self.Jn, shape)
        bands = []
        for b in lw['bands']:
            p0 = proj((b['lo'], mid) if axis == 'x' else (mid, b['lo']))
            p1 = proj((b['hi'], mid) if axis == 'x' else (mid, b['hi']))
            k = 0 if axis == 'x' else 1
            lo, hi = sorted((p0[k], p1[k]))
            bands.append(dict(lo=int(round(lo)), hi=int(round(hi)), orient=b['orient']))
        c0 = proj((u0, v0))
        c1 = proj((u1, v1))
        h, w = shape[:2]
        box = (int(max(0, min(c0[0], c1[0]))), int(max(0, min(c0[1], c1[1]))),
               int(min(w, max(c0[0], c1[0]))), int(min(h, max(c0[1], c1[1]))))
        bands = [b for b in bands if b['hi'] > 0 and b['lo'] < (w if axis == 'x' else h)]
        if not bands or box[2] - box[0] < 16 or box[3] - box[1] < 16:
            return None
        return dict(box=box, axis=axis, bands=bands, alternations=0, score=0.0)

    # -- 4. scan along the target band
    def target_band(self):
        i = self.model['layers'].get(self.layer)
        if i is None:
            raise HC.Stop(f'layer {self.layer} not identified in the window')
        return self.model['bands'][i]

    def neighbour_band(self, i):
        bands = self.model['bands']
        nb = [j for j in (i + 1, i - 1) if 0 <= j < len(bands) and bands[j]['orient'] != bands[i]['orient']]
        return nb[0] if nb else None

    def scan_pixel(self, band):
        w = band.get('width_m') or 2e-6
        p = band.get('pitch_m') or 2 * w
        pix = min(w / self.scan_px_per_width, p / 24.0)
        return float(min(max(pix, self.scan_pixel_range[0]), self.scan_pixel_range[1]))

    def scan_positions(self, band, pixel):
        """Stage positions stepping along the band (15 % overlap), centred across on the band."""
        axis = self.model['axis']
        al0, al1 = self.model['along_stage']
        al0, al1 = al0 + 4e-6, al1 - 4e-6
        field_al = pixel * (768 if axis == 'x' else 1024)
        if al1 - al0 <= field_al:
            cs = [(al0 + al1) / 2]
        else:
            n = int(math.ceil((al1 - al0 - field_al) / (0.85 * field_al))) + 1
            cs = list(np.linspace(al0 + field_al / 2, al1 - field_al / 2, n))
        c = band['centre']
        return [((c[0], float(a)) if axis == 'x' else (float(a), c[1])) for a in cs]

    def column_tune(self, band_i, pixel):
        """Focus + stig at the scan mag on the boundary between the target band and a neighbour of the other wire
        direction (blur along x AND y both lower the metric, so the stig brackets are well posed)."""
        sc, log = self.sc, self.log
        bands = self.model['bands']
        b = bands[band_i]
        j = self.neighbour_band(band_i)
        mag = mag_for_pixel(sc, pixel)
        tgt = list(b['centre'] if j is None else (np.array(b['centre']) + np.array(bands[j]['centre'])) / 2)
        al = self.model['along_stage']
        tgt[1 if self.model['axis'] == 'x' else 0] = (al[0] + al[1]) / 2
        tkw = slow_scan_kw(sc, self.slow_frame_s(self.tune_frame_s)) if self.tune_frame_s else scan_kw(sc, mag)
        sc.set(stageX=float(tgt[0]), stageY=float(tgt[1]), mag=mag, **tkw)
        img, ro = self.frame()
        parts = [(roi_for_band(ro, b, self.Jn, img.shape), b['orient'], b['slope'])]
        if j is not None:
            parts.append((roi_for_band(ro, bands[j], self.Jn, img.shape), bands[j]['orient'], bands[j]['slope']))
        parts = [p for p in parts if p[0][2] - p[0][0] > 16 and p[0][3] - p[0][1] > 16]
        metric = wire_metric(parts) if parts else HC.make_metric('hf', r_lo=1, r_hi=4)
        st = focus_step(ro, 0.4)
        out = dict(parts=[(tuple(int(round(x)) for x in p[0]), p[1]) for p in parts])
        flat = 0.03
        if self.tune_frame_s:
            # metric noise from a repeat frame at the start value: curves within ~2.5 x this are noise (live: focus /
            # stig curves 0.0094-0.0118 on 0.35 s frames were pure noise and moved the stig at random)
            img2, _ = self.frame()
            m1, m2 = metric(img, ro), metric(img2, ro)
            noise = abs(m1 - m2) / (abs(0.5 * (m1 + m2)) + 1e-12)
            flat = float(min(max(0.03, 2.5 * noise), 0.3))
            out['metric_noise'] = noise
            log(f"  column tune: {float(sc.cur.get('dwell') or 0) * 1e6:.2f} us dwell, metric noise {noise:.1%} "
                f"-> flat below {flat:.1%}")
        out['focus'] = capped_bracket(sc, 'focus', metric, st, n_each_side=3, max_frames=9, log=log, flat_frac=flat)
        do_stig = True
        if self.tune_frame_s:
            ms = [c['mean'] for c in out['focus']['curve'] if c['mean'] is not None]
            sp = (max(ms) - min(ms)) / (abs(float(np.mean(ms))) + 1e-12) if len(ms) >= 3 else 0.0
            if sp < 1.2 * flat:
                do_stig = False
                log(f'  column tune: focus curve spread {sp:.1%} within noise -> stig skipped')
        if do_stig and not getattr(self.args, 'no_stig', False) and len(parts) == 2 and self.coarse_stig:
            out['stig'] = self.coarse_stig_sweep(metric, flat)
            if out['stig'].get('moved'):
                out['stig']['refocus'] = capped_bracket(sc, 'focus', metric, st, n_each_side=2, max_frames=5, log=log,
                                                        flat_frac=flat)
        elif do_stig and not getattr(self.args, 'no_stig', False) and len(parts) == 2:
            # ONE capped pass per axis (<= 5 frames each, one extension); stigY only if stigX gained >= 3 %; one short
            # refocus only if the stig moved. Worst case column tune: 9 + 5 + 5 + 5 = 24 frames (was ~90).
            sstep = float(getattr(self.args, 'stig_step', 0.03))
            sx = capped_bracket(sc, 'stigX', metric, sstep, n_each_side=2, max_frames=5, log=log, flat_frac=flat)
            passes = [sx]
            if True:                                    # both axes: astigmatism may be on one axis only
                passes.append(capped_bracket(sc, 'stigY', metric, sstep, n_each_side=2, max_frames=5, log=log,
                                             flat_frac=flat))
            if any(not p.get('no_gain') for p in passes):
                passes.append(capped_bracket(sc, 'focus', metric, st, n_each_side=2, max_frames=5, log=log,
                                             flat_frac=flat))
            out['stig'] = dict(passes=passes)
        self.S['column_tune'] = out
        self.phase('column tune')
        return out

    def coarse_stig_sweep(self, metric, flat=0.03, coarse=(-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9), fine=(-0.1, 0.0, 0.1)):
        """Coarse-to-fine stigmator at the (moderate) scan mag on the x + y wire edges (hunt_gap_particle.stig_on_mass
        lesson: narrow +-0.06 brackets / high-mag low-dose curves are noise; the live operator needed ~-0.6). Per axis
        7 points around the current value, then +-0.1; a curve whose spread or gain over the start value is within
        ``flat`` (the measured metric noise) keeps the start value. ~20 frames."""
        sc, log = self.sc, self.log
        thr = max(0.03, float(flat))

        def sweep(ax, offsets):
            c0 = float(sc.cur.get(ax) or 0.0)
            pts = []
            for o in offsets:
                v = sc.clip(ax, c0 + o)
                if any(abs(v - p[0]) < 1e-9 for p in pts):
                    continue
                sc.set(**{ax: v})
                img, ro = self.frame()
                m = metric(img, ro)
                pts.append((float(v), float(m) if m is not None and np.isfinite(m) else float('nan')))
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            fin = np.isfinite(ys)
            y0 = [y for x, y in pts if abs(x - c0) < 1e-9 and np.isfinite(y)]
            top = float(np.nanmax(ys)) if fin.any() else 0.0
            spread = (top - float(np.nanmin(ys))) / (abs(top) + 1e-12) if fin.sum() >= 3 else 0.0
            gain = (top / y0[0] - 1.0) if (y0 and y0[0] > 0) else None
            curve = [[x, y] for x, y in pts]
            if fin.sum() < 3 or spread < thr or (gain is not None and gain < thr):
                sc.set(**{ax: sc.clip(ax, c0)})
                log(f'  {ax} sweep: flat / no gain (spread {spread:.1%}, gain {gain if gain is None else f"{gain:.1%}"}) '
                    f'-> kept {c0:+.3f}')
                return dict(best=c0, start=c0, curve=curve, flat=True)
            ysf = np.where(fin, ys, -np.inf)
            i = int(np.argmax(ysf))
            best = float(xs[i])
            if 0 < i < len(xs) - 1 and np.all(np.isfinite(ys[i - 1:i + 2])):
                a, b, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
                if a < 0:
                    best = float(np.clip(-b / (2 * a), xs[i - 1], xs[i + 1]))
            sc.set(**{ax: sc.clip(ax, best)})
            log(f'  {ax} sweep: best {best:+.3f} (gain {gain if gain is None else f"{gain:.1%}"}); curve '
                + ' '.join(f'{x:+.2f}:{y:.4g}' for x, y in pts))
            return dict(best=best, start=c0, curve=curve, gain=gain)

        out = {}
        out['stigX'] = sweep('stigX', coarse)
        out['stigY'] = sweep('stigY', coarse)
        if not (out['stigX'].get('flat') and out['stigY'].get('flat')):
            out['stigX_fine'] = sweep('stigX', fine)
            out['stigY_fine'] = sweep('stigY', fine)
        out['moved'] = any(not r.get('flat') for r in out.values() if isinstance(r, dict))
        out['stig'] = [sc.cur.get('stigX'), sc.cur.get('stigY')]
        log(f"  coarse stig sweep: stig {out['stig']}")
        return out

    def measure_band(self, band, pixel, min_pitch_px=12.0, tries=3):
        """Re-measure the target band's wires at the scan pixel on the band itself (the window frame / 100x values
        can be aliased: live, M3 looked ~1-1.5 um pitch while the 100x sandbox estimate was 9.5 um). Zooms in while
        the pitch spans < ``min_pitch_px`` (or no wires resolve); updates band pitch_m / width_m / gap_m / slope.
        Returns the scan pixel to use."""
        sc, log = self.sc, self.log
        rec = []
        for _ in range(tries):
            mag = mag_for_pixel(sc, pixel)
            al = self.model['along_stage']
            c = list(band['centre'])
            c[1 if self.model['axis'] == 'x' else 0] = (al[0] + al[1]) / 2
            # slow frame when scan_frame_s is set: zooming in never raises the per-pixel snr, a longer dwell does
            mkw = slow_scan_kw(sc, self.slow_frame_s(min(self.scan_frame_s, 2.0))) if self.scan_frame_s else \
                self._ladder_kw(mag)
            sc.set(stageX=float(c[0]), stageY=float(c[1]), mag=mag, **mkw)
            img, ro = self.frame()
            pix = float(ro['pixel'])
            roi = roi_for_band(ro, band, self.Jn, img.shape, shrink_px=3)
            if roi[2] - roi[0] < 16 or roi[3] - roi[1] < 16:
                break
            slope, q = estimate_slope(img, roi, band['orient'])
            lay = wire_layout(WireFrame(img, roi, band['orient'], slope), pix)
            pitch_px = lay['pitch'] if lay and lay['pitch'] else None
            rec.append(dict(pixel=pix, pitch_px=pitch_px, width_px=lay and lay['width'], snr=lay and lay['snr']))
            log(f"  {band.get('layer')} at {pix * 1e9:.0f} nm/px: " + (f"pitch {pitch_px:.1f} px = "
                f"{lay['pitch_m'] * 1e6:.2f} um, width {lay['width_m'] * 1e6:.2f} um, snr {lay['snr']:.1f}"
                if pitch_px else 'wires not resolved'))
            if pitch_px and pitch_px >= min_pitch_px and (lay['snr'] > 1.0 or self.scan_frame_s):
                band.update(pitch_m=lay['pitch_m'], width_m=lay['width_m'], gap_m=lay['gap_m'], slope=slope)
                pixel = min(pixel, self.scan_pixel(band))
                break
            new = pix * (pitch_px / (1.5 * min_pitch_px) if pitch_px and pitch_px > 4 else 0.5)
            pixel = max(self.scan_pixel_range[0], min(new, 0.7 * pix))
            if pixel >= pix * 0.99:
                break
        self.S.setdefault('band_measure', []).append(dict(layer=band.get('layer'), trials=rec,
                                                          pitch_m=band.get('pitch_m'), width_m=band.get('width_m')))
        return float(pixel)

    def scan(self):
        sc, log = self.sc, self.log
        b = self.target_band()
        bi = self.model['layers'][self.layer]
        pixel = self.measure_band(b, self.scan_pixel(b))
        self.column_tune(bi, pixel)
        mag = mag_for_pixel(sc, pixel)
        pos = self.scan_positions(b, pixel)
        log(f'scan {self.layer}: {len(pos)} frame(s) at {mag:.0f}x (pixel {pixel * 1e9:.0f} nm), '
            f"wires {b['orient']}, pitch {(b.get('pitch_m') or 0) * 1e6:.2f} um")
        allc = []
        for n, (x, y) in enumerate(pos):
            self.guard()
            kw = self.scan_frame_kw(mag)
            sc.set(stageX=float(x), stageY=float(y), mag=mag, **kw)
            t_f = time.time()
            was_back = self.slow_backoff
            img, ro = self.frame()
            if ro.get('charging') and self.slow_backoff and not was_back:      # re-shoot ONCE after the back-off
                kw = self.scan_frame_kw(mag)
                sc.set(**kw)
                img, ro = self.frame()
            t_f = time.time() - t_f
            dw = float(ro.get('dwell') or sc.cur.get('dwell') or kw.get('dwell') or 0)
            ft = float(ro.get('frameTime') or 0)
            log(f"  scan frame {n + 1}: dwell {dw * 1e6:.2f} us, res {sc.cur.get('res') or kw.get('res')}, "
                f"frame time {ft:.2f} s, wall {t_f:.1f} s, charging {bool(ro.get('charging'))}")
            roi = roi_for_band(ro, b, self.Jn, img.shape, shrink_px=2)
            cands, wf, lay = detect_in_roi(img, roi, b['orient'], float(ro['pixel']), self.detector)
            for c in cands:
                c['sx'], c['sy'] = HC.stage_of_pixel(ro, (c['u'], c['v']), self.Jn, img.shape)
                c['frame'] = n
                c['pixel'] = float(ro['pixel'])
            good = [c for c in cands if c.get('ok')]
            log(f"  scan {n + 1}/{len(pos)} at ({x * 1e6:.1f}, {y * 1e6:.1f}) um: "
                + (f"{len(lay['wires'])} wires, pitch {lay['pitch'] or 0:.1f} px, snr {lay['snr']:.1f}; " if lay else
                   'no wire layout; ') + f'{len(cands)} candidate(s), {len(good)} passing'
                + ''.join(f"\n      cand ({c['sx'] * 1e6:.2f}, {c['sy'] * 1e6:.2f}) um score {c['score']:.1f} "
                          f"ok {c.get('ok')} {c.get('why', '')}" for c in sorted(cands, key=lambda c: -c['score'])[:4]))
            self.snap(f'scan_{n}', img, marks=[(c['u'], c['v'], 15) for c in cands[:6]])
            allc.extend(cands)
        merged = []
        for c in sorted(allc, key=lambda c: (not c.get('ok'), -c['score'])):
            if any(math.hypot(c['sx'] - m['sx'], c['sy'] - m['sy']) < 2e-6 for m in merged):
                continue
            merged.append(c)
        self.S['scan'] = dict(pixel=pixel, positions=pos, candidates=merged[:12])
        self.phase('scan')
        return merged

    # -- 5. zoom ladder + final
    def make_detect(self, band):
        """detect_fn(img, ro, prior_uv) -> (u, v, size_px) for goto_and_zoom / final_lock: task detector in the band
        ROI around the prior; nearest passing candidate (else nearest candidate) within the search radius."""
        def det(img, ro, prior):
            pix = float(ro['pixel'])
            h, w = img.shape
            pitch_px = (band.get('pitch_m') or 5e-6) / pix
            R = min(max(4 * pitch_px, 0.22 * min(h, w), 60), 0.5 * max(h, w))
            lo, hi = band_pixels(ro, band, self.Jn, img.shape)
            if band['axis'] == 'x':
                roi = (max(lo + 2, prior[0] - R), max(0, prior[1] - R), min(hi - 2, prior[0] + R), min(h, prior[1] + R))
            else:
                roi = (max(0, prior[0] - R), max(lo + 2, prior[1] - R), min(w, prior[0] + R), min(hi - 2, prior[1] + R))
            if roi[2] - roi[0] < 16 or roi[3] - roi[1] < 16:
                return None
            cands, wf, lay = detect_in_roi(img, roi, band['orient'], pix, self.detector)
            srch = max(2.5 * pitch_px, 0.2 * R, 12)
            near = [c for c in cands if math.hypot(c['u'] - prior[0], c['v'] - prior[1]) <= srch]
            pool = [c for c in near if c.get('ok')] or near
            if not pool:
                return None
            c = min(pool, key=lambda c: math.hypot(c['u'] - prior[0], c['v'] - prior[1]) / (1 + 0.05 * c['score']))
            c['pixel'] = pix
            self.state['last_det'] = dict(c, layout=dict(pitch=lay['pitch'], width=lay['width'], snr=lay['snr'],
                                                         slope=lay['slope']))
            self.state['last_wf'] = dict(roi=wf.roi, slope=wf.slope)
            return (c['u'], c['v'], c['size_px'])
        return det

    def final_pixel(self, cand):
        pix = cand['size_px'] * cand['pixel'] / self.final_px
        return float(min(max(pix, self.final_pixel_min), self.final_pixel_max))

    def _band_roi(self, ro, band, shape):
        h, w = shape
        lo, hi = band_pixels(ro, band, self.Jn, shape)
        if band['axis'] == 'x':
            return (max(0, lo + 2), 0, min(w, hi - 2), h)
        return (0, max(0, lo + 2), w, min(h, hi - 2))

    def refocus_fn(self, band):
        def f(scope, img, ro, d):
            slope = (self.state.get('last_wf') or {}).get('slope', band['slope'])
            m = wire_metric([(self._band_roi(ro, band, img.shape), band['orient'], slope)])
            r = capped_bracket(scope, 'focus', m, focus_step(ro, 0.4), n_each_side=2, max_frames=6, log=self.log,
                               first_kw=self.focus_kw(float(ro['mag'])), after_kw=self._ladder_kw(float(ro['mag'])))
            self.S.setdefault('ladder_focus', []).append(dict(mag=float(ro['mag']), best=r['best'],
                                                               status=r['status'], curve=r['curve']))
            return None
        return f

    def verify(self, cand):
        sc = self.sc
        band = self.target_band()
        pf = self.final_pixel(cand)
        detect = self.make_detect(band)
        z = HC.goto_and_zoom(sc, (cand['sx'], cand['sy']), pf * self.final_px, self.final_px, detect, log=self.log,
                             Jn=self.Jn, max_ratio=2.5, tol_px=4.0, max_centre=2, scan_fn=self._ladder_kw,
                             refocus_fn=self.refocus_fn(band), refocus_ratio=2.2, replan=False)
        self.S.setdefault('ladders', []).append({k: v for k, v in z.items() if k not in ('img', 'ro')})
        return z, detect

    def _ladder_kw(self, mag):
        ro = getattr(self.sc, 'last_ro', None) or {}
        if ro.get('charging') and self.detect_dose > HC.SAFE_DOSE:
            self.detect_dose = HC.SAFE_DOSE
            self.log.warn('  charging in the zoom ladder: detection dose -> SAFE_DOSE (one step back)')
        if self.ladder_frame_s:
            # by FRAME TIME: the dose cap gave ~0.1-0.35 s frames at high mag and the candidate could be lost
            return slow_scan_kw(self.sc, self.hi_frame_s(self.ladder_frame_s))
        # ladder steps only track the known candidate: medium 0.5-1 s frames; the slow confirm frame comes after the
        # final focus (detect_kw) and the photo
        return scan_kw(self.sc, mag, dose=self.detect_dose, max_frame_s=1.0, min_frame_s=MIN_FRAME_S)

    def final_focus(self, band):
        sc, log = self.sc, self.log
        img, ro = self.frame()
        slope = (self.state.get('last_wf') or {}).get('slope', band['slope'])
        metric_w = wire_metric([(self._band_roi(ro, band, img.shape), band['orient'], slope)])
        d = self.state.get('last_det') or {}
        if d:
            # the defect ends / particle outline add edges of the other direction
            s = max(12.0, 1.5 * float(d.get('extent_px') or d.get('size_px') or 12))
            m2 = HC.make_metric('gradient', roi=(d['u'] - s, d['v'] - s, d['u'] + s, d['v'] + s), smooth=1)
            ref_w, ref_2 = metric_w(img) + 1e-12, (m2(img) or 0.0) + 1e-12

            def metric(im, r=None):
                return metric_w(im) / ref_w + 0.5 * (m2(im) or 0.0) / ref_2
        else:
            metric = metric_w
        st = focus_step(ro, 0.4)
        # ONE focus bracket (<= 9 frames) + ONE stig pass (<= 5 per axis, only if focus peaked): <= 19 frames total
        fb = capped_bracket(sc, 'focus', metric, st, n_each_side=3, max_frames=9, log=log,
                            first_kw=self.focus_kw(float(ro['mag'])))
        self.S['final_focus'] = fb
        if not getattr(self.args, 'no_stig', False) and not fb.get('kept'):
            sstep = self.final_stig_step or float(getattr(self.args, 'stig_step', 0.02)) / 2
            ne = 1 if self.final_stig_step else 2          # stig already set coarse at the scan mag: a small check
            sx = capped_bracket(sc, 'stigX', metric, sstep, n_each_side=ne, max_frames=5, log=log)
            sy = capped_bracket(sc, 'stigY', metric, sstep, n_each_side=ne, max_frames=5, log=log)
            self.S['final_stig'] = dict(passes=[p for p in (sx, sy) if p])
        sc.set(**self.confirm_kw(float(ro['mag'])))        # back to a slow frame for the lock / checks
        return fb

    def finish(self, cand):
        """Zoom, focus, lock, photo, checks. Returns dict(ok, answer, checks, ...)."""
        sc, log = self.sc, self.log
        band = self.target_band()
        z, detect = self.verify(cand)
        if not z['found']:
            return dict(ok=False, reason='lost during the zoom ladder')
        self.phase('zoom')
        fb = self.final_focus(band)
        self.phase('final focus')

        def uv_fn(im, r):
            return detect(im, r, HC.image_centre(im.shape))
        lock = HC.final_lock(sc, uv_fn, log=log, Jn=self.Jn, n_measure=2, tol_px=2.0, max_moves=1)
        if lock is None:
            return dict(ok=False, reason='target lost at the final lock')
        self.S['lock'] = {k: v for k, v in lock.items() if k not in ('img', 'ro')}
        ph = HC.photo(sc, self.sess, log)
        img, ro = ph if ph is not None else (lock['img'], lock['ro'])
        det = uv_fn(img, ro)
        last = dict(self.state.get('last_det') or {}) if det is not None else {}
        checks = self.final_checks(img, ro, det, last, lock, fb)
        ok = all(checks.values())
        for k, v in checks.items():
            log(f"  check {k:<28} {'ok' if v else 'FAIL'}")
        self.snap('final', img, force=True, marks=[(last['u'], last['v'], 20)] if last else (),
                  caption=f"{self.layer} {'ok' if ok else 'checks failed'}")
        ans = (lock['x'], lock['y'])
        if det is not None:
            a2 = HC.stage_of_pixel(ro, det[:2], self.Jn, img.shape)
            if math.hypot(a2[0] - ans[0], a2[1] - ans[1]) < 0.3e-6:
                ans = ((ans[0] + a2[0]) / 2, (ans[1] + a2[1]) / 2)
        res = dict(ok=ok, answer=(float(ans[0]), float(ans[1])), checks=checks, detection=last,
                   photo=ph is not None, mag=float(ro['mag']), pixel=float(ro['pixel']))
        self.S['final'] = res
        log(f"answer estimate: x = {ans[0]:.4e} m, y = {ans[1]:.4e} m  ({ans[0] * 1e6:+.3f}, {ans[1] * 1e6:+.3f}) um")
        return res

    def final_checks(self, img, ro, det, last, lock, fb):
        h, w = img.shape
        size = float(last.get('size_px') or 0)
        ext = float(last.get('extent_px') or size)
        in_view = det is not None and abs(det[0] - (w - 1) / 2) + ext / 2 < w / 2 - 8 and \
            abs(det[1] - (h - 1) / 2) + ext / 2 < h / 2 - 8
        return {
            'detected_on_final_frame': det is not None,
            'defect_checks_pass': bool(last.get('ok')),
            'in_view': bool(in_view),
            'size>=15px': size >= 15.0,
            'focus_bracket_peaked': fb.get('status') in ('fit', 'argmax', 'ok'),
            'lock_spread<=0.25um': (lock.get('spread_m') or 0.0) <= 0.25e-6,
            'not_charging': not bool(ro.get('charging')),
            'no_alarm': not bool(getattr(self.sc, 'alarm', False)),
        }

    # -- top level
    def run(self, submit=False):
        log = self.log
        try:
            self.setup()
            self.survey_window()
            self.window_model()
            cands = self.scan()
            good = [c for c in cands if c.get('ok')]
            if not good:
                log('no passing candidate in the scan' + (f'; best rejected: {cands[0].get("why")}' if cands else ''))
                self.S['result'] = 'no candidate'
                return None
            if len(good) > 1 and good[1]['score'] > 0.7 * good[0]['score']:
                log.warn(f'{len(good)} passing candidates with similar scores: verifying the best first')
            res = None
            for c in good[:3]:
                self.guard()
                log(f"verify candidate ({c['sx'] * 1e6:.2f}, {c['sy'] * 1e6:.2f}) um score {c['score']:.1f}")
                res = self.finish(c)
                if res.get('ok'):
                    break
                log(f"  candidate failed: {res.get('reason') or [k for k, v in res.get('checks', {}).items() if not v]}")
            if res is None or not res.get('ok'):
                self.S['result'] = 'checks failed'
                return res
            if submit:
                r = self.sess.submit(x=float(res['answer'][0]), y=float(res['answer'][1]))
                log(f'PRACTICE answer sent -> {r}')
                self.S['verdict'] = r
                res['verdict'] = r
            else:
                log('locate + verify only (no answer sent; use --submit-practice to answer)')
            self.S['result'] = 'answered' if submit else 'located'
            return res
        except HC.Stop as e:
            log(f'STOP: {e}')
            self.S['result'] = f'stopped: {e}'
            return None
        finally:
            try:
                self.S['run_state'] = self.sess.state().get('run')
            except Exception:                           # noqa: BLE001
                pass
            log.save(writes=self.sess.writes, frames=self.sc.frames)


# ---- script entry helpers ----------------------------------------------------------------------------------------

_PURGE = ('hunt_common', 'asic_nav', 'hunt_particle_find', 'proposals', 'scan_detect', 'focus', 'mapping_zoom',
          'zoom_final', 'align_column', 'rank_real', 'dark_fake', 'focus_edge', 'fine_focus')


def purge_modules():
    """Drop cached helper modules so %run in a long-lived Spyder console uses the files on disk."""
    for name in list(sys.modules):
        if name.split('.')[0] in _PURGE:
            sys.modules.pop(name, None)


def add_common_args(ap):
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox session with the asic specimen (no answer)')
    ap.add_argument('--debug-frames', action='store_true', help='save PNGs of the survey / scan / ladder frames')
    ap.add_argument('--detector', choices=('bse', 'etd', 'keep'), default='bse')
    ap.add_argument('--layer-order', choices=('auto', 'lo', 'hi'), default='auto',
                    help='which end of the window holds M4 (auto: featureless band, then finest pitch = M1)')
    ap.add_argument('--no-stig', action='store_true', help='skip the stigmator brackets')
    ap.add_argument('--final-stig', action='store_true', help='also bracket the stigmator at the final mag')
    ap.add_argument('--stig-step', type=float, default=0.03)
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    return ap


def run_main(practice_id, task_dir, hunt_cls, argv=None, client=None, description='', root=None, echo=print):
    """Shared main(): practice (default: locate + verify, no answer), --submit-practice, or --sandbox.
    ``client``: an existing client (offline tests pass a fake); ``root``: log folder root (default hunt_runs/)."""
    import argparse
    args = add_common_args(argparse.ArgumentParser(description=description)).parse_args(argv)
    HC.check_practice_id(practice_id)
    log = HC.RunLog(task_dir, root=root, echo=echo)
    log.summary.update(practice_id=practice_id, args=vars(args))
    own = client is None
    c = client or HC.client_from_env()
    try:
        if args.sandbox:
            sess = HC.open_sandbox(c, practice_id, log=log, seed=args.seed)
        else:
            sess = HC.open_practice(c, practice_id, log=log, allow_submit=args.submit_practice, max_submits=1)
        if sess is None:
            log.save(result='not started')
            return None
        hunt = hunt_cls(sess, HC.Scope(sess, log), log, args, practice_id)
        res = hunt.run(submit=bool(args.submit_practice) and not args.sandbox)
        log(f'summary: {log.dir}')
        return res
    except HC.SafetyError as e:
        log(f'SAFETY STOP: {e}')
        log.save(result=f'safety stop: {e}')
        return None
    finally:
        if own:
            try:
                c.close()
            except Exception:                           # noqa: BLE001
                pass
