#!/usr/bin/env python
# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver: Microscopy Hackathon 3, Challenge 3.2 "SEM Defect Hunt", Problem 1 (find the particle).

Finds the centre of the large loose particle and reports the stage X/Y [m] that centres it. It only works on
the practice challenge ``try-hunt-particle-find``. The scored challenge ``hunt-particle-find`` is refused: the
script has no option and no argument that can name another challenge, and it checks with the server that the
session it writes to belongs to the practice challenge (or is an unscored sandbox).

Default: locate and verify the particle, write an annotated image and a JSON summary, and DO NOT answer.
``--submit-practice`` sends one practice answer, and only when every final check passes.

Pipeline (no automatic procedures; they are locked in a challenge):
  1. Read the state, schema and budget. Coarse focus: sweep ``focus`` around the stage working distance at the
     survey magnification and score the sharpness on the most feature-rich part of the field.
  2. Measure the pixel -> stage mapping with two known stage moves (phase correlation). This covers stage
     rotation, tilt and scan rotation; the documented mapping (``dStage = -offset * pixel``) is only a fallback.
  3. Survey overlapping frames over the stage range. Detect bright AND dark compact blobs and rank them by
     physical size, compactness, contrast and isolation from patterned (repeated) structures.
  4. Revisit the best candidates at higher magnification. On the chosen particle re-measure the mapping from
     the particle's own centroid shift, then zoom in steps, re-detecting and re-centring after each move and
     checking that every move reduces the offset.
  5. Final focus + stig on the particle, no column prior: fine_focus.py (accepted on 'ok' and |focus - wd| <=
     130 um), else focus bracket -> stigX/stigY brackets (+-1.2 reach) -> focus check, one >= 0.45 s frame per
     point (iso_metric). Final lock, slow photo, checks (size >= 15 px, in view, centred), answer.
  6. Save ``hunt_runs/<run>_final.png``, ``<run>_survey.png``, ``<run>_summary.json``; print the verdict, answer,
     server actions and checks. These outputs are written after the answer is sent.
     ``--debug-frames`` additionally saves every frame / sweep / survey overlay to ``hunt_runs/latest_frames``, a
     contact sheet and the raw ``latest_survey.npz`` / ``latest_zoom.npz`` (client CPU time: off by default).

Functions in the "image processing", "focus" and "navigation" sections are reusable for Problem 2 (diameter).

Run (Spyder, with SEMTWIN_URL and SEMTWIN_KEY in the console environment)::

    %run hunt_particle_find.py --inspect            # read-only: status, budget, brief, rules
    %run hunt_particle_find.py                      # practice run, locate + verify, no answer
    %run hunt_particle_find.py --submit-practice    # practice run with one practice answer
    %run hunt_particle_find.py --sandbox            # unscored sandbox, no answer (when practice is used up)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time

import numpy as np

# ---- safety: the only challenge this file can touch ---------------------------------------------------------------
PRACTICE_ID = 'try-hunt-particle-find'
FORBIDDEN_IDS = frozenset({'hunt-particle-find'})          # the scored task: never started, never written to
assert PRACTICE_ID not in FORBIDDEN_IDS

PRACTICE_BUDGET = {'time': 1200.0, 'actions': 420, 'answers': 3}
REAL_BUDGET = {'time': 600.0, 'actions': 150, 'answers': 1}
REFOCUS_RATIO = 5.0         # refocus during the zoom once the magnification grew this much since the last focus
TOLERANCE = 2e-6            # [m] answer tolerance of the task
MIN_SIZE_PX = 15            # particle must be at least this many pixels across at submission
FOCUS_SANE = 130e-6          # [m] generic sanity check, NOT a start prior: a fine_focus 'ok' further than this
                             # from the stage wd is re-checked with brackets (live rejects: wd -144 / -232 um)
FINAL_PX = 40            # particle size at the answer [px of 1024]; >= 15 required. 250 px (6000x) charged it
MAX_SURVEY_PIXEL = 1.5e-6  # [m] survey pixel limit: a 10 um particle is then >= 6 px across
FULL = 65535.0
# Status values for which starting/resuming the practice run is a plain start (anything else: stop and report).
FRESH_STATUSES = {None, '', 'new', 'open', 'available', 'ready', 'not-started', 'not_started', 'todo', 'unplayed',
                  'idle', 'started', 'running', 'in-progress', 'in_progress', 'playing'}


class SafetyError(RuntimeError):
    """Raised when an operation could touch anything but the practice challenge or a sandbox."""


def _cid(ch):
    """Challenge id of a session's ``challenge`` field (dict, id string or None)."""
    if isinstance(ch, dict):
        return ch.get('id')
    return ch


class PracticeOnlySession:
    """Wraps a semtwin Session; every instrument write is refused until the session is verified with the server.

    mode 'practice': the session must belong to PRACTICE_ID (checked on the session object AND in the server's
    list of this operator's sessions). mode 'sandbox': it must be an unscored session (challenge None).
    ``submit`` additionally needs ``allow_submit`` and a fresh verification, and is refused in a sandbox.
    """

    def __init__(self, client, session, mode, allow_submit=False):
        if mode not in ('practice', 'sandbox'):
            raise SafetyError(f'unknown mode {mode!r}')
        self._c, self._s, self.mode, self.allow_submit = client, session, mode, allow_submit
        self._verified = False
        self.writes = 0
        self.id = session.id
        self.clock = getattr(session, 'clock', {'mode': 'simulated'})

    def verify(self):
        own = _cid(self._s.challenge)
        listed, found = None, False
        for e in self._c.sessions():
            if e.id == self._s.id:
                found, listed = True, _cid(e.challenge)
        bad = {own, listed} & FORBIDDEN_IDS
        if bad:
            raise SafetyError(f'session {self._s.id} belongs to a scored challenge {bad}: refusing to touch it')
        if self.mode == 'practice':
            ok = found and own == PRACTICE_ID and listed == PRACTICE_ID
        else:
            ok = found and own is None and listed is None
        if not ok:
            raise SafetyError(f'session {self._s.id} could not be verified as {self.mode} '
                              f'(session says {own!r}, server lists {listed!r}, found={found})')
        self._verified = True
        return True

    def _check(self):
        if not self._verified:
            raise SafetyError('session not verified: no instrument writes allowed')

    # read-only calls
    def schema(self):
        return self._s.schema()

    def get(self):
        return self._s.get()

    def readouts(self):
        return self._s.readouts()

    def state(self):
        return self._s.state()

    def image(self):
        return self._s.image()

    # writes
    def set(self, **values):
        self._check()
        self.writes += 1
        return self._s.set(**values)

    def act(self, name):
        self._check()
        if name.lower().startswith('auto'):
            raise SafetyError(f'automatic procedure {name!r} not used by this solver')
        self.writes += 1
        return self._s.act(name)

    def wait(self, seconds):
        self._check()
        self.writes += 1
        return self._s.wait(seconds)

    def submit(self, **answer):
        if self.mode != 'practice' or not self.allow_submit:
            raise SafetyError('answers are only sent in practice mode with --submit-practice')
        self.verify()                      # re-check right before the answer
        self.writes += 1
        return self._s.submit(**answer)


# ---- image processing (numpy only, reusable) ----------------------------------------------------------------------

def box_blur(a, rx, ry=None):
    """Mean over a (2rx+1) x (2ry+1) window, edge padded."""
    ry = rx if ry is None else ry
    if rx <= 0 and ry <= 0:
        return np.asarray(a, np.float64)
    kx, ky = 2 * rx + 1, 2 * ry + 1
    p = np.pad(np.asarray(a, np.float64), ((ry, ry), (rx, rx)), mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[ky:, kx:] - c[:-ky, kx:] - c[ky:, :-kx] + c[:-ky, :-kx]) / (kx * ky)


def _interp_rows(small, centres, n):
    """Linear interpolation along axis 0 of ``small`` (values at ``centres``) to ``n`` rows."""
    if len(centres) == 1:
        return np.repeat(small, n, axis=0)
    y = np.arange(n, dtype=float)
    i = np.clip(np.searchsorted(centres, y) - 1, 0, len(centres) - 2)
    t = np.clip((y - centres[i]) / (centres[i + 1] - centres[i]), 0.0, 1.0)[:, None]
    return small[i] * (1 - t) + small[i + 1] * t


def block_background(g, block):
    """Robust smooth background: median of ``block`` x ``block`` tiles, bilinearly interpolated.

    Objects smaller than about half a tile do not bias it. With a tile larger than half the frame the
    background is the global median.
    """
    h, w = g.shape
    block = int(max(4, block))
    if 2 * block > min(h, w):
        return np.full(g.shape, float(np.median(g)))
    ny, nx = -(-h // block), -(-w // block)
    p = np.pad(g, ((0, ny * block - h), (0, nx * block - w)), mode='reflect')
    med = np.median(p.reshape(ny, block, nx, block).transpose(0, 2, 1, 3).reshape(ny, nx, -1), axis=2)
    yc = (np.arange(ny) + 0.5) * block - 0.5
    xc = (np.arange(nx) + 0.5) * block - 0.5
    rows = _interp_rows(med, yc, h)                       # (h, nx)
    return _interp_rows(rows.T, xc, w).T                  # (h, w)


def vmed3(a):
    """Vertical 3-pixel median: removes 1-row horizontal scan streaks, keeps anything >= 2 rows tall."""
    a = np.asarray(a, np.float64)
    p = np.pad(a, ((1, 1), (0, 0)), mode='edge')
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def iso_metric(roi=None, step=1, top=0.10, smooth=2):
    """Focus / stig metric (as hunt_gap_particle.iso_metric): geometric mean of the x and y gradient energies of the
    strongest ``top`` fraction of gradients of a 5x5-smoothed crop, / mean^2. Sharp in BOTH directions is rewarded,
    so the stig search cannot trade one line focus for the other. Native grid sampled (``step``)."""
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
        k = max(8, int(top * gx.size))
        ex = float(np.mean(np.partition(gx, -k)[-k:]))
        ey = float(np.mean(np.partition(gy, -k)[-k:]))
        return math.sqrt(max(ex, 0.0) * max(ey, 0.0)) / (float(np.mean(a)) ** 2 + 1e-9)
    return m


def noise_sigma(img):
    """Pixel noise from adjacent-pixel differences (robust to edges)."""
    a = np.asarray(img, np.float64)
    d = np.abs(np.diff(a, axis=1)).ravel()
    return max(1.4826 * float(np.median(d)) / math.sqrt(2.0), 1e-6)


def label(mask):
    """4-connected components of a boolean mask (run-length labelling with union-find).

    Returns:
        tuple: (labels int32 array, 0 = background, 1..n), n.
    """
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    d = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    n = len(rs)
    labels = np.zeros((h, w), np.int32)
    if n == 0:
        return labels, 0
    row_start = np.searchsorted(rs, np.arange(h + 1))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    csl, cel = cs.tolist(), ce.tolist()
    rsl = row_start.tolist()
    for r in range(1, h):
        a0, a1, b1 = rsl[r - 1], rsl[r], rsl[r + 1]
        i, j = a0, a1
        while i < a1 and j < b1:
            if csl[i] < cel[j] and csl[j] < cel[i]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if cel[i] < cel[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    lab = lab.astype(np.int32) + 1
    lengths = ce - cs
    starts = rs * w + cs
    total = int(lengths.sum())
    offs = np.repeat(np.cumsum(lengths) - lengths, lengths)
    pos = np.arange(total) - offs + np.repeat(starts, lengths)
    labels.ravel()[pos] = np.repeat(lab, lengths)
    return labels, int(lab.max())


def fill_holes(mask):
    """Fill background regions that do not touch the border."""
    lab, n = label(~mask)
    if n == 0:
        return mask.copy()
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    keep = np.isin(lab, border[border > 0], invert=True) & (lab > 0)
    return mask | keep


def region_stats(labels, n, values=None):
    """Per-component area, centroid, bbox, second moments (and peak/sum of ``values``). Index 0 = background."""
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    m = n + 1
    area = np.bincount(lab, minlength=m).astype(float)
    a = np.maximum(area, 1)
    sx = np.bincount(lab, xs, m) / a
    sy = np.bincount(lab, ys, m) / a
    vxx = np.bincount(lab, xs.astype(float) ** 2, m) / a - sx ** 2
    vyy = np.bincount(lab, ys.astype(float) ** 2, m) / a - sy ** 2
    vxy = np.bincount(lab, xs.astype(float) * ys, m) / a - sx * sy
    x0 = np.full(m, 1 << 30)
    y0 = np.full(m, 1 << 30)
    x1 = np.full(m, -1)
    y1 = np.full(m, -1)
    np.minimum.at(x0, lab, xs)
    np.minimum.at(y0, lab, ys)
    np.maximum.at(x1, lab, xs)
    np.maximum.at(y1, lab, ys)
    out = dict(area=area, cx=sx, cy=sy, vxx=vxx, vyy=vyy, vxy=vxy, x0=x0, y0=y0, x1=x1, y1=y1)
    if values is not None:
        v = values[ys, xs]
        peak = np.full(m, -np.inf)
        np.maximum.at(peak, lab, v)
        out['peak'] = peak
        out['mean'] = np.bincount(lab, v, m) / a
        out['_pix'] = (ys, xs, lab, v)
    return out


def detect_blobs(img, pixel, *, block=32, blur=1, k=8.0, min_diam_px=4.0, max_diam_px=None,
                 polarities=('bright', 'dark'), border=3):
    """Compact blobs (particles) of a frame, bright and dark, with ranking features.

    The residual from a robust tile-median background is divided by the pixel noise; pixels beyond ``k`` noise
    sigmas form components. Each component gets: half-maximum equivalent diameter, fill of its bounding box,
    aspect ratio (second moments), peak contrast, how busy its surroundings are (annulus fraction of other
    significant pixels) and the number of similar-sized neighbours (repeated, patterned structures).

    Returns:
        list[dict]: candidates sorted by ``score`` (highest first). Keys: u, v [px], diam_px, diam_m, area_px,
        fill, aspect, peak_z, polarity, border, ann_frac, n_similar, score.
    """
    h, w = img.shape
    g = box_blur(img, blur)
    bg = block_background(g, block)
    res = g - bg
    sig = noise_sigma(img) / (2 * blur + 1) if blur else noise_sigma(img)
    z = res / max(sig, 1e-6)
    sig_mask = np.abs(z) > k
    max_diam_px = max_diam_px or 0.45 * min(h, w)
    out = []
    comps_all = []
    for pol in polarities:
        sgn = 1.0 if pol == 'bright' else -1.0
        mask = sgn * z > k
        lab, n = label(mask)
        if n == 0:
            continue
        st = region_stats(lab, n, sgn * z)
        ys, xs, lab_p, v = st['_pix']
        half = v >= 0.5 * st['peak'][lab_p]
        area_half = np.bincount(lab_p[half], minlength=n + 1).astype(float)
        for i in range(1, n + 1):
            A = st['area'][i]
            if A < 4:
                continue
            comps_all.append((st['cx'][i], st['cy'][i], A))
            d_half = 2 * math.sqrt(area_half[i] / math.pi)
            d_full = 2 * math.sqrt(A / math.pi)
            if d_full < min_diam_px or d_full > max_diam_px:
                continue
            bw, bh = st['x1'][i] - st['x0'][i] + 1, st['y1'][i] - st['y0'][i] + 1
            fill = A / (bw * bh)
            tr, det = st['vxx'][i] + st['vyy'][i], st['vxx'][i] * st['vyy'][i] - st['vxy'][i] ** 2
            disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
            l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-9)
            aspect = math.sqrt(l1 / l2)
            if aspect > 3.0 or fill < 0.3:
                continue
            on_border = (st['x0'][i] < border or st['y0'][i] < border or st['x1'][i] >= w - border
                         or st['y1'][i] >= h - border)
            out.append(dict(u=float(st['cx'][i]), v=float(st['cy'][i]), area_px=float(A), diam_px=d_full,
                            diam_half_px=max(d_half, 1.0), diam_m=d_full * pixel, fill=float(fill),
                            aspect=float(aspect), peak_z=float(st['peak'][i]), polarity=pol,
                            border=bool(on_border), _label=i, _lab=lab))
    if not out:
        return []
    allc = np.array(comps_all) if comps_all else np.zeros((0, 3))
    for c in out:
        r = c['diam_px'] / 2
        r_in, r_out = 1.3 * r + 2, max(2.5 * r + 4, r + 8)
        x0, x1 = int(max(0, c['u'] - r_out)), int(min(w, c['u'] + r_out + 1))
        y0, y1 = int(max(0, c['v'] - r_out)), int(min(h, c['v'] + r_out + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - c['u'], yy - c['v'])
        ring = (rr >= r_in) & (rr <= r_out)
        own = c['_lab'][y0:y1, x0:x1] == c['_label']
        c['ann_frac'] = float((sig_mask[y0:y1, x0:x1] & ring & ~own).sum() / max(ring.sum(), 1))
        if len(allc):
            dist = np.hypot(allc[:, 0] - c['u'], allc[:, 1] - c['v'])
            ratio = allc[:, 2] / c['area_px']
            near = (dist > 0.5) & (dist < max(8 * r, 25)) & (ratio > 0.4) & (ratio < 2.5)
            c['n_similar'] = int(near.sum())
        else:
            c['n_similar'] = 0
        area_um2 = math.pi * (c['diam_half_px'] * pixel * 1e6 / 2) ** 2
        s_size = math.log1p(area_um2)
        s_con = math.log1p(min(c['peak_z'], 300.0))
        s_shape = min(max((c['fill'] - 0.40) / 0.35, 0.0), 1.0) * math.exp(-max(0.0, c['aspect'] - 1.4) * 2)
        s_iso = (1 - c['ann_frac']) ** 2 / (1 + max(0, c['n_similar'] - 1))
        prior = 1.0 if c['polarity'] == 'bright' else 0.85
        c['score'] = s_size * s_con * s_shape * s_iso * prior * (0.3 if c['border'] else 1.0)
        del c['_label'], c['_lab']
    out.sort(key=lambda c: -c['score'])
    return out


def measure_particle(img, pixel, expect_diam_m=None, expect_uv=None, polarity=None, search_px=None, k=6.0):
    """Find and measure the particle near ``expect_uv`` (default: frame centre).

    Returns:
        dict | None: u, v, dx, dy (offset from the frame centre [px]), diam_px, diam_m, edge_px (25-75 % edge
        width), sharp (sqrt(A75/A25)), polarity, border, fill, aspect, peak_z, score; None if nothing matches.
    """
    h, w = img.shape
    cxf, cyf = (w - 1) / 2, (h - 1) / 2
    eu, ev = expect_uv if expect_uv is not None else (cxf, cyf)
    exp_px = (expect_diam_m / pixel) if expect_diam_m else None
    block = int(min(max(2.5 * exp_px, 32), 1024)) if exp_px else 64
    pols = (polarity,) if polarity else ('bright', 'dark')
    cands = detect_blobs(img, pixel, block=block, blur=1, k=k, min_diam_px=4.0,
                         max_diam_px=0.9 * min(h, w), polarities=pols, border=2)
    if not cands:
        return None
    search_px = search_px or 0.35 * min(h, w)

    def cost(c):
        dist = math.hypot(c['u'] - eu, c['v'] - ev) / search_px
        size = abs(math.log(c['diam_px'] / exp_px)) if exp_px else 0.0
        return dist + 0.7 * size - 0.05 * math.log1p(c['score'])

    good = [c for c in cands if math.hypot(c['u'] - eu, c['v'] - ev) <= search_px
            and (exp_px is None or 0.4 < c['diam_px'] / exp_px < 2.5)]
    if not good:
        return None
    c = min(good, key=cost)
    return refine_blob(img, c, pixel, block)


def refine_blob(img, c, pixel, block):
    """Multi-level segmentation of one blob: centroid at the half level, diameters at 25/50/75 % levels."""
    h, w = img.shape
    g = box_blur(img, 1)
    r = c['diam_px'] / 2
    pad = int(1.2 * r + 12)
    x0, x1 = int(max(0, c['u'] - r - pad)), int(min(w, c['u'] + r + pad + 1))
    y0, y1 = int(max(0, c['v'] - r - pad)), int(min(h, c['v'] + r + pad + 1))
    bg = block_background(g, block)[y0:y1, x0:x1]
    sgn = 1.0 if c['polarity'] == 'bright' else -1.0
    res = sgn * (g[y0:y1, x0:x1] - bg)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.hypot(xx - c['u'], yy - c['v']) <= max(r * 0.9, 2)
    peak = float(np.percentile(res[inside], 90)) if inside.any() else float(res.max())
    if peak <= 0:
        return None
    sy, sx = np.unravel_index(np.argmax(np.where(inside, res, -np.inf)), res.shape)
    masks = {}
    for frac in (0.25, 0.5, 0.75):
        lab, n = label(res >= frac * peak)
        li = lab[sy, sx]
        if li == 0:
            return None
        masks[frac] = fill_holes(lab == li)
    m = masks[0.5]
    ys, xs = np.nonzero(m)
    u, v = xs.mean() + x0, ys.mean() + y0
    d = {f: 2 * math.sqrt(masks[f].sum() / math.pi) for f in masks}
    touches = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()) and \
        (x0 == 0 or y0 == 0 or x1 == w or y1 == h)
    out = dict(c)
    out.update(u=float(u), v=float(v), dx=float(u - (w - 1) / 2), dy=float(v - (h - 1) / 2),
               diam_px=d[0.5], diam_m=d[0.5] * pixel, edge_px=(d[0.25] - d[0.75]) / 2,
               sharp=math.sqrt(masks[0.75].sum() / max(masks[0.25].sum(), 1)), border=touches,
               bbox=(int(xs.min() + x0), int(ys.min() + y0), int(xs.max() + x0), int(ys.max() + y0)))
    return out


def phase_correlation(a, b):
    """Shift (dx, dy) [px] of the content of ``b`` relative to ``a`` and a confidence (peak / mean of the rest).

    A feature at (x, y) in ``a`` appears at (x + dx, y + dy) in ``b``. Hann window, sub-pixel parabola peak.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-12
    c = np.fft.fftshift(np.fft.ifft2(r).real)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    hh, ww = c.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.0 if den >= 0 else 0.5 * (cm - cp) / den

    ddx = sub(c[iy, (ix - 1) % ww], c[iy, ix], c[iy, (ix + 1) % ww])
    ddy = sub(c[(iy - 1) % hh, ix], c[iy, ix], c[(iy + 1) % hh, ix])
    peak = c[iy, ix]
    rest = np.abs(c).mean()
    return ix - ww // 2 + ddx, iy - hh // 2 + ddy, float(peak / max(rest, 1e-12))


# ---- focus (reusable) ---------------------------------------------------------------------------------------------

def reduced_box(shape, rsize):
    """(x0, y0, x1, y1) of the centred reduced-area box, with a margin against its scan-edge rim."""
    h, w = shape
    bw, bh = w * rsize // 100, h * rsize // 100
    mx, my = max(4, bw // 10), max(4, bh // 10)
    return ((w - bw) // 2 + mx, (h - bh) // 2 + my, (w + bw) // 2 - mx, (h + bh) // 2 - my)


def sharpness(img, box=None, r=2, directional=False):
    """Normalised gradient energy of the lightly smoothed image inside ``box`` (x0, y0, x1, y1).

    With ``directional`` returns (total, ex, ey, ed1, ed2): energies of the x, y and the two diagonal gradients,
    which peak at different focus settings when the beam is astigmatic.
    """
    a = np.asarray(img, np.float64)
    if box is not None:
        x0, y0, x1, y1 = box
        a = a[y0:y1, x0:x1]
    a = box_blur(a, r)
    norm = (a.mean() + 0.05 * FULL) ** 2
    gx = a[1:-1, 2:] - a[1:-1, :-2]
    gy = a[2:, 1:-1] - a[:-2, 1:-1]
    ex, ey = float((gx ** 2).mean() / norm), float((gy ** 2).mean() / norm)
    if not directional:
        return ex + ey
    d1 = a[2:, 2:] - a[:-2, :-2]
    d2 = a[2:, :-2] - a[:-2, 2:]
    return ex + ey, ex, ey, float((d1 ** 2).mean() / norm / 2), float((d2 ** 2).mean() / norm / 2)


def feature_rich_box(img, size):
    """(x0, y0, x1, y1) of the ``size`` = (w, h) window with the most edge energy in both directions."""
    a = box_blur(img, 1)
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    bw, bh = size
    sc = np.minimum(box_blur(gx ** 2, bw // 2, bh // 2), box_blur(gy ** 2, bw // 2, bh // 2))
    h, w = a.shape
    sc[:bh // 2 + 4], sc[-bh // 2 - 4:], sc[:, :bw // 2 + 4], sc[:, -bw // 2 - 4:] = 0, 0, 0, 0
    v, u = np.unravel_index(np.argmax(sc), sc.shape)
    return (int(u - bw // 2), int(v - bh // 2), int(u + bw // 2), int(v + bh // 2)), float(sc[v, u])


def curve_peak(fs, q):
    """Focus of the maximum of a sharpness curve: duplicate-safe closed-form parabola vertex through the best sample
    and its neighbours (offsets from the best sample, so no ill-conditioned polyfit / RankWarning)."""
    fs, q = np.asarray(fs, float), np.asarray(q, float)
    o = np.argsort(fs)
    fs, q = fs[o], q[o]
    F, Q = [], []
    for f, v in zip(fs, q):                     # average repeated focus values
        if F and abs(f - F[-1][0] / F[-1][1]) <= 1e-9:
            F[-1] = (F[-1][0] + f, F[-1][1] + 1)
            Q[-1] += v
        else:
            F.append((f, 1))
            Q.append(v)
    n = np.array([c for _, c in F], float)
    fs = np.array([f for f, _ in F]) / n
    q = np.array(Q) / n
    i = int(np.argmax(q))
    if i == 0 or i == len(q) - 1:
        return float(fs[i]), 'edge'
    h0, h2 = fs[i - 1] - fs[i], fs[i + 1] - fs[i]
    y0, y1, y2 = q[i - 1], q[i], q[i + 1]
    det = h0 * h2 * (h0 - h2)
    a = ((y0 - y1) * h2 - (y2 - y1) * h0) / det
    b = (h0 * h0 * (y2 - y1) - h2 * h2 * (y0 - y1)) / det
    if not a < 0:
        return float(fs[i]), 'flat'
    return float(fs[i] + np.clip(-b / (2 * a), h0, h2)), 'ok'


def centroid_peak(fs, q):
    """Peak position as the centroid of the curve above its median around the maximum (example 05)."""
    fs, q = np.asarray(fs, float), np.asarray(q, float)
    o = np.argsort(fs)
    fs, q = fs[o], q[o]
    i = int(np.argmax(q))
    lo, hi = max(0, i - 3), min(len(q), i + 4)
    wgt = np.clip(q[lo:hi] - np.median(q), 0, None)
    return float((wgt * fs[lo:hi]).sum() / wgt.sum()) if wgt.sum() > 0 else float(fs[i])


# ---- instrument wrapper ---------------------------------------------------------------------------------------------

# ---- visual trace (one folder, overwritten every run) ---------------------------------------------------------------

class Recorder:
    """Saves what the controller saw, without extra microscope actions or time.

    hunt_runs/latest_frames/NNN_<phase>_<mag>x.png  every frame (mode 'all') or the key frames (mode 'key': focus
        sweeps keep only their best and worst frame plus a curve plot); decision frames carry overlays.
    hunt_runs/latest_contact.png                     all of it on one sheet (survey frames with ranked candidates first)
    hunt_runs/latest_survey.npz                      raw 16-bit slow survey frames + read-outs, for offline tuning
    hunt_runs/latest_zoom.npz                        raw 16-bit zoom / verify / fine-focus / final-lock frames (sweeps:
        best + worst only) + read-outs, the latest RAW_MAX of them
    The folder is emptied at the start of each run; nothing else accumulates.
    Only with ``--debug-frames`` (mode 'key' / 'all'). Mode 'off' (the default) is a no-op: no image copies, no PNG,
    no npz; every hook returns at once (the server counts client CPU time as wall time).
    """
    W2, H2 = 512, 384
    RAW_MAX = 40
    RAW_PHASES = ('zoom', 'verify', 'fine-focus', 'final-lock')

    def _keep_raw(self, img, ro, tag=''):
        if not str(self.phase).startswith(self.RAW_PHASES):
            return
        self.raw.append((np.asarray(img, np.uint16).copy(), ro, self.phase, tag))
        if len(self.raw) > self.RAW_MAX:
            del self.raw[:len(self.raw) - self.RAW_MAX]

    def __init__(self, out_dir, mode='off', log=print):
        self.mode, self.log = mode, log
        self.out_dir = out_dir
        self.dir = os.path.join(out_dir, 'latest_frames')
        self.n = 0
        self.phase = 'start'
        self.items = []                 # (path, caption, kind)
        self.sweep = None
        self.last = None                # (img, ro, path, caption) of the latest saved frame
        self.survey = []                # (img, ro) raw slow frames
        self.raw = []                   # (img, ro, phase, tag) raw zoom / verify / fine-focus / final-lock frames
        self._sweep_raw = []
        self.annotated_surveys = []
        self.actions = lambda: None
        if mode == 'off':
            return
        os.makedirs(self.dir, exist_ok=True)
        try:
            os.remove(os.path.join(out_dir, 'latest_zoom.npz'))
        except OSError:
            pass
        for f in os.listdir(self.dir):
            if f.endswith('.png'):
                try:
                    os.remove(os.path.join(self.dir, f))
                except OSError:
                    pass

    # -- drawing
    def _view(self, img):
        """2x2 block mean (less noise, fast) + percentile stretch -> 512 x 384 RGB."""
        a = np.asarray(img, np.float32)
        h, w = a.shape
        a = a[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        if a.shape != (self.H2, self.W2):
            from PIL import Image as _I
            a = np.asarray(_I.fromarray(a).resize((self.W2, self.H2)), np.float32)
        lo, hi = np.percentile(a[::2, ::2], (0.5, 99.8))
        v = np.clip((a - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
        from PIL import Image
        return Image.fromarray(v).convert('RGB')

    def _draw(self, im, marks, caption):
        from PIL import ImageDraw
        d = ImageDraw.Draw(im)
        sx, sy = self.W2 / 1024, self.H2 / 768
        d.line([(self.W2 / 2 - 6, self.H2 / 2), (self.W2 / 2 + 6, self.H2 / 2)], fill=(0, 200, 255))
        d.line([(self.W2 / 2, self.H2 / 2 - 6), (self.W2 / 2, self.H2 / 2 + 6)], fill=(0, 200, 255))
        for m in marks or []:
            col = m.get('color', (255, 255, 0))
            u, v = m.get('u', 0) * sx, m.get('v', 0) * sy
            if m['kind'] == 'circle':
                r = max(m.get('r', 5) * sx, 3)
                d.ellipse([u - r, v - r, u + r, v + r], outline=col, width=m.get('w', 2))
            elif m['kind'] == 'cross':
                r = 7
                d.line([(u - r, v - r), (u + r, v + r)], fill=col, width=2)
                d.line([(u - r, v + r), (u + r, v - r)], fill=col, width=2)
            elif m['kind'] == 'box':
                x0, y0, x1, y1 = m['box']
                d.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=col, width=2)
            if m.get('label'):
                d.text((u + 6, v - 12), m['label'], fill=col)
        d.rectangle([0, 0, self.W2, 13], fill=(0, 0, 0))
        d.text((3, 1), caption[:95], fill=(255, 255, 255))
        return im

    def _caption(self, ro, extra=''):
        st = ro.get('stage') or {}
        return (f"{self.n:03d} {self.phase} {ro.get('mag', 0):.0f}x f={ro.get('focus', 0) * 1e3:.3f}mm "
                f"stage({st.get('x', 0) * 1e6:+.0f},{st.get('y', 0) * 1e6:+.0f})um a={self.actions()} {extra}")

    def _save(self, im, kind, caption, ro=None):
        mag = int(round((ro or {}).get('mag', 0)))
        name = f"{self.n:03d}_{''.join(ch if ch.isalnum() else '-' for ch in self.phase)[:24]}_{mag}x.png"
        path = os.path.join(self.dir, name)
        im.save(path)
        self.items.append((path, caption, kind))
        self.n += 1
        return path

    # -- hooks
    def frame(self, img, ro):
        """Called by Scope after every frame."""
        if self.mode == 'off':
            return
        try:
            if self.sweep is not None:
                self.sweep.append((float(ro.get('focus', 0.0)), self._view(img), ro))
                self._sweep_raw.append(img)
                if self.mode != 'all':
                    return
            else:
                self._keep_raw(img, ro)
            cap = self._caption(ro)
            path = self._save(self._draw(self._view(img), [], cap), 'frame', cap, ro)
            self.last = (img, ro, path, cap)
        except Exception as e:                       # noqa: BLE001 - never break the run for a picture
            self.log(f'  (snapshot failed: {e})')

    def annotate(self, img, marks, extra=''):
        """Redraw the latest saved frame with overlays (when ``img`` is that frame), else save a new one."""
        if self.mode == 'off':
            return
        try:
            if self.last is not None and self.last[0] is img:
                _, ro, path, cap = self.last
                self._draw(self._view(img), marks, cap + ' ' + extra).save(path)
                self.items = [(p, (c + ' ' + extra) if p == path else c, k) for p, c, k in self.items]
            elif self.sweep is not None and self.sweep and self.sweep[-1][2] is not None:
                ro = self.sweep[-1][2]
                cap = self._caption(ro, extra)
                self._save(self._draw(self._view(img), marks, cap), 'frame', cap, ro)
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (annotation failed: {e})')

    def begin_sweep(self, label):
        if self.mode == 'off':
            return
        self.sweep = []
        self._sweep_raw = []
        self._sweep_label = label

    def end_sweep(self, fr, box=None):
        sw, self.sweep = self.sweep or [], None
        raw, self._sweep_raw = self._sweep_raw, []
        if self.mode == 'off' or not sw:
            return
        try:
            curve = fr.get('curve') or []
            qmap = {round(f, 9): q for f, q in curve}
            best_f = fr.get('focus')
            iq = [(qmap.get(round(f, 9), None), i) for i, (f, _, _) in enumerate(sw)]
            iq = [(q, i) for q, i in iq if q is not None]
            pick = []
            if iq:
                pick = sorted({max(iq)[1], min(iq)[1]})
            else:
                pick = sorted({0, len(sw) - 1})
            for i in pick:
                if i < len(raw):
                    tag = 'BEST' if iq and i == max(iq)[1] else 'worst'
                    self._keep_raw(raw[i], sw[i][2], f'{self._sweep_label} {tag}')
            if self.mode == 'all':
                pick = []
            bx = [dict(kind='box', box=box, color=(0, 255, 0))] if box else []
            for i in pick:
                f, im, ro = sw[i]
                tag = 'BEST' if iq and i == max(iq)[1] else 'worst'
                cap = self._caption(ro, f"{self._sweep_label} {tag} q={qmap.get(round(f, 9), 0):.0f}")
                self._save(self._draw(im.copy(), bx, cap), 'frame', cap, ro)
            if curve:
                self._save(self._plot(curve, best_f, fr), 'plot',
                           f"{self.n:03d} {self._sweep_label}: {fr.get('status')} informative={fr.get('informative')}")
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (sweep snapshot failed: {e})')

    def _plot(self, curve, best, fr):
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (self.W2, self.H2), (20, 20, 20))
        d = ImageDraw.Draw(im)
        F = np.array([c[0] for c in curve])
        Q = np.array([c[1] for c in curve])
        f0, f1 = F.min(), max(F.max(), F.min() + 1e-9)
        q0, q1 = min(Q.min(), 0), max(Q.max(), 1e-9)
        X = lambda f: 30 + (f - f0) / (f1 - f0) * (self.W2 - 50)   # noqa: E731
        Y = lambda q: self.H2 - 30 - (q - q0) / (q1 - q0) * (self.H2 - 60)   # noqa: E731
        pts = [(X(f), Y(q)) for f, q in sorted(zip(F, Q))]
        d.line(pts, fill=(0, 200, 255), width=2)
        for x, y in pts:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255))
        if best is not None:
            d.line([(X(best), 20), (X(best), self.H2 - 30)], fill=(0, 255, 0))
        d.text((5, 2), f"{self._sweep_label}: {fr.get('status')}, informative {fr.get('informative')}, best "
                       f"{best * 1e3:.4f} mm", fill=(255, 255, 255))
        d.text((5, self.H2 - 15), f"focus {f0 * 1e3:.3f} .. {f1 * 1e3:.3f} mm   q {q0:.0f} .. {q1:.0f}", fill=(200, 200, 200))
        return im

    def survey_frame(self, img, ro):
        if self.mode == 'off':
            return
        self.survey.append((img, ro))

    def survey_overlay(self, merged, Jn, n_show=15):
        """Draw the ranked candidates (global ranks) on every slow survey frame."""
        if self.mode == 'off':
            return
        try:
            for k, (img, ro) in enumerate(self.survey):
                pix = ro['pixel']
                x0, y0 = stage_of(ro)
                marks = []
                for rank, c in enumerate(merged[:n_show], 1):
                    off = -np.asarray(Jn) @ np.array([c['sx'] - x0, c['sy'] - y0]) / pix
                    u, v = 511.5 + off[0], 383.5 + off[1]
                    if not (-20 < u < 1044 and -20 < v < 788):
                        continue
                    col = (0, 255, 0) if rank == 1 else ((255, 140, 0) if c.get('n_alike', 0) >= 2 else (255, 255, 0))
                    marks.append(dict(kind='circle', u=u, v=v, r=max(c['diam_m'] / pix / 2, 6), color=col,
                                      label=f"#{rank} {c['diam_m'] * 1e6:.0f}um"))
                cap = (f"survey {k + 1}/{len(self.survey)} {ro.get('mag', 0):.0f}x  green=#1  orange=repeated(pattern)"
                       f"  yellow=other")
                im = self._draw(self._view(img), marks, cap)
                path = os.path.join(self.dir, f'survey_{k + 1}.png')
                im.save(path)
                self.annotated_surveys.append(path)
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (survey overlay failed: {e})')

    def finish(self, summary):
        """Contact sheet + raw survey frames. Called after the run (and after any answer)."""
        out = {}
        if self.mode == 'off':
            return out
        try:
            from PIL import Image, ImageDraw
            tw, th, cols = 256, 192 + 14, 6
            thumbs = [p for p, _, _ in self.items][-90:]
            caps = {p: c for p, c, _ in self.items}
            big = self.annotated_surveys[:4]
            bw, bh = 512, 384
            rows_big = math.ceil(len(big) / 3) if big else 0
            rows = math.ceil(len(thumbs) / cols)
            W_ = max(cols * tw, 3 * bw)
            sheet = Image.new('RGB', (W_, rows_big * bh + rows * th + 20), (0, 0, 0))
            d = ImageDraw.Draw(sheet)
            st = summary.get('stopped') or 'completed'
            d.text((4, 4), f"run {summary.get('tag', '')}: {st}; frames {self.n}", fill=(255, 255, 255))
            for i, p in enumerate(big):
                sheet.paste(Image.open(p).resize((bw, bh)), ((i % 3) * bw, 20 + (i // 3) * bh))
            y0 = 20 + rows_big * bh
            for i, p in enumerate(thumbs):
                im = Image.open(p).resize((tw, 192))
                x, y = (i % cols) * tw, y0 + (i // cols) * th
                sheet.paste(im, (x, y + 14))
                d.text((x + 2, y + 1), caps.get(p, '')[:42], fill=(255, 255, 0))
            cp = os.path.join(self.out_dir, 'latest_contact.png')
            sheet.save(cp)
            out['contact_png'] = cp
            out['frames_dir'] = self.dir
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (contact sheet failed: {e})')
        try:
            if self.survey:
                arrs = {f'frame{i}': np.asarray(im, np.uint16) for i, (im, _) in enumerate(self.survey)}
                meta = json.dumps([{k: v for k, v in ro.items() if not isinstance(v, (list,))} for _, ro in self.survey],
                                  default=_json_default)
                np_path = os.path.join(self.out_dir, 'latest_survey.npz')
                np.savez_compressed(np_path, meta=np.array(meta), **arrs)
                out['survey_npz'] = np_path
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (raw survey save failed: {e})')
        try:
            if self.raw:
                arrs = {f'frame{i}': im for i, (im, _, _, _) in enumerate(self.raw)}
                meta = json.dumps([dict({k: v for k, v in ro.items() if not isinstance(v, (list,))},
                                        phase=ph, tag=tag) for _, ro, ph, tag in self.raw], default=_json_default)
                np_path = os.path.join(self.out_dir, 'latest_zoom.npz')
                np.savez_compressed(np_path, meta=np.array(meta), **arrs)
                out['zoom_npz'] = np_path
        except Exception as e:                       # noqa: BLE001
            self.log(f'  (raw zoom save failed: {e})')
        return out



def post_rank(merged):
    """Survey ranking on top of rank_real: size relative to the other compact blobs (the task asks for THE LARGE
    particle; sqrt, capped at 2 since live 132738 a 29 um pattern pad at x7.8 the median beat the 10 um particle)
    and roundness (a loose particle is round, live aspect 1.06-1.10; that pad had aspect 2.0, its twin 2.34)."""
    ds = sorted(c['diam_m'] for c in merged if c.get('score', 0) > 0)
    if not ds:
        return merged
    dmed = ds[len(ds) // 2]
    for c in merged:
        c['score'] *= float(np.clip(c['diam_m'] / max(dmed, 1e-9), 0.5, 2.0)) ** 0.5
        a = float(c.get('aspect') or 1.0)
        if a > 1.3:
            c['score'] *= float(np.exp(-((a - 1.3) / 0.35) ** 2))
    merged.sort(key=lambda c: -c['score'])
    return merged

class Scope:
    """Thin layer over a PracticeOnlySession: clamps values to the schema, caches the frame time, counts frames,
    waits exactly one frame (+ stage settle) per image and watches the touch alarm."""

    SETTLE = 0.25          # [s] the image settles about 0.2 s after a stage move (example 04)
    # writes that change neither the frame time nor the field nor the stage: the instrument clock only moves on
    # wait, image() is a rolling buffer, so one frameTime after such a write every row is new (Session.acquire rule)
    FAST_KEYS = frozenset({'focus', 'stigX', 'stigY'})

    def __init__(self, sess, log=print):
        self.s, self.log = sess, log
        sch = sess.schema()
        self.ctrl = {c['key']: c for c in sch['controls']}
        self.actions = set(sch.get('actions', []))
        self.cur = dict(sess.get())
        self.ft = {}
        self.need_settle = True
        self.alarm = False
        self.alarm_events = 0
        self.frames = 0
        self.t = None
        self.last_ro = None
        self.rec = None

    def has(self, k):
        return k in self.ctrl

    def lim(self, k):
        c = self.ctrl.get(k, {})
        return c.get('min'), c.get('max')

    def clip(self, k, v):
        lo, hi = self.lim(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return v
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return float(v)

    def set(self, **kv):
        kv = {k: self.clip(k, v) for k, v in kv.items() if k in self.ctrl}
        if not kv:
            return {}
        r = self.s.set(**kv)
        applied = r.get('applied', kv) if isinstance(r, dict) else kv
        self.cur.update(applied)
        self.dirty = True
        if not set(kv) <= self.FAST_KEYS:
            self.slow_dirty = True
        if 'stageX' in kv or 'stageY' in kv:
            self.moved = True
        if isinstance(r, dict) and r.get('errors'):
            self.log(f'  control errors: {r["errors"]}')
        if any(k in kv for k in ('stageX', 'stageY', 'mag', 'stageR', 'stageT', 'srot')):
            self.need_settle = True
        return applied

    def _stage_arrived(self, ro, tol=0.5e-6):
        st = ro.get('stage') or {}
        for k, kk in (('stageX', 'x'), ('stageY', 'y')):
            if k in self.cur and kk in st and st[kk] is not None:
                if abs(float(st[kk]) - float(self.cur[k])) > tol:
                    return False
        return True

    def _ft_key(self):
        return tuple(self.cur.get(k) for k in ('dwell', 'reduced', 'rsize', 'res', 'resolution', 'scanRes',
                                               'lineAvg', 'frameAvg', 'integrate'))

    def frame_time(self):
        key = self._ft_key()
        if key not in self.ft:
            self.ft[key] = float(self.s.readouts()['frameTime'])
        return self.ft[key]

    def frame(self, extra=0.0):
        """Wait for one complete fresh frame with the current settings; return (image, read-outs).

        After any write: re-read frameTime (no cached value), wait until the stage read-out reaches the commanded
        position, note the scan frame counter, and after the wait make sure the counter advanced by >= 2 (the frame
        in progress at the change + one complete frame). Live run 104027: survey frames had the top part from the
        previous stage position (a torn image), so one particle mapped to two stage positions."""
        f0 = None
        fast = False
        # no write since the last frame (2nd frame of an n_avg pair) or a focus / stig-only write: nothing moved
        quick = not self.need_settle and not getattr(self, 'moved', False) and \
            (not getattr(self, 'dirty', True) or not getattr(self, 'slow_dirty', True))
        if getattr(self, 'dirty', True) and not getattr(self, 'slow_dirty', True) and not self.need_settle \
                and self._ft_key() in self.ft:
            # focus / stig only (the final focus search): no read-out call and no counter polling, one wait of
            # 1.3 frameTime covers a full raster after the write (1.1 gave 13 stale-row retries live 140339); the stale-row check below still guards
            fast = True
            self.dirty = False
        if getattr(self, 'dirty', True):
            self.slow_dirty = False
            ro0 = self.s.readouts()
            if 'frameTime' in ro0:
                self.ft[self._ft_key()] = float(ro0['frameTime'])
            waited = 0.0
            while waited < 10.0 and not self._stage_arrived(ro0):
                ro0 = self.s.wait(0.25)['readouts']
                waited += 0.25
            f0 = ((ro0.get('scan') or {}).get('frame')) if isinstance(ro0.get('scan'), dict) else None
            self.dirty = False
        ft = self.frame_time()
        reduced = bool(self.cur.get('reduced'))
        dt = max(0.1, 1.2 * ft) if reduced else (1.3 * ft + 0.1 if fast else ft + 0.05)
        dt += extra + (self.SETTLE if self.need_settle else 0.0)
        if self.need_settle and f0 is None:
            # no frame counter to check: after a stage / mag move wait out the frame in progress + one full frame
            # (live 104027: each survey image showed the PREVIOUS stage position)
            dt += ft
        ro = None
        while dt > 1e-9:
            step = min(dt, 60.0)
            ro = self.s.wait(step)['readouts']
            dt -= step
        counted = False                                # scan counter proved >= 1 complete frame after the move
        if f0 is not None:
            extra_w = 0.0
            while extra_w < 3 * ft + 1.0:
                f1 = (ro.get('scan') or {}).get('frame')
                if f1 is None or f1 - f0 >= 2:
                    counted = f1 is not None
                    break
                w = max(0.1, 0.25 * ft)
                ro = self.s.wait(w)['readouts']
                extra_w += w
        self.need_settle = False
        if 'frameTime' in ro:
            self.ft[self._ft_key()] = float(ro['frameTime'])
        if ro.get('touchAlarm'):
            self.alarm = True
            self.alarm_events += 1
        if ro.get('charging') and not getattr(self, 'charging', False):
            self.log(f"  WARNING: the sample is charging (mag {ro.get('mag', 0):.0f}x, dwell {self.cur.get('dwell')}, "
                     f"res {self.cur.get('res')}): lower the dose")
        self.charging = bool(ro.get('charging'))
        self.t = ro.get('t', self.t)
        self.last_ro = ro
        self.frames += 1
        img = np.asarray(self.s.image())
        # stale buffer / stale rows (previous_work bse_search.py): shot noise makes every re-scanned pixel differ,
        # so a row band that is >= 90 % identical to the previous image was not re-scanned -> one more frame.
        # Live 133712-141739: these happen only in the 1024x768 / 0.5 us final focus search, even after waits of
        # 1.3-2 frames of instrument time (every row re-scanned on the simulated clock); identical-settings frames
        # differ in 100 % of pixels (latest_zoom.npz), so a hit is the server's image lagging the clock, not noise.
        # Nothing moved (focus / stig / no write): first re-fetch after a tiny sync wait, then whole frames as before.
        for i in range(0 if reduced else (3 if quick else 2)):   # reduced area: rows outside the box never re-scanned
            bad = self._stale_rows(img, getattr(self, '_last_img', None))
            if not bad:
                break
            short = quick and i == 0
            self.log(f'    (stale rows vs the previous frame, bands {bad} of 16: '
                     + ('re-fetch after a 0.05 s wait)' if short else 'waiting one more frame)'))
            ro = self.s.wait(0.05 if short else max(0.1, ft * 1.05 + 0.05))['readouts']
            img = np.asarray(self.s.image())
            self.frames += 0 if short else 1
            self.t = ro.get('t', self.t)
            self.last_ro = ro
        if getattr(self, 'moved', False) and not reduced and not counted:
            # only without a scan counter: live 122955 and the 5 runs before it never saw a real shift here once
            # the counter check (f1 - f0 >= 2) was in place; it cost one extra frame per stage move
            img, ro = self._until_stable(img, ro, ft)
        self.moved = False
        self._last_img = img
        if self.rec is not None:
            self.rec.frame(img, ro)
        return img, ro

    @staticmethod
    def _stale_rows(img, old, nblk=16, frac=0.10):
        """Indices of the ``nblk`` row bands of ``img`` that are (almost) pixel-identical to ``old`` (not re-scanned);
        an empty list (falsy) when none.
        Clipped pixels (0 / full scale) are ignored, they can repeat legitimately. Reduced-area frames differ only
        inside the box, so frames of different shape or mostly identical overall are not judged."""
        if old is None:
            return []
        a, b = np.asarray(img), np.asarray(old)
        if a.shape != b.shape or a.ndim != 2:
            return []
        valid = (a > 0) & (a < 65535) & (b > 0) & (b < 65535)
        changed = (a != b) & valid
        if changed.sum() < 0.3 * max(valid.sum(), 1):          # reduced area / clipped field: no verdict
            return []
        return [i for i, (ch, va) in enumerate(zip(np.array_split(changed, nblk), np.array_split(valid, nblk)))
                if va.sum() > 0.5 * va.size and ch.sum() < frac * va.sum()]

    @staticmethod
    def _res_step(res_value, img=None):
        """'256x192' -> 4: image() is always 1024 x 768, each natively scanned value covers step x step pixels.
        Falls back to detecting the block repetition in ``img`` when the res control is unknown."""
        try:
            return max(1, int(round(1024 / int(str(res_value).lower().split('x')[0]))))
        except (ValueError, ZeroDivisionError, TypeError):
            pass
        if img is not None:
            a = np.asarray(img)
            for s in (8, 4, 2):
                if a.shape[1] % s == 0 and np.array_equal(a[:64, 0::s], a[:64, s - 1::s]):
                    return s
        return 1

    def _small(self, img, step=None):
        """Native-grid block mean (at least 4x4, so the block repetition of low scan res cannot create a periodic
        correlation structure), then a light 3x3 smoothing against the shot noise."""
        if step is None:
            step = self._res_step(self.cur.get('res', self.cur.get('scanRes')), img)
        b = max(4, int(step))
        a = np.asarray(img, np.float64)
        h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
        a = a[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
        return box_blur(a, 1)

    @staticmethod
    def _strip_shift(p, c):
        """Shift of strip ``c`` relative to ``p`` [small px], or 0.0 when it is not a real displacement.

        Noisy coarse frames give confident-looking spurious phase-correlation peaks, so a shift only counts when
        undoing it actually explains the difference: the residual after alignment must drop well below the
        residual without alignment (a real stale / torn frame)."""
        # plain (not whitened) cross-correlation: whitening amplifies the noise that dominates coarse fast frames
        h, w = p.shape
        win = np.outer(np.hanning(h), np.hanning(w))
        fa = np.fft.fft2((p - p.mean()) * win)
        fb = np.fft.fft2((c - c.mean()) * win)
        cc = np.fft.fftshift(np.fft.ifft2(fb * np.conj(fa)).real)
        iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)
        iy, ix = int(iy - h // 2), int(ix - w // 2)
        d = math.hypot(ix, iy)
        if d < 0.6:
            return 0.0
        if abs(iy) > h - 6 or abs(ix) > w - 6:
            return 0.0
        p0, c0 = p - p.mean(), c - c.mean()
        r0 = float(np.mean((p0 - c0) ** 2))
        # feature at (x, y) in p is at (x + ix, y + iy) in c
        pa = p0[max(0, -iy):h - max(0, iy), max(0, -ix):w - max(0, ix)]
        ca = c0[max(0, iy):h + min(0, iy), max(0, ix):w + min(0, ix)]
        r1 = float(np.mean((pa - ca) ** 2))
        return d if r1 < 0.85 * r0 else 0.0     # noise-only alignments give r1 ~ r0 (0.97-1.05)

    def _until_stable(self, img, ro, ft, max_extra=1, tol=0.6):
        """After a stage move: take frames until two consecutive ones agree in the top AND the bottom third. A frame
        scanned while the stage was still travelling (or torn between two positions) differs from the next one.

        Shifts are measured on the native scan grid (block mean by the res step, smoothed) and only count when the
        alignment really reduces the frame difference (``_strip_shift``): live run 105425 logged spurious 17-100 px
        'shifts' at every zoom step (noisy 512x384 / 256x192 frames) and wasted the maximum extra frames. When no
        strip shows a real displacement after the first extra frame, stop (featureless / noisy field: <= ~1 frame
        of extra wait). Waits only; no actions."""
        step = self._res_step(self.cur.get('res', self.cur.get('scanRes')), img)
        prev = self._small(img, step)
        n = prev.shape[0] // 3
        blk = max(4, step)
        shifts = [0.0, 0.0]
        for i in range(max_extra):
            ro2 = self.s.wait(max(0.1, ft * 1.05 + 0.05))['readouts']
            img2 = np.asarray(self.s.image())
            cur = self._small(img2, step)
            shifts = [self._strip_shift(prev[sl], cur[sl]) for sl in (slice(0, n), slice(-n, None))]
            img, ro, prev = img2, ro2, cur
            self.frames += 1
            self.t = ro.get('t', self.t)
            self.last_ro = ro
            if max(shifts) < tol:
                if i:
                    self.log(f'    (stage settled after {i + 1} extra frame(s))')
                return img, ro
        self.log(f'    (image still changing after a stage move: last shifts {[round(blk * v, 1) for v in shifts]} px)')
        return img, ro


def focus_sweep(scope, centre, step, n=7, box=None, rsize=None, directional=False, max_rounds=4, after=None,
                log=print, label_=''):
    """Focus by hand: sweep ``focus`` around ``centre`` and return the sharpest setting.

    Adaptive: a flat curve widens the step, a peak at the end of the range moves the sweep, a peak that is
    only one sample wide refines around it. With ``rsize`` the frames are centred reduced-area frames (cheap);
    ``box`` (default: the reduced box) is where the sharpness is scored. ``after`` are controls set together
    with the final focus (saves an action).

    Returns:
        dict: focus, best_q, samples [(f, q, ex, ey, ed1, ed2)], status, split_xy, split_diag [m].
    """
    first = {}
    if rsize:
        first.update(reduced=True, rsize=int(rsize))
    samples = []
    status = 'none'
    for rnd in range(max_rounds):
        fs = centre + step * (np.arange(n) - n // 2)
        for j, f in enumerate(fs):
            scope.set(focus=float(f), **(first if j == 0 else {}))
            img, ro = scope.frame(extra=(0.1 if (j == 0 and first) else 0.0))
            bx = box or (reduced_box(img.shape, rsize) if rsize else None)
            samples.append((float(f),) + tuple(sharpness(img, bx, directional=True)))
            if scope.alarm:
                break
        first = {}
        arr = np.array(samples)
        best, status = curve_peak(arr[:, 0], arr[:, 1])
        q = arr[:, 1]
        if scope.alarm:
            break
        if q.max() < 1.05 * q.min():                      # nothing changes: steps far too small (or no features)
            step *= 3
            status = 'flat'
            continue
        if status == 'edge':
            centre = best + np.sign(best - centre) * step * (n // 2) if best != centre else best
            continue
        o = np.argsort(arr[:, 0])
        fs_s, q_s = arr[o, 0], q[o]
        i = int(np.argmax(q_s))
        if 0 < i < len(q_s) - 1 and q_s[i - 1] < 0.5 * q_s[i] and q_s[i + 1] < 0.5 * q_s[i] and rnd < max_rounds - 1:
            centre, step, n = best, step / 3, 5               # peak narrower than the step: refine
            status = 'refine'
            continue
        break
    arr = np.array(samples)
    best, st2 = curve_peak(arr[:, 0], arr[:, 1])
    out = dict(focus=best, best_q=float(arr[:, 1].max()), samples=samples, status=st2, step=step)
    if directional:
        fx, fy = centroid_peak(arr[:, 0], arr[:, 2]), centroid_peak(arr[:, 0], arr[:, 3])
        f1, f2 = centroid_peak(arr[:, 0], arr[:, 4]), centroid_peak(arr[:, 0], arr[:, 5])
        out.update(split_xy=fx - fy, split_diag=f1 - f2)
    scope.set(focus=best, **(after or {}))
    log(f'  focus sweep{label_}: {len(samples)} frames, best {best * 1e3:.4f} mm ({st2}), step {step * 1e6:.1f} um'
        + (f", split xy {out['split_xy'] * 1e6:+.1f} um diag {out['split_diag'] * 1e6:+.1f} um" if directional else ''))
    return out


# ---- navigation (reusable) ----------------------------------------------------------------------------------------

def stage_of(ro):
    st = ro['stage']
    return float(st['x']), float(st['y'])


def stage_delta(Jn, pixel, offset_px):
    """Stage change [m] that moves content at ``offset_px`` (from the centre) to the centre.

    ``Jn`` maps a stage change to an image shift: shift_px = Jn @ dStage / pixel.
    """
    return -pixel * np.linalg.solve(Jn, np.asarray(offset_px, float))


def calibrate_phase(scope, img0, ro0, frac=0.10, log=print):
    """Measure Jn from two known stage moves (X then Y) by phase correlation of full frames.

    Returns:
        tuple: (Jn 2x2, info dict). Falls back to the documented identity mapping when the result is not
        consistent (low confidence, wrong magnitude, degenerate).
    """
    x0, y0 = stage_of(ro0)
    pix = ro0['pixel']
    d = frac * ro0['hfw']
    shifts, confs, frames = [], [], [(img0, ro0)]
    for dx, dy in ((d, 0.0), (0.0, d)):
        scope.set(stageX=x0 + dx, stageY=y0 + dy)
        img, ro = scope.frame()
        frames.append((img, ro))
        ax, ay = stage_of(ro)
        ux, uy, conf = phase_correlation(img0, img)
        moved = math.hypot(ax - x0, ay - y0)
        shifts.append((ux, uy, ax - x0, ay - y0))
        confs.append(conf)
    J = np.zeros((2, 2))
    # columns: image shift per unit stage move (stage reads back the actual position)
    S = np.array([[shifts[0][2], shifts[1][2]], [shifts[0][3], shifts[1][3]]])
    P = np.array([[shifts[0][0], shifts[1][0]], [shifts[0][1], shifts[1][1]]]) * pix
    ok = abs(np.linalg.det(S)) > 1e-18
    if ok:
        J = P @ np.linalg.inv(S)
    exp_px = d / pix
    mags = [math.hypot(s[0], s[1]) / exp_px for s in shifts]
    det = float(np.linalg.det(J)) if ok else 0.0
    cosang = (abs(np.dot(J[:, 0], J[:, 1])) / max(np.linalg.norm(J[:, 0]) * np.linalg.norm(J[:, 1]), 1e-12)) if ok else 1
    good = ok and min(confs) > 8 and all(0.25 < m < 1.4 for m in mags) and 0.2 < det < 1.5 and cosang < 0.6
    info = dict(confidence=confs, magnitude_ratio=mags, det=det, ok=bool(good), method='phase-correlation',
                Jn=J.tolist(), frames=frames)
    if not good:
        log(f'  mapping by phase correlation not trusted (conf {confs}, ratios {mags}, det {det:.2f}): '
            'using the documented mapping until the particle is used to re-measure it')
        return np.eye(2), dict(info, method='documented-default (unverified)', Jn=np.eye(2).tolist())
    rot = math.degrees(math.atan2(J[1, 0], J[0, 0]))
    log(f'  mapping measured: Jn = [[{J[0, 0]:+.3f} {J[0, 1]:+.3f}] [{J[1, 0]:+.3f} {J[1, 1]:+.3f}]], '
        f'rotation ~{rot:+.1f} deg, det {det:.3f}, confidence {min(confs):.0f}')
    return J, info


def calibrate_on_particle(scope, ro0, b0, Jn, frac=0.12, log=print, measure=None):
    """Re-measure Jn from the particle's centroid shift for one X and one Y stage move (high magnification).

    Returns:
        tuple: (Jn, last (img, ro, blob) frame, info). Keeps the old Jn when the measurement fails.
    """
    x0, y0 = stage_of(ro0)
    pix = ro0['pixel']
    d = frac * ro0['hfw']
    pts = []
    last = None
    for dx, dy in ((d, 0.0), (0.0, d)):
        exp = np.array([b0['u'], b0['v']]) + Jn @ np.array([dx, dy]) / pix
        scope.set(stageX=x0 + dx, stageY=y0 + dy)
        img, ro = scope.frame()
        b = measure(img, ro, tuple(exp))
        if b is None:
            log('  particle lost during the mapping check; keeping the earlier mapping')
            return Jn, None, dict(ok=False)
        ax, ay = stage_of(ro)
        pts.append((b['u'] - b0['u'], b['v'] - b0['v'], ax - x0, ay - y0))
        last = (img, ro, b)
    S = np.array([[pts[0][2], pts[1][2]], [pts[0][3], pts[1][3]]])
    P = np.array([[pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]]]) * pix
    Jnew = P @ np.linalg.inv(S)
    det = float(np.linalg.det(Jnew))
    change = float(np.abs(Jnew - Jn).max())
    good = 0.2 < det < 1.5
    log(f'  mapping on the particle: Jn = [[{Jnew[0, 0]:+.3f} {Jnew[0, 1]:+.3f}] [{Jnew[1, 0]:+.3f} {Jnew[1, 1]:+.3f}]],'
        f' det {det:.3f}, change vs before {change:.3f}' + ('' if good else ' -> rejected'))
    return (Jnew if good else Jn), last, dict(ok=good, Jn=Jnew.tolist(), det=det, change=change)


# ---- the solver -----------------------------------------------------------------------------------------------------

_HELPER_MODULES = ('proposals', 'scan_detect', 'focus', 'mapping_zoom', 'zoom_final', 'align_column', 'rank_real',
                   'dark_fake')


def _purge_helper_modules():
    """Drop cached helper modules so a %run in a long-lived Spyder/IPython console always uses the files on disk
    (a stale cached zoom_final gave NameError: _local_at)."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPER_MODULES or name.startswith('proposals.'):
            sys.modules.pop(name, None)


def _proposals():
    """The integrated modules (proposals/scan_detect.py, focus.py, mapping_zoom.py), imported lazily."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from proposals import focus as FO, mapping_zoom as MZ, scan_detect as SD
    return SD, FO, MZ


def _zoom_final():
    """proposals/zoom_final.py (per-step scan settings, fresh frames, measure_v2, final_lock) or None."""
    try:
        from proposals import zoom_final as ZF
        return ZF
    except Exception:                                # noqa: BLE001
        return None


def plan_grid_v2(sc, pix, Jn, max_frames):
    """Survey stage positions covering the stage range. With a (near) axis-aligned mapping the frame footprint is a
    rectangle (10 % overlap); otherwise the inscribed-circle grid that is safe for any rotation."""
    xr, yr = sc.lim('stageX'), sc.lim('stageY')
    xr = xr if None not in xr else (-1e-3, 1e-3)
    yr = yr if None not in yr else (-1e-3, 1e-3)
    Jn = np.asarray(Jn, float)
    if abs(Jn[0, 1]) < 0.05 and abs(Jn[1, 0]) < 0.05:
        sx = 0.9 * 1024 * pix / max(abs(Jn[0, 0]), 1e-6)
        sy = 0.9 * 768 * pix / max(abs(Jn[1, 1]), 1e-6)
    else:
        smax = float(np.linalg.svd(Jn, compute_uv=False)[0])
        sx = sy = 0.95 * (0.5 * 768 * pix / max(smax, 1e-6)) * math.sqrt(2)
    nx = max(1, math.ceil((xr[1] - xr[0]) / sx - 1e-9))
    ny = max(1, math.ceil((yr[1] - yr[0]) / sy - 1e-9))
    while nx * ny > max_frames:
        if nx >= ny:
            nx -= 1
        else:
            ny -= 1
    xc, yc = (xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2
    Lx, Ly = min(xr[1] - xr[0], nx * sx), min(yr[1] - yr[0], ny * sy)
    xs = [xc + (i + 0.5) * Lx / nx - Lx / 2 for i in range(nx)]
    ys = [yc + (j + 0.5) * Ly / ny - Ly / 2 for j in range(ny)]
    return [(x, y) for j, y in enumerate(ys) for x in (xs if j % 2 == 0 else xs[::-1])]


class Stop(Exception):
    """Ends the pipeline early with a reason (no answer is sent)."""


class Solver:
    def __init__(self, sess, client, mode, submit=False, max_survey_frames=16, out_dir='hunt_runs', log=print,
                 resume=None):
        self.sess, self.client, self.mode, self.do_submit = sess, client, mode, submit
        self.max_survey_frames = max_survey_frames
        self.out_dir = out_dir
        self.log = log
        self.resume = resume or {}
        self.summary = dict(mode=mode, practice_id=PRACTICE_ID if mode == 'practice' else None, checks={},
                            phases=[], warnings=[], submitted=False)
        self.t_wall0 = time.time()

    # -- bookkeeping (local only: no HTTP call at phase boundaries; the server counts wall time)
    def run_state(self):
        """One server state read (used right before the answer): the run block, {} if the read fails."""
        try:
            return dict(self.sess.state().get('run') or {})
        except Exception as e:                      # noqa: BLE001 - best effort read-out
            self.warn(f'state read failed: {e}')
            return {}

    def phase(self, name, guard=True):
        rec = dict(name=name, writes=self.sess.writes, frames=self.scope.frames if hasattr(self, 'scope') else 0,
                   wall=round(time.time() - self.t_wall0, 1))
        self.summary['phases'].append(rec)
        self.log(f"[{name}] writes {rec['writes']}, frames {rec['frames']}, wall {rec['wall']:.1f} s")
        if guard:
            self.budget_guard(rec)
        return rec

    def budget_guard(self, rec):
        """Client write count (>= server actions, waits included) and local wall time (>= server-counted time) are
        upper bounds: the server state is read only when one of them reaches a limit."""
        used_a, used_t = rec['writes'], rec['wall']
        if self.mode == 'practice' and (used_a >= PRACTICE_BUDGET['actions'] - 8
                                        or used_t >= PRACTICE_BUDGET['time'] - 30):
            run = self.run_state()
            used_a = run['actions_used'] if run.get('actions_used') is not None else used_a
            used_t = run['time_used'] if run.get('time_used') is not None else used_t
        if self.mode == 'practice':
            if used_a >= PRACTICE_BUDGET['actions'] - 8:
                raise Stop(f'practice action budget nearly used ({used_a}/{PRACTICE_BUDGET["actions"]})')
            if used_t >= PRACTICE_BUDGET['time'] - 30:
                raise Stop(f'practice time budget nearly used ({used_t:.0f}/{PRACTICE_BUDGET["time"]:.0f} s)')
        if self.scope.alarm:
            raise Stop('touch alarm raised: stopping all motion')

    def warn(self, msg):
        self.summary['warnings'].append(msg)
        self.log('  WARNING: ' + msg)

    # -- pipeline
    def run(self):
        self.scope = sc = Scope(self.sess, self.log)
        self.rec = rec = getattr(self, 'rec', None) or Recorder(self.out_dir, 'off', self.log)
        sc.rec = rec
        rec.actions = lambda: self.sess.writes
        try:
            return self._run(sc)
        except Stop as e:
            self.summary['stopped'] = str(e)
            self.log(f'STOPPED: {e}')
            return self.summary
        finally:
            self.summary['alarm_events'] = sc.alarm_events
            self.summary['writes'] = self.sess.writes
            self.summary['frames'] = sc.frames
            self.summary['wall_s'] = round(time.time() - self.t_wall0, 1)

    def _run(self, sc):
        ro = self.sess.readouts()
        ctr = sc.cur
        self.summary['schema'] = dict(controls={k: {kk: c.get(kk) for kk in ('min', 'max', 'options', 'unit', 'kind',
                                                                            'value') if kk in c}
                                                 for k, c in sc.ctrl.items()}, actions=sorted(sc.actions))
        self.summary['start_readouts'] = {k: v for k, v in ro.items() if not isinstance(v, (list, dict)) or k == 'stage'}
        self.log(f"schema controls: {sorted(sc.ctrl)}; actions: {sorted(sc.actions)}")
        self.summary['start'] = dict(stage=ro.get('stage'), mag=ro.get('mag'), focus=ro.get('focus'),
                                     hfw=ro.get('hfw'), controls={k: ctr.get(k) for k in (
                                         'mag', 'focus', 'stageX', 'stageY', 'stageR', 'stageT', 'srot',
                                         'detector', 'hv', 'spot', 'dwell', 'stigX', 'stigY', 'contrast',
                                         'brightness') if k in ctr})
        self.log(f"start: mag {ro.get('mag')}, hfw {_um(ro.get('hfw'))} um, focus {_mm(ro.get('focus'))} mm, "
                 f"stage {ro.get('stage')}, controls {self.summary['start']['controls']}")
        if ro.get('touchAlarm'):
            raise Stop('touch alarm is on at the start: not moving anything')
        K = ro['hfw'] * ro['mag']                        # hfw * mag is constant
        self.K = K
        # beam shift / image shift back to neutral, so that "centred in the image" means "centred by the stage"
        shift = {k: 0.0 for k in sc.ctrl if k.lower() in ('beamshiftx', 'beamshifty', 'bsx', 'bsy', 'shiftx',
                                                          'shifty', 'imageshiftx', 'imageshifty')
                 and abs(float(sc.cur.get(k) or 0.0)) > 0}
        if shift:
            self.log(f'  beam/image shift {[(k, sc.cur.get(k)) for k in shift]} -> 0')

        self.SD, self.FO, self.MZ = _proposals()
        self.wd = (ro.get('stage') or {}).get('wd') or ro.get('focus')
        self.traces = []
        if self.resume.get('session') == self.sess.id and self.resume.get('stage'):
            r = self._quick_reverify(sc, shift)
            if r is not None:
                return r

        # 0. column alignment from the panel read-outs (gun transmission, aperture wobble): more beam current means
        # usable SNR at zoom, a centred aperture means the image does not walk when the focus changes
        ro = self.reset_geometry(sc, shift)
        shift = {}
        self.align_column(sc)
        self.limit_current(sc)

        # 1. slow survey at the minimum magnification (whole stage range in a few frames), focus on a visible feature
        SD, FO, MZ = self.SD, self.FO, self.MZ
        mmin = sc.lim('mag')[0] or 100.0
        smag = float(max(mmin, K / (1024 * MAX_SURVEY_PIXEL)))
        ctrl0 = dict(sc.cur)
        rot0 = {'srot': 0.0} if sc.has('srot') and abs(float(sc.cur.get('srot') or 0.0)) > 1e-6 else {}
        priors = MZ.prior_mapping(ro, dict(ctrl0, **rot0))
        pix_s = K / smag / 1024
        grid = plan_grid_v2(sc, pix_s, priors[0][1], self.max_survey_frames)
        scan = SD.scan_controls({'controls': list(sc.ctrl.values())})
        slow = SD.survey_scan_settings(scan, n_frames=len(grid) + 3)
        slow_kw = {k: v for k, v in slow.items() if not k.startswith('_')}
        fast_kw = {'dwell': sc.clip('dwell', max(float(ctrl0.get('dwell') or 1e-6), 1e-6))}
        if 'res' in slow_kw:
            fast_kw['res'] = '1024x768'
        self.fast_kw = fast_kw
        self.summary['scan'] = dict(controls={k: (v.get('key') if isinstance(v, dict) else v) for k, v in scan.items()},
                                    slow=slow, fast=fast_kw)
        self.log(f"survey: {smag:.0f}x (pixel {pix_s * 1e6:.2f} um), {len(grid)} frame(s) over the stage range, slow "
                 f"scan {slow_kw} (~{slow.get('_t_frame', 0):.1f} s/frame); fast scan for zooming {fast_kw}"
                 + (f"; scan rotation {ctrl0.get('srot'):.3f} rad -> 0" if rot0 else ''))
        x0, y0 = grid[0]
        self.rec.phase = 'survey-first'
        sc.set(mag=smag, reduced=False, stageX=x0, stageY=y0, **slow_kw, **rot0, **shift)
        img, ro = sc.frame()
        img, ro = self.check_exposure(sc, img, ro)
        # the sweep frames need much less dose than the survey: faster dwell for the sweep, slow dwell restored after
        sweep_kw = {'dwell': sc.clip('dwell', max(fast_kw['dwell'], 0.3 * slow_kw.get('dwell', 1e-6)))}
        pre = [c for c in SD.detect_on_res(img, ro['pixel'], SD.res_step(sc.cur.get('res'))) if not c['border']]
        fbox = frs = None
        if pre:                                        # focus on a real object (particle or dust), not on a window
            c = pre[0]
            fbox = FO.candidate_box(img.shape, (c['u'], c['v']), max(c['diam_px'], 8.0), grow=3.0, min_px=40)
            frs = FO.rsize_covering(fbox, img.shape)
            self.log(f"  coarse focus target: {c['polarity']} blob at ({c['u']:.0f},{c['v']:.0f}) px, d {c['diam_m'] * 1e6:.1f} um,"
                     f" snr {c.get('snr_int', 0):.0f}; box {fbox}")
        else:
            self.warn('no blob in the first slow frame: coarse focus uses the most structured window')
        if pre:
            self.rec.annotate(img, [dict(kind='box', box=fbox, color=(0, 255, 0), u=fbox[0], v=fbox[1],
                                         label='focus target')], 'coarse focus target')
        self.rec.phase = 'coarse-focus'
        if (self.summary.get('geometry_reset') or {}).get('focus') is not None:
            # focus = stage wd (v5_3 / practice_particle): at 100x the depth of field (~0.2 mm) covers it; no sweep
            fr = dict(focus=float(sc.cur.get('focus')), status='wd', informative=True, frames=0, actions=0)
            self.log(f"  survey focus = stage working distance {fr['focus'] * 1e3:.4f} mm (no coarse sweep)")
        else:
            self.rec.begin_sweep('coarse focus')
            fr = FO.focus_sweep_v2(sc, self.wd, FO.coarse_step(ro['pixel']), wd=self.wd, img=img, n_refine=1,
                                   box=fbox, rsize=frs, sweep_controls=sweep_kw, after=dict(reduced=False, **slow_kw),
                                   log=self.log, label_=' (coarse, survey mag)')
            self.rec.end_sweep(fr, fbox)
        self.summary['coarse_focus'] = {k: fr.get(k) for k in ('focus', 'status', 'informative', 'contrast', 'noise_q',
                                                               'region', 'curve', 'frames', 'actions', 'step')}
        if not fr['informative']:
            self.warn('coarse focus sweep was not informative (no visible feature changed with focus): focus left at '
                      f"{fr['focus'] * 1e3:.3f} mm; it is re-done on the candidate during the zoom")
        self.phase('coarse focus')

        # 2. mapping from small moves on slow frames (blob matching + correlation, checked against the geometry)
        self.rec.phase = 'mapping'
        if fr.get('status') == 'wd':
            img0, ro0 = img, ro                        # focus unchanged since the survey-first frame: reuse it
        else:
            img0, ro0 = sc.frame()                     # reference at the new focus (a wait, no action)
        st0 = ro0.get('stage') or {}
        flat = abs(float(st0.get('tilt') or 0.0)) < 1e-3 and abs(float(st0.get('rot') or 0.0)) < 1e-3 \
            and abs(float(sc.cur.get('srot') or 0.0)) < 1e-6
        # reset geometry (tilt = rot = srot = 0): the priors are the identity and its 3 reflections; one diagonal
        # move separates all four (live 122955: measured Jn = 1.01 I with two moves). Otherwise X then Y.
        # one diagonal move (offline-only tested) is left off: keep the measured 2-move J on the live sample
        steps = ((1.0, 0.0), (0.0, 1.0))
        Jn, info = MZ.calibrate_mapping(sc, img0, ro0, MZ.prior_mapping(ro0, sc.cur), log=self.log, steps=steps)
        self.map_info = info
        self.summary['mapping_survey'] = dict(
            method=info.get('method'), verified=info.get('verified'), variant=info.get('variant'),
            Jn=np.asarray(Jn).tolist(), J_meas=info.get('J_meas'),
            scores=[{k: v for k, v in e.items() if k != 'Jn'} for e in (info.get('scores') or [])[:4]],
            alternates=[n for n, _ in info.get('alternates', [])])
        self.phase('mapping')

        # 3. survey: all slow frames (reference, the two calibration frames, the rest of the grid)
        cands = []
        seen_frames = [(img0, ro0)] + [f for f in info.get('frames', []) if f[0] is not img0]
        survey_imgs = list(seen_frames)
        self.rec.phase = 'survey'
        for im, r_ in seen_frames:
            cands += self.frame_candidates_v2(im, r_, Jn)
            self.rec.survey_frame(im, r_)
        for (x, y) in grid[1:]:
            sc.set(stageX=x, stageY=y)
            im, r_ = sc.frame()
            survey_imgs.append((im, r_))
            cands += self.frame_candidates_v2(im, r_, Jn)
            self.rec.survey_frame(im, r_)
            if sc.alarm:
                raise Stop('touch alarm during the survey')
        frames_by_stage = {stage_of(r_): im for im, r_ in survey_imgs}
        Jn = self.check_mapping_by_overlap(cands, Jn, MZ.prior_mapping(ro0, sc.cur))
        merged = self.rank(sc, cands, frames_by_stage)
        self.rec.survey_overlay(merged, Jn)
        self.summary['survey'] = dict(mag=smag, pixel=pix_s, frames=len(seen_frames) + len(grid) - 1,
                                      positions=[list(p) for p in grid], slow=slow_kw)
        self.summary['candidates'] = [_clean(c) for c in merged[:12]]
        self.log(f'survey: {len(seen_frames) + len(grid) - 1} slow frames, {len(merged)} distinct candidates in range')
        for c in merged[:6]:
            self.log(f"  cand ({_um(c['sx'])}, {_um(c['sy'])}) um: {c['polarity']}, d {c['diam_m'] * 1e6:.1f} um "
                     f"(x{c.get('size_rel', 0):.1f} the median), snr {c.get('snr_int', 0):.0f}, fill {c['fill']:.2f}, "
                     f"aspect {c['aspect']:.2f}, busy {c['ann_frac']:.2f}, seen {c['seen']}x, score {c['score']:.2f}")
        if not merged:
            raise Stop('no particle candidate in the slow survey')
        self.phase('survey')

        # 4. verify the best candidates with the zoom ladder (fast frames, steps <= 2.5x, re-detect each step)
        self.rec.phase = 'verify'
        target = self.verify_v2(sc, merged, Jn)
        self.phase('verify')

        # 5. final zoom (~250 px across) with re-detection, re-centring and a refocus on the particle
        self.rec.phase = 'zoom'
        img, ro, b, Jn = self.final_zoom(sc, target)
        self.phase('zoom')
        self.rec.phase = 'fine-focus'

        # 6. fine focus + stigmation on the particle, final check
        return self.finish(sc, img, ro, b, Jn)

    # -- survey helpers
    def plan_survey(self, sc, K):
        """Survey magnification: largest field allowed, keeping the pixel <= MAX_SURVEY_PIXEL, within the frame budget."""
        mmin, mmax = sc.lim('mag')
        mmin = mmin or 20.0
        xr, yr = sc.lim('stageX'), sc.lim('stageY')
        Lx = (xr[1] - xr[0]) if None not in xr else 2e-3
        Ly = (yr[1] - yr[0]) if None not in yr else 2e-3
        best = None
        for mag in np.geomspace(max(mmin, 1.0), max(mmin, 1.0) * 50, 60):
            hfw = K / mag
            pix = hfw / 1024
            if pix > MAX_SURVEY_PIXEL:
                continue
            s = 0.95 * (0.5 * 768 * pix) * math.sqrt(2)
            n = math.ceil(Lx / s) * math.ceil(Ly / s)
            best = (mag, n)
            break
        if best is None:
            mag = max(mmin, K / (1024 * MAX_SURVEY_PIXEL))
            best = (mag, 999)
        partial = best[1] > self.max_survey_frames
        if partial:
            self.warn(f'stage range {Lx * 1e3:.1f} x {Ly * 1e3:.1f} mm needs {best[1]} survey frames at pixel <= {MAX_SURVEY_PIXEL * 1e6:.1f} um;'
                      f' surveying only the central part ({self.max_survey_frames} frames)')
        return float(best[0]), None, partial

    def plan_grid(self, sc, ro, Jn):
        """Snake grid of stage positions whose frames overlap for any rotation (inscribed circles)."""
        pix = ro['pixel']
        smax = float(np.linalg.svd(Jn, compute_uv=False)[0])
        rho = 0.5 * 768 * pix / max(smax, 1e-6)
        s = 0.95 * rho * math.sqrt(2)
        xr, yr = sc.lim('stageX'), sc.lim('stageY')
        xr = xr if None not in xr else (-1e-3, 1e-3)
        yr = yr if None not in yr else (-1e-3, 1e-3)
        nx, ny = max(1, math.ceil((xr[1] - xr[0]) / s)), max(1, math.ceil((yr[1] - yr[0]) / s))
        while nx * ny > self.max_survey_frames:          # partial coverage: shrink around the range centre
            if nx >= ny:
                nx -= 1
            else:
                ny -= 1
        xc, yc = (xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2
        Lx, Ly = min(xr[1] - xr[0], nx * s), min(yr[1] - yr[0], ny * s)
        xs = [xc + (i + 0.5) * Lx / nx - Lx / 2 for i in range(nx)]
        ys = [yc + (j + 0.5) * Ly / ny - Ly / 2 for j in range(ny)]
        grid = []
        for j, y in enumerate(ys):
            for x in (xs if j % 2 == 0 else xs[::-1]):
                grid.append((x, y))
        return grid

    def frame_candidates(self, img, ro, Jn):
        pix = ro['pixel']
        x0, y0 = stage_of(ro)
        h, w = img.shape
        out = []
        for c in detect_blobs(img, pix, block=32, blur=1, k=8.0, min_diam_px=4.0):
            dS = stage_delta(Jn, pix, (c['u'] - (w - 1) / 2, c['v'] - (h - 1) / 2))
            c['sx'], c['sy'] = x0 + dS[0], y0 + dS[1]
            c['frame_pixel'] = pix
            out.append(c)
        return out

    def reset_geometry(self, sc, shift):
        """tilt, rot, srot, beam shift -> 0, full frame, focus = stage working distance (previous_work v5_3:609-632
        and practice_particle.py:287-298, which worked live). Flat, unrotated stage: focus is the same over the field
        and pixel -> stage is one subtraction; focus at wd avoids surveying ~0.4 mm out of focus."""
        base = {k: 0.0 for k in ('tilt', 'rot', 'srot', 'stageT', 'stageR') if sc.has(k)
                and abs(float(sc.cur.get(k) or 0.0)) > 1e-9}
        base.update(shift)
        for k, v in (('reduced', False), ('tvScan', False)):
            if sc.has(k) and sc.cur.get(k) != v:
                base[k] = v
        if base:
            self.log(f'  geometry reset (v5_3 recipe): {base}')
            sc.set(**base)
            self.sess.wait(0.4)
        ro = self.sess.readouts()
        wd = (ro.get('stage') or {}).get('wd')            # read AFTER the tilt/rot reset
        if wd and sc.has('focus'):
            base['focus'] = sc.clip('focus', float(wd))
            sc.set(focus=base['focus'])
            ro = self.sess.wait(0.2)['readouts']
        self.wd = (ro.get('stage') or {}).get('wd') or self.wd
        self.summary['geometry_reset'] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in base.items()}
        self.log(f"  stage now tilt {(ro.get('stage') or {}).get('tilt')}, rot {(ro.get('stage') or {}).get('rot')}, "
                 f"focus {ro.get('focus')}")
        return ro

    def limit_current(self, sc):
        """After the gun alignment the probe current rose ~24x and the sample charged at the final magnification.
        Like v5_3:791-793: lower the spot by log2(transmission gain) (min 2)."""
        al = self.summary.get('alignment') or {}
        t0 = (al.get('gun') or {}).get('before')
        t1 = (al.get('after') or {}).get('transmission')
        if not (isinstance(t0, (int, float)) and t1 and t0 > 0 and t1 > 2 * t0 and sc.has('spot')):
            return
        sp0 = float(sc.cur.get('spot') or 6)
        # v5_3 rule (spot 6 -> 2 at x24, ~1.8 pA): detection worked live at that current, and the final-stage dose
        # stays well below the level that charged the sample (16.5 pA at spot 6)
        sp = sc.clip('spot', max(2.0, sp0 - round(math.log2(t1 / t0))))
        if sp != sp0:
            sc.set(spot=sp)
            ro = self.sess.wait(0.2)['readouts']
            self.probe_current = ro.get('probeCurrent')
            self.log(f"  spot {sp0:.0f} -> {sp:.0f} (transmission x{t1 / t0:.0f}): probe current {ro.get('probeCurrent')}")
            self.summary['spot_change'] = dict(before=sp0, after=sp, probe_current=ro.get('probeCurrent'))

    def align_column(self, sc):
        """Gun (gtX/gtY, gsX/gsY -> max gunTransmission) and aperture (apX/apY -> zero wobble swing) by hand."""
        try:
            from proposals import align_column as AC
        except ImportError as e:
            self.warn(f'alignment module missing ({e}); column left as found')
            return
        self.rec.phase = 'align'
        out = {}
        try:
            out['gun'] = AC.align_gun(sc, log=self.log)
            self.phase('align-gun')
            out['aperture'] = AC.align_aperture(sc, log=self.log)
            self.phase('align-aperture')
        except Stop:
            raise
        except Exception as e:                      # noqa: BLE001 - alignment is an improvement, not a requirement
            self.warn(f'column alignment failed part-way ({type(e).__name__}: {e}); continuing')
        try:
            ro = self.sess.readouts()
            out['after'] = dict(transmission=AC.transmission(ro), wobble_px=AC.panel_px(ro, 'apMeta'),
                                probe_current=ro.get('probeCurrent'))
            self.probe_current = ro.get('probeCurrent')
            self.log(f"  column after alignment: {out['after']}")
        except Exception:                           # noqa: BLE001
            pass
        self.summary['alignment'] = out

    def check_exposure(self, sc, img, ro=None, tries=3):
        """Contrast/brightness by hand. After the gun alignment the signal can rise ~20x, so clipping is likely:
        lower contrast (white clipping) or raise brightness (black clipping) and re-acquire, up to ``tries`` times.
        Returns the (possibly new) frame and read-outs."""
        for i in range(tries + 1):
            hi, lo = float((img >= 65000).mean()), float((img <= 300).mean())
            p1, p99 = np.percentile(img, (1, 99))
            self.summary['exposure'] = dict(sat_hi=hi, sat_lo=lo, p1=float(p1), p99=float(p99), adjustments=i)
            fix = {}
            if hi > 0.02 and sc.has('contrast'):
                c0 = float(sc.cur.get('contrast'))
                lo_, hi_ = sc.lim('contrast')
                span = (hi_ - lo_) if None not in (lo_, hi_) else 1.0
                fix['contrast'] = c0 - (0.15 if hi > 0.2 else 0.08) * span
                if lo > 0.02 and sc.has('brightness'):
                    b0 = float(sc.cur.get('brightness'))
                    blo, bhi = sc.lim('brightness')
                    fix['brightness'] = b0 + 0.08 * ((bhi - blo) if None not in (blo, bhi) else 1.0)
            elif lo > 0.10 and sc.has('brightness'):
                b0 = float(sc.cur.get('brightness'))
                blo, bhi = sc.lim('brightness')
                fix['brightness'] = b0 + 0.08 * ((bhi - blo) if None not in (blo, bhi) else 1.0)
            if not fix or i == tries:
                break
            before = {k: sc.cur.get(k) for k in fix}
            sc.set(**fix)
            self.warn(f'image clipped ({hi:.0%} white, {lo:.0%} black): {before} -> '
                      f'{ {k: sc.cur.get(k) for k in fix} }')
            img, ro = sc.frame()
        if p99 - p1 < 0.05 * FULL:
            self.warn(f'very low image contrast (p1..p99 = {p1:.0f}..{p99:.0f}); detection relies on noise statistics')
        return img, ro

    def rank(self, sc, cands, frames_by_stage):
        """Merge and rank survey candidates: particle-likeness scored on the real survey pixels (proposals/rank_real),
        falling back to the population re-rank + pattern penalty."""
        merged = self.in_stage_range(sc, merge_candidates(cands))
        try:
            from proposals import rank_real as RR
            merged = RR.rescore_merged(merged, frames_by_stage)
            merged = post_rank(merged)
            self.summary['ranking'] = 'rank_real'
        except Exception as e:                      # noqa: BLE001
            self.warn(f'rank_real unavailable ({type(e).__name__}: {e}); using the population re-rank')
            merged = penalise_pattern(self.SD.rerank_population(merged))
            self.summary['ranking'] = 'population'
        return merged

    def check_mapping_by_overlap(self, cands, Jn, priors):
        """The same object seen in two overlapping survey frames must land on one stage position. Count such
        cross-frame coincidences for the current mapping and for every prior variant; switch if another explains
        clearly more. (Live: the srot.tilt mapping without the stage rotation scattered one dot over 3 positions.)"""
        def coincidences(J):
            pts = []
            for c in cands:
                if c.get('border'):
                    continue
                d = stage_delta(J, c['frame_pixel'], (c['u'] - 511.5, c['v'] - 383.5))
                pts.append((c['fx'] + d[0], c['fy'] + d[1], (c['fx'], c['fy']), c['diam_m']))
            n = 0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    a, b = pts[i], pts[j]
                    if a[2] != b[2] and abs(a[3] - b[3]) < 0.4 * max(a[3], b[3]) and \
                            math.hypot(a[0] - b[0], a[1] - b[1]) < max(0.5 * max(a[3], b[3]), 6e-6):
                        n += 1
            return n
        cur = coincidences(Jn)
        best = (cur, 'current', Jn)
        table = {'current': cur}
        for name, J, w in priors[:12]:
            n = coincidences(J)
            table[name] = n
            if n > best[0]:
                best = (n, name, J)
        self.summary['mapping_overlap'] = dict(table=table, chosen=best[1])
        self.log(f'  mapping overlap check (cross-frame coincidences): {table}')
        if best[1] != 'current' and best[0] >= max(cur + 2, 1.5 * cur):
            self.warn(f'survey mapping switched to {best[1]} ({best[0]} vs {cur} coincidences between overlapping frames)')
            Jn = np.asarray(best[2], float)
            for c in cands:
                d = stage_delta(Jn, c['frame_pixel'], (c['u'] - 511.5, c['v'] - 383.5))
                c['sx'], c['sy'] = c['fx'] + d[0], c['fy'] + d[1]
        return Jn

    def frame_candidates_v2(self, img, ro, Jn):
        """Detections of one (slow) survey frame with stage coordinates; keeps the frame stage for the zoom ladder."""
        pix = ro['pixel']
        x0, y0 = stage_of(ro)
        h, w = img.shape
        out = []
        for c in self.SD.detect_on_res(img, pix, self.SD.res_step(self.scope.cur.get('res'))):
            dS = stage_delta(Jn, pix, (c['u'] - (w - 1) / 2, c['v'] - (h - 1) / 2))
            c.update(sx=x0 + dS[0], sy=y0 + dS[1], fx=x0, fy=y0, frame_pixel=pix)
            out.append(c)
        return out

    @staticmethod
    def in_stage_range(sc, cands, margin=20e-6):
        """Drop candidates whose centring position is outside the stage range (they cannot be the answer)."""
        xr, yr = sc.lim('stageX'), sc.lim('stageY')
        keep = []
        for c in cands:
            ok = all(lo is None or v >= lo - margin for v, lo in ((c['sx'], xr[0]), (c['sy'], yr[0])))
            ok = ok and all(hi is None or v <= hi + margin for v, hi in ((c['sx'], xr[1]), (c['sy'], yr[1])))
            if ok:
                keep.append(c)
        return keep

    def refocus_cb(self, scope, img, ro):
        """Refocus on the particle nearest the centre during the zoom (fast frames); returns a fresh frame."""
        b = self.measure_locked(img, ro, ((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2), 0.3 * min(img.shape))
        if b is None:
            self.log('  refocus skipped: no particle of the expected size near the centre')
            return None
        uv, dpx = (b['u'], b['v']), b['diam_px']
        ph = self.rec.phase
        self.rec.phase = ph + '-refocus'
        self.rec.begin_sweep(f"refocus {ro['mag']:.0f}x")
        # step ~100 px of defocus blur scale: ~20 um at 625x (300 x pixel = 60 um was too coarse there)
        fr = self.FO.fine_focus_on_candidate(scope, uv, dpx, img, self.wd, pixel=ro['pixel'], log=self.log,
                                             step=float(np.clip(100 * ro['pixel'], 5e-6, 0.1e-3)),
                                             n_refine=1, after=dict(reduced=False))
        self.rec.end_sweep(fr, (fr.get('region') or {}).get('box'))
        self.rec.phase = ph
        self.summary.setdefault('refocus', []).append(dict(mag=ro['mag'], focus=fr['focus'], status=fr['status'],
                                                           informative=fr['informative'], curve=fr.get('curve')))
        return scope.frame()

    def measure_locked(self, img, ro, uv, search_px, diam_m=None, polarity=None):
        """Particle near ``uv`` whose size stays within 0.35-3x the candidate's size (no zooming onto specks)."""
        d0, pol = getattr(self, '_cand_diam', None), getattr(self, '_cand_pol', None) or polarity
        ZF = _zoom_final()
        if ZF is not None:
            st = self.SD.res_step(self.scope.cur.get('res', '1024x768')) if self.scope.has('res') else 1
            b = ZF.measure_v2(img, ro, uv, search_px, d0, pol, st, size_lock=(0.35, 3.0))
            if b is None and getattr(self, '_final_stage', False):
                # live 114422: a centred, clearly visible particle at peak z 3.8 (charging streaks inflate the
                # noise) was rejected at peak_min 4; near the known position a lower threshold is safe
                b = ZF.measure_v2(img, ro, uv, min(search_px, 0.3 * min(img.shape)), d0, pol, st,
                                  size_lock=(0.5, 2.0), peak_min=3.0)
        else:
            b = self.MZ.default_measure(img, ro, uv, search_px, d0, pol)
        rejected = b is not None and d0 and not (0.35 < b['diam_m'] / d0 < 3.0)
        marks = [dict(kind='cross', u=uv[0], v=uv[1], color=(0, 200, 255), label='predicted'),
                 dict(kind='circle', u=uv[0], v=uv[1], r=search_px, color=(90, 90, 255), w=1)]
        if b is not None:
            marks.append(dict(kind='circle', u=b['u'], v=b['v'], r=b['diam_px'] / 2,
                              color=(255, 60, 60) if rejected else (0, 255, 0),
                              label=f"{b['diam_m'] * 1e6:.1f}um" + (' REJECTED size' if rejected else '')))
        self.rec.annotate(img, marks, 'found' if (b is not None and not rejected) else 'LOST')
        if rejected:
            return None
        if b is not None and b.get('diam_m') and b.get('diam_px', 0) >= 12 and not getattr(self, '_final_stage', False):
            # the next zoom step expects the size measured here (better resolved than the survey's)
            self._cand_diam = float(b['diam_m'])
        return b

    def ladder(self, sc, start_frame, cand, Jn, **kw):
        info = getattr(self, 'map_info', {}) or {}
        self._cand_diam, self._cand_pol = cand.get('diam_m'), cand.get('polarity')
        first = kw.pop('first_set', None)
        ZF = _zoom_final()
        zsc = sc
        if ZF is not None and cand.get('diam_m'):
            # every mag change also sets a scan (res, dwell) with enough dose on the particle; fresh frames only
            zsc = ZF.ZoomScope(sc, cand['diam_m'], self.K, probe_current=getattr(self, 'probe_current', None),
                               log=self.log)
            first = None
        img, ro, b, Jn, trace = self.MZ.zoom_ladder(
            zsc, start_frame, cand, Jn, log=self.log, K=self.K, alternates=info.get('alternates', ()),
            measure=self.measure_locked,
            map_err=kw.pop('map_err', 0.04 if info.get('verified') else None), refocus=None,
            refocus_ratio=kw.pop('refocus_ratio', REFOCUS_RATIO), first_set=first, **kw)
        self.traces.append(trace)
        return img, ro, b, Jn, trace

    def verify_v2(self, sc, merged, Jn):
        top = [c for c in merged if not c['border']][:3] or merged[:3]
        # the first confirmed (round) candidate wins; the next ones are only visited when one is rejected
        to_check = top[:3]
        verified = []
        first = dict(self.fast_kw)
        for c in to_check:
            self.log(f"verify candidate ({_um(c['sx'])}, {_um(c['sy'])}) um, d {c['diam_m'] * 1e6:.1f} um")
            img, ro, b, Jn2, trace = self.ladder(sc, None, c, Jn, stop_px=35, final_px=FINAL_PX, first_set=first)
            first = None
            fin = trace[-1]
            if fin.get('lost_at') is not None:
                b = None
            if b is None:
                self.log(f"  not confirmed (lost at {fin.get('lost_at')})")
                continue
            if b['diam_m'] < 0.4 * c['diam_m']:
                # the survey (1.24 um px, noisy) overestimates small particles: live 121027 11.4 -> 4.0 um was the
                # real particle. Only a note; the ranking (size, contrast, seen) decides.
                self.log(f"  note: zoomed size {b['diam_m'] * 1e6:.1f} um vs survey {c['diam_m'] * 1e6:.1f} um")
            # live 18:00: after a 'widened search' the ladder jumped from a 7.3 um object to a 2 um speck and
            # confirmed the speck. The same particle cannot shrink 2x+ during the zoom: treat as a jump / lost.
            ds = [t.get('diam_um') for t in trace if t.get('diam_um')]
            if ds and b['diam_m'] * 1e6 < 0.45 * max(ds):
                self.log(f"  rejected: size jumped during the zoom ({max(ds):.1f} -> {b['diam_m'] * 1e6:.1f} um): "
                         f"the ladder switched to another object")
                continue
            Jn = Jn2
            if float(b.get('aspect') or 1.0) > 1.5:
                # live 132738: a rectangular pattern pad measured aspect 1.9-2.1 at the zoom; particles 1.0-1.2
                self.log(f"  rejected: elongated (aspect {float(b['aspect']):.2f} > 1.5, a pattern feature, not a "
                         f"loose particle)")
                continue
            try:                                       # X / + fiducials are hollow (solidity 0.3-0.5), particles 0.8-0.94
                from proposals.rank_real import local_shape as _ls
                ls = _ls(box_blur(np.asarray(img, float), 1), b['u'], b['v'], max(b['diam_px'] / 2, 2.0),
                         1.0 if b.get('polarity', 'bright') == 'bright' else -1.0)
            except Exception:                          # noqa: BLE001
                ls = None
            if ls is not None and 0.45 <= ls['sol'] < 0.70:
                # live 18:00: solidity 0.54 measured on a fast 256x192 ladder frame rejected a likely particle
                # (crosses read 0.3-0.5). Borderline: re-measure on one SLOW full-res frame before deciding.
                try:
                    sc.set(res='1024x768', dwell=float(sc.clip('dwell', 1.8e-6)))
                    img_s, ro_s = sc.frame()
                    ls2 = _ls(box_blur(np.asarray(img_s, float), 1), b['u'], b['v'], max(b['diam_px'] / 2, 2.0),
                              1.0 if b.get('polarity', 'bright') == 'bright' else -1.0)
                    self.log(f"  solidity {ls['sol']:.2f} borderline on the fast frame -> slow frame: {ls2['sol']:.2f}")
                    ls = ls2
                except Exception as e:                 # noqa: BLE001
                    self.log(f'  slow solidity re-check failed ({type(e).__name__}: {e})')
            if ls is not None and ls['sol'] < 0.55:
                self.log(f"  rejected: cross-shaped (solidity {ls['sol']:.2f} < 0.55, a fiducial mark, not a "
                         f"loose particle)")
                continue
            self.log(f"  confirmed at {ro['mag']:.0f}x: {b['polarity']} {b['diam_m'] * 1e6:.2f} um = {b['diam_px']:.0f} px, "
                     f"score {b['score']:.2f}")
            verified.append(dict(cand=c, img=img, ro=ro, blob=b, Jn=Jn2, trace=trace))
            break                                      # first confirmed candidate: stop (time)
        if not verified:
            raise Stop('no candidate stayed in view during the zoom ladder (see the ladder log lines)')
        last = verified[-1]
        verified.sort(key=lambda e: -e['blob']['score'])
        best = verified[0]
        competing = [dict(sx=e['cand']['sx'], sy=e['cand']['sy'], ratio=e['blob']['score'] / max(best['blob']['score'], 1e-9),
                          diam_m=e['blob']['diam_m'], polarity=e['blob']['polarity'])
                     for e in verified[1:] if e['blob']['score'] > 0.7 * best['blob']['score']
                     and e['blob']['diam_m'] >= 0.8 * best['blob']['diam_m']]
        self.summary['verified'] = [dict(sx=e['cand']['sx'], sy=e['cand']['sy'], **_clean(e['blob'])) for e in verified]
        self.summary['competing'] = competing
        nxt = [c for c in to_check if c is not best['cand']]
        # the task asks for THE large particle: a clearly smaller look-alike (< 80 % of the size) is not a competitor
        if nxt and nxt[0]['score'] > 0.7 * best['cand']['score'] \
                and nxt[0]['diam_m'] >= 0.8 * best['cand']['diam_m']:
            competing.append(dict(sx=nxt[0]['sx'], sy=nxt[0]['sy'], ratio=nxt[0]['score'] / best['cand']['score'],
                                  diam_m=nxt[0]['diam_m'], polarity=nxt[0]['polarity'], note='survey score, not visited'))
        self.summary['competing'] = competing
        if competing:
            self.warn(f'{len(competing)} competing candidate(s) within 70 % of the best score: no answer will be sent')
        best['here'] = best is last
        return best

    def final_zoom(self, sc, target):
        b, ro = target['blob'], target['ro']
        last = next((e for e in reversed(target['trace']) if e.get('found') and 'offset_px' in e
                     and not e.get('final')), None)
        m_fin = self.K / (1024 * b['diam_m'] / FINAL_PX)
        if target.get('here') and last is not None and last.get('offset_px', 99) <= 3.0 \
                and m_fin <= 1.12 * float(ro['mag']):
            # verify stopped centred (<= 3 px) at the final size (the ladder's own 12 % rule): one more centring
            # frame here repeated the same position (live 122955: 1024x -> 1024x, offset 0.9 -> 1.0 px)
            self.log(f"  final zoom: verify ended centred at {ro['mag']:.0f}x ({b['diam_px']:.0f} px, offset "
                     f"{last['offset_px']:.1f} px): no extra step")
            trace = target['trace']
            self.summary['zoom_trace'] = [{k: v for k, v in e.items() if k != 'Jn'} for e in trace]
            self.summary['in_view_through_zoom'] = bool(trace[-1].get('lost_at') is None)
            steps = [e for e in trace if e.get('found') and 'miss_px' in e]
            good = [e for e in steps if e['miss_px'] <= max(15.0, 0.1 * e['search_px'])]
            self.summary['mapping_particle'] = dict(ok=bool(self.map_info.get('verified') or len(good) >= 2),
                                                    Jn=np.asarray(target['Jn']).tolist(),
                                                    steps_predicted_well=len(good), steps=len(steps))
            return target['img'], ro, b, np.asarray(target['Jn'], float)
        if target.get('here'):
            img, ro, b2, Jn, trace = self.ladder(sc, (target['img'], ro), b, target['Jn'], final_px=FINAL_PX)
        else:                                          # go back to the best candidate from where it was confirmed
            x, y = stage_of(ro)
            cand = dict(b, fx=x, fy=y, frame_pixel=ro['pixel'])
            img, ro, b2, Jn, trace = self.ladder(sc, None, cand, target['Jn'], final_px=FINAL_PX)
        fin = trace[-1]
        if fin.get('lost_at') is not None:
            b2 = None                                  # lost during the zoom: do not focus on empty background
        self.summary['zoom_trace'] = [{k: v for k, v in e.items() if k != 'Jn'} for e in trace]
        self.summary['in_view_through_zoom'] = bool(b2 is not None and fin.get('lost_at') is None
                                                    and all(t[-1].get('lost_at') is None for t in self.traces
                                                            if t is trace or t is target['trace']))
        if b2 is None:
            raise Stop(f"particle lost in the final zoom (lost at {fin.get('lost_at')})")
        steps = [e for t in (target['trace'], trace) for e in t if e.get('found') and 'miss_px' in e]
        good = [e for e in steps if e['miss_px'] <= max(15.0, 0.1 * e['search_px'])]
        self.summary['mapping_particle'] = dict(ok=bool(self.map_info.get('verified') or len(good) >= 2),
                                                Jn=np.asarray(Jn).tolist(), steps_predicted_well=len(good),
                                                steps=len(steps))
        return img, ro, b2, np.asarray(Jn, float)

    def verify_candidates(self, sc, merged, Jn):
        """Visit the best candidates at higher magnification; return the confirmed target or Stop."""
        top = [c for c in merged if not c['border']][:3] or merged[:3]
        to_check = [top[0]]
        if len(top) > 1 and top[1]['score'] > 0.5 * top[0]['score']:
            to_check.append(top[1])
        if len(top) > 2 and top[2]['score'] > 0.5 * top[0]['score']:
            to_check.append(top[2])
        verified = []
        for c in to_check:
            mag = self.mag_for(c['diam_m'], 60, floor=sc.cur.get('mag', 100) * 2)
            sc.set(stageX=c['sx'], stageY=c['sy'], mag=mag)
            img, ro = sc.frame()
            pix = ro['pixel']
            unc_px = (3 * c['frame_pixel'] + 0.03 * 400 * c['frame_pixel']) / pix
            b = measure_particle(img, pix, c['diam_m'], polarity=None, search_px=max(80, min(unc_px, 380)))
            if b is None:
                self.log(f"  candidate ({_um(c['sx'])}, {_um(c['sy'])}) um at {ro['mag']:.0f}x: not found")
                continue
            b['score_v'] = b['score']
            self.log(f"  candidate ({_um(c['sx'])}, {_um(c['sy'])}) um at {ro['mag']:.0f}x: {b['polarity']} blob "
                     f"{b['diam_m'] * 1e6:.1f} um ({b['diam_px']:.0f} px), fill {b['fill']:.2f}, aspect "
                     f"{b['aspect']:.2f}, busy {b['ann_frac']:.2f}, offset {math.hypot(b['dx'], b['dy']):.0f} px, "
                     f"score {b['score']:.2f}")
            verified.append(dict(cand=c, img=img, ro=ro, blob=b))
        if not verified:
            raise Stop('no candidate confirmed at higher magnification')
        last_visited = verified[-1]
        verified.sort(key=lambda e: -e['blob']['score'])
        best = verified[0]
        competing = []
        for e in verified[1:]:
            ratio = e['blob']['score'] / max(best['blob']['score'], 1e-9)
            if ratio > 0.7:
                competing.append(dict(sx=e['cand']['sx'], sy=e['cand']['sy'], ratio=ratio,
                                      diam_m=e['blob']['diam_m'], polarity=e['blob']['polarity']))
        self.summary['verified'] = [dict(sx=e['cand']['sx'], sy=e['cand']['sy'], **_clean(e['blob']))
                                    for e in verified]
        self.summary['competing'] = competing
        if competing:
            self.warn(f'{len(competing)} competing candidate(s) within 70 % of the best score: no answer will be sent')
        if best is not last_visited or last_visited['cand'] is not to_check[-1]:
            # the stage stands on another candidate: go back to the best one
            sc.set(stageX=best['cand']['sx'], stageY=best['cand']['sy'], mag=best['ro']['mag'])
            img, ro = sc.frame()
            b = measure_particle(img, ro['pixel'], best['blob']['diam_m'], polarity=best['blob']['polarity'])
            if b is None:
                raise Stop('could not re-find the best candidate')
            best.update(img=img, ro=ro, blob=b)
        return best

    def mag_for(self, diam_m, px_across, floor=None):
        """Magnification at which a particle of ``diam_m`` spans ``px_across`` pixels."""
        pix = diam_m / px_across
        mag = self.K / (1024 * pix)
        lo, hi = self.scope.lim('mag')
        if floor:
            mag = max(mag, floor)
        if hi:
            mag = min(mag, hi)
        if lo:
            mag = max(mag, lo)
        return float(mag)

    def measure_here(self, ro, polarity, diam_m):
        return lambda img, ro_, uv=None: measure_particle(img, ro_['pixel'], diam_m, expect_uv=uv, polarity=polarity)

    def centre(self, sc, img, ro, b, Jn, tol_px=2.0, max_iter=3):
        """Move the particle to the image centre; verify each move reduces the offset."""
        hist = []
        for it in range(max_iter):
            off = math.hypot(b['dx'], b['dy'])
            hist.append(off)
            if off <= tol_px:
                break
            x, y = stage_of(ro)
            dS = stage_delta(Jn, ro['pixel'], (b['dx'], b['dy']))
            sc.set(stageX=x + dS[0], stageY=y + dS[1])
            img2, ro2 = sc.frame()
            b2 = measure_particle(img2, ro2['pixel'], b['diam_m'], polarity=b['polarity'])
            if b2 is None:
                raise Stop('particle lost after a centring move')
            off2 = math.hypot(b2['dx'], b2['dy'])
            if off2 > max(0.6 * off, tol_px * 1.5):
                self.warn(f'centring move did not reduce the offset enough ({off:.1f} -> {off2:.1f} px)')
            img, ro, b = img2, ro2, b2
        hist.append(math.hypot(b['dx'], b['dy']))
        return img, ro, b, hist

    def zoom_and_centre(self, sc, target, Jn):
        img, ro, b = target['img'], target['ro'], target['blob']
        diam = b['diam_m']
        pol = b['polarity']
        # 4a. re-measure the mapping on the particle itself (precision moves need it)
        img, ro, b, h0 = self.centre(sc, img, ro, b, Jn, tol_px=6.0, max_iter=2)
        Jn, last, info = calibrate_on_particle(sc, ro, b, Jn, log=self.log,
                                               measure=lambda im, r_, uv: measure_particle(
                                                   im, r_['pixel'], diam, expect_uv=uv, polarity=pol))
        self.summary['mapping_particle'] = info
        if last is not None:
            img, ro, b = last
        img, ro, b, h1 = self.centre(sc, img, ro, b, Jn, tol_px=2.0)
        self.summary['centring_verify_mag'] = h0 + h1
        # 4b. zoom in stages
        final_px = float(np.clip(250, MIN_SIZE_PX * 3, 0.42 * 768))
        m_final = self.mag_for(b['diam_m'], final_px)
        m_now = ro['mag']
        mags = []
        if m_final / m_now > 5:
            mags.append(math.sqrt(m_final * m_now))
        if m_final > m_now * 1.05:
            mags.append(m_final)
        for m in mags:
            sc.set(mag=m)
            img, ro = sc.frame()
            b2 = measure_particle(img, ro['pixel'], b['diam_m'], polarity=pol)
            if b2 is None:
                raise Stop(f'particle lost when zooming to {m:.0f}x')
            img, ro, b, hz = self.centre(sc, img, ro, b2, Jn, tol_px=2.0)
            self.log(f"  {ro['mag']:.0f}x: particle {b['diam_m'] * 1e6:.2f} um = {b['diam_px']:.0f} px, "
                     f"offsets {['%.1f' % v for v in hz]} px")
        return img, ro, b, Jn

    def finish(self, sc, img, ro, b, Jn):
        """Final stage at ~FINAL_PX: one focus + stig routine on the particle (``final_focus``, <= ~32 sets, no
        column prior), then final_lock (answer from the pre-move frame, one checked move, move back if lost)."""
        pol = b['polarity']
        self._final_stage = True                       # size locked to the zoomed measurement, lenient re-detection
        self._cand_diam, self._cand_pol = b['diam_m'], pol
        img, ro, bb = self._find_now(sc, b)
        if bb is None:
            bb = b
        self.rec.phase = 'final-focus'
        fr = self.final_focus(sc, bb, ro)
        self.phase('fine focus', guard=False)
        # the focus / stig change can move the image (off-axis aperture): re-find before the lock
        img, ro, bb2 = self._find_now(sc, bb)
        if bb2 is not None:
            bb = bb2
        ZF = _zoom_final()
        if ZF is None:
            raise Stop('zoom_final module missing')
        self.rec.phase = 'final-lock'
        img, ro, b2, info = ZF.final_lock(sc, bb, Jn, None, self.measure_locked, log=self.log, tol_px=1.5,
                                          max_iter=3, scan_kw=None)
        self.summary['final_lock'] = {k: v for k, v in info.items()}
        self.log(f"  final lock: {info.get('note')}, moved {info.get('moved')}, spread {info.get('answer_spread_m')}")
        if b2 is None:
            raise Stop(f"particle not found after the final focus ({info.get('note')})")
        q = fr.get('best_q')
        return self.final_checks(sc, img, ro, b2, Jn, q if isinstance(q, float) and np.isfinite(q) else 1e-30, None)

    def final_scan(self, sc, pixel):
        """Medium frames for the final focus: 1024x768 when the dose per pixel stays < 8e-5 C/m^2 (charging
        started at ~4e-4 live, none at 5e-5), else 512x384; dwell such that a frame takes >= ~0.45 s (operator:
        never faster than 0.4 s/frame) without exceeding the dose limit. Returns only the changed controls."""
        cur_a = float(getattr(self, 'probe_current', None) or self.sess.readouts().get('probeCurrent') or 2e-12)
        scan = {}
        if sc.has('res'):
            for res, st in (('1024x768', 1), ('512x384', 2)):
                dw = 0.45 / (1.1 * (1024 // st) * (768 // st))
                if cur_a * dw / (st * pixel) ** 2 < 8e-5 or st == 2:
                    scan['res'] = res
                    break
        else:
            st, dw = 1, 0.5e-6
        if sc.has('dwell'):
            dmax = 8e-5 * (st * pixel) ** 2 / max(cur_a, 1e-15)
            scan['dwell'] = sc.clip('dwell', float(min(dw, max(dmax, 0.2e-6))))
        self.log(f"  final focus scan {scan} (probe {cur_a * 1e12:.1f} pA, pixel {pixel * 1e9:.0f} nm)")
        return {k: v for k, v in scan.items() if sc.cur.get(k) != v}, st

    def stig_on_particle(self, sc, bb, pixel, st, px_target=50.0):
        """Coarse-to-fine stigmator + focus on the particle at a moderate magnification (port of
        hunt_gap_particle.stig_on_mass, which worked live). The round particle has edges in every direction, so it is
        a valid stig target when it spans ~30-80 px. Live: fine_focus never returned 'ok' (low SNR) and the +-0.3
        brackets at the final mag ended near 0 while the column needed stigX ~ -0.6. Sequence: focus bracket ->
        stigX, stigY coarse (0, +-0.3, +-0.6, +-0.9 rel. to current) -> +-0.1 fine passes -> half-step focus bracket.
        A flat (noise-only) curve keeps the old value. Frames: n_avg=1 on the >= 0.45 s final_scan.
        Returns None when skipped / failed (charging, particle lost): the caller then uses the old path."""
        import hunt_common as HC
        dpx0 = float(bb['diam_px'])
        m0 = float(sc.cur.get('mag'))
        uv0 = (float(bb['u']), float(bb['v']))
        scan0 = {k: sc.cur.get(k) for k in ('res', 'dwell') if sc.has(k)}
        same = 30.0 <= dpx0 <= 80.0
        m = m0 if same else sc.clip('mag', m0 * px_target / max(dpx0, 1.0))
        same = same or abs(m / m0 - 1.0) < 0.1
        out = dict(mag=float(m), same_mag=bool(same), ok=False)

        def back():
            if not same:
                sc.set(mag=m0, **{k: v for k, v in scan0.items() if v is not None})
        if not same:
            sc.set(mag=m)
            pix = pixel * m0 / m
            scan, st = self.final_scan(sc, pix)
            if scan:
                sc.set(**scan)
        else:
            pix = pixel
        img, ro = sc.frame()
        h, w = np.shape(img)
        c = ((w - 1) / 2, (h - 1) / 2)
        uv = (c[0] + (uv0[0] - c[0]) * m / m0, c[1] + (uv0[1] - c[1]) * m / m0)
        b = self.measure_locked(img, ro, uv, max(40.0, 0.6 * dpx0 * m / m0 + 20))
        if b is None or ro.get('charging'):
            self.warn(f"stig on particle at {m:.0f}x: {'charging' if b is not None else 'particle not found'}: "
                      f"skipped (old final-focus path)")
            back()
            out['note'] = 'charging' if b is not None else 'lost'
            self.summary['stig_on_particle'] = out
            return None
        dpx = float(b['diam_px'])
        half = max(2.0 * dpx, 50.0)
        met = iso_metric((b['u'] - half, b['v'] - half, b['u'] + half, b['v'] + half), st)
        dstep = HC.depth_step(pix * st)
        out['focus0'] = HC.focus_bracket(sc, met, step=dstep, n_each_side=2, n_avg=1, log=self.log, max_extend=1,
                                         max_widen=0, max_frames=8)

        def score():
            im, r_ = sc.frame()
            v = met(im, r_)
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
                sc.set(**{ax: sc.clip(ax, c0)})        # flat / noise-only: never throw the stig to a random edge
                self.log(f'  {ax} sweep: flat curve -> kept {c0:+.3f}')
                return dict(best=c0, curve=[[float(x), float(y)] for x, y in pts], flat=True)
            ys = np.where(fin, ys, -np.inf)
            i = int(np.argmax(ys))
            best = float(xs[i])
            if 0 < i < len(xs) - 1 and np.all(np.isfinite(ys[i - 1:i + 2])):
                a, b_, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
                if a < 0:
                    best = float(np.clip(-b_ / (2 * a), xs[i - 1], xs[i + 1]))
            sc.set(**{ax: sc.clip(ax, best)})
            self.log(f'  {ax} sweep: best {best:+.3f}; curve ' + ' '.join(f'{x:+.2f}:{y:.4g}' for x, y in pts))
            return dict(best=best, curve=[[float(x), float(y)] for x, y in pts])
        coarse = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
        fine = (-0.1, 0.0, 0.1)
        out['stigX'] = sweep('stigX', coarse)
        out['stigY'] = sweep('stigY', coarse)
        out['stigX_fine'] = sweep('stigX', fine)
        out['stigY_fine'] = sweep('stigY', fine)
        out['focus1'] = HC.focus_bracket(sc, met, step=0.5 * dstep, n_each_side=2, n_avg=1, log=self.log,
                                         max_extend=1, max_widen=0, max_frames=7)
        out['stig'] = [sc.cur.get('stigX'), sc.cur.get('stigY')]
        out['ok'] = True
        self.log(f"  stig on particle at {m:.0f}x ({dpx:.0f} px): stig {out['stig']}, focus {sc.cur.get('focus')}")
        back()
        self.summary['stig_on_particle'] = {k: (v if not isinstance(v, dict) or k.startswith('stig') else
                                                 {kk: v.get(kk) for kk in ('best', 'status')}) for k, v in out.items()}
        return out

    def final_focus(self, sc, bb, ro):
        """Focus + stigmation on the particle. No column-specific prior (start = current focus / stig).

        1. fine_focus.py (blur + astigmatism measured from spectral ratios, ~16 sets): accepted only on status 'ok'
           AND when the result passes the generic sanity check (focus within FOCUS_SANE of the stage wd; a peak
           far from it was an astigmatic line focus in the rejected live runs).
        2. Otherwise brackets with the geometric-mean x/y gradient metric (iso_metric) on the particle ROI, one
           frame per point: focus (+-2 DoF steps, <= 2 edge extensions) -> stigX then stigY (step 0.15, +-2,
           extended only while still rising: covers +-1.2, never widened; flat = stop) -> 3-point focus check.
        """
        import hunt_common as HC
        w0, n0 = self.sess.writes, sc.frames
        pixel = float(ro['pixel'])
        scan, st = self.final_scan(sc, pixel)
        if scan:
            sc.set(**scan)
        uv, dpx = (bb['u'], bb['v']), float(bb['diam_px'])
        out = dict(method=None)
        ff = pre = None
        if sc.has('stigX') and sc.has('stigY'):
            try:
                pre = self.stig_on_particle(sc, bb, pixel, st)
            except Stop:
                raise
            except Exception as e:                                 # noqa: BLE001
                self.warn(f'stig on particle failed ({type(e).__name__}: {e}): old final-focus path')
                pre = None
        if pre is not None:
            # stig set at the moderate mag: at the final mag only a focus bracket (+ a +-0.05 stig check when the
            # stig step ran at another mag) and a 3-point focus check; no fine_focus, no wide stig sweeps
            img, ro2, b2 = self._find_now(sc, bb)
            if b2 is not None:
                uv, dpx = (b2['u'], b2['v']), float(b2['diam_px'])
            half = max(2.0 * dpx, 50.0)
            met = iso_metric((uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half), st)
            dstep = HC.depth_step(pixel)
            f1 = stg = None
            if not pre['same_mag']:
                f1 = HC.focus_bracket(sc, met, step=dstep, n_each_side=2, n_avg=1, log=self.log, max_extend=1,
                                      max_widen=0, max_frames=8)
                s0 = {k: sc.cur.get(k) for k in ('stigX', 'stigY')}
                stg = HC.stig_bracket(sc, met, step=0.05, n_each_side=1, n_avg=1, rounds=1, log=self.log,
                                      max_extend=1, max_widen=0, max_frames=5)
                for p_ in stg.get('passes', []):       # a flat (noise) check keeps the moderate-mag value
                    if p_.get('status') == 'flat' and s0.get(p_.get('key')) is not None:
                        sc.set(**{p_['key']: s0[p_['key']]})
            if pre['same_mag']:      # the stig step's closing half-step focus bracket was on this ROI at this mag
                f2 = pre['focus1']
            else:
                f2 = HC.focus_bracket(sc, met, step=0.5 * dstep, n_each_side=1, n_avg=1, log=self.log,
                                      max_extend=1, max_widen=0, max_frames=5)
            peak = max([c['mean'] for c in f2['curve'] if c['mean'] is not None] or [float('nan')])
            out.update(method='brackets', pre_stig=True, status=f2['status'], focus=sc.cur.get('focus'),
                       stig=[sc.cur.get('stigX'), sc.cur.get('stigY')], best_q=float(peak),
                       focus1=dict(best=f1['best'], status=f1['status']) if f1 else None,
                       stig_passes=[dict(key=p['key'], best=p['best'], status=p['status']) for p in
                                    (stg or {}).get('passes', [])])
        else:
            try:
                import fine_focus as FF                            # noqa: N813
                ff = FF.fine_focus(sc, self.sess, roi_uv=uv, roi_size_px=max(3.0 * dpx, 120.0), log=self.log,
                                   budget_actions=16)
            except Stop:
                raise
            except Exception as e:                                 # noqa: BLE001
                self.warn(f'fine_focus failed ({type(e).__name__}: {e})')
        wd = getattr(self, 'wd', None)
        if isinstance(ff, dict):
            out['ff'] = {k: ff.get(k) for k in ('status', 'focus', 'stigX', 'stigY', 'actions', 'frames',
                                                'pred_sigma_px')}
            sane = not wd or abs(float(ff.get('focus') or 0.0) - float(wd)) <= FOCUS_SANE
            if ff.get('status') == 'ok' and sane:
                out.update(method='fine_focus', status='ok', focus=sc.cur.get('focus'),
                           stig=[sc.cur.get('stigX'), sc.cur.get('stigY')])
            elif ff.get('status') == 'ok':
                self.log(f"  fine_focus 'ok' but focus {(ff['focus'] - wd) * 1e6:+.0f} um from the stage wd "
                         f"(> {FOCUS_SANE * 1e6:.0f}): possible line focus, checking with brackets")
        if out['method'] is None:
            # re-find (fine_focus may have shifted the image), ROI ~ 3 diameters
            img, ro2, b2 = self._find_now(sc, bb)
            if b2 is not None:
                uv, dpx = (b2['u'], b2['v']), float(b2['diam_px'])
            half = max(1.5 * dpx, 40.0)
            met = iso_metric((uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half), st)
            dstep = HC.depth_step(pixel)
            f1 = HC.focus_bracket(sc, met, step=dstep, n_each_side=2, n_avg=1, log=self.log, max_extend=2,
                                  max_widen=0, max_frames=10)
            stg = None
            if sc.has('stigX') and sc.has('stigY'):
                stg = HC.stig_bracket(sc, met, step=0.15, n_each_side=2, n_avg=1, rounds=1, log=self.log,
                                      max_extend=3, max_widen=0, max_frames=10)
            f2 = HC.focus_bracket(sc, met, step=0.5 * dstep, n_each_side=1, n_avg=1, log=self.log, max_extend=1,
                                  max_widen=0, max_frames=5)
            peak = max([c['mean'] for c in f2['curve'] if c['mean'] is not None] or [float('nan')])
            out.update(method='brackets', status=f2['status'], focus=sc.cur.get('focus'),
                       stig=[sc.cur.get('stigX'), sc.cur.get('stigY')], best_q=float(peak),
                       focus1=dict(best=f1['best'], status=f1['status']),
                       stig_passes=[dict(key=p['key'], best=p['best'], status=p['status']) for p in
                                    (stg or {}).get('passes', [])])
        out.update(actions=self.sess.writes - w0, frames=sc.frames - n0,
                   focus_minus_wd_um=(float(out['focus']) - float(wd)) * 1e6 if wd else None)
        self.summary['final_focus_pass'] = out
        self.log(f"  final focus: {out['method']} {out.get('status')}, focus - wd {out['focus_minus_wd_um']}, stig "
                 f"{out.get('stig')}, {out['actions']} sets, {out['frames']} frames")
        return out

    def _find_now(self, sc, b):
        """Fresh frame + the locked particle near its last position (or anywhere central)."""
        img, ro = sc.frame()
        c = ((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2)
        bb = self.measure_locked(img, ro, (b['u'], b['v']), max(40.0, 0.6 * b['diam_px'] + 20)) or \
            self.measure_locked(img, ro, c, 0.4 * min(img.shape))
        return img, ro, bb

    def photo(self, sc, max_wait=40.0):
        """Built-in 'photo' action (slow frame of high quality, ~3.5 s at 1024x768; the operator's space bar):
        press it, wait until the capture has finished, return (img, readouts). None when it is not offered or the
        capture cannot be confirmed. Nothing is written after it, so the submit sees the photo."""
        if 'photo' not in (getattr(sc, 'actions', None) or ()):
            self.log('  photo: action not offered, using live frames')
            return None
        try:
            before = self.sess.readouts()
            sc0 = before.get('scan') or {}
            f0 = sc0.get('frame')
            ft = float(before.get('frameTime') or 1.0)
            last = getattr(sc, '_last_img', None)
            self.sess.act('photo')
            t0 = time.time()
            active, waited, r = False, 0.0, before
            while waited < max_wait:
                w = max(0.35, min(2.0, 0.5 * ft))
                r = (self.sess.wait(w) or {}).get('readouts') or self.sess.readouts()
                waited += w
                scan = r.get('scan') or {}
                if scan.get('capture'):
                    active = True
                    continue
                fr_ = scan.get('frame')
                advanced = f0 is None or fr_ is None or fr_ > f0
                if advanced and (active or scan.get('frozen') or waited >= max(4.0, 1.2 * ft)):
                    break
            else:
                self.warn('photo: capture not confirmed finished')
                return None
            img = np.asarray(self.sess.image()).copy()
            if last is not None and img.shape == np.shape(last) and np.array_equal(img, last):
                self.warn('photo: image unchanged, capture not confirmed')
                return None
            self.log(f"  photo: captured in {time.time() - t0:.1f} s (instrument {waited:.1f} s, frame time "
                     f"{float(r.get('frameTime') or 0):.2f} s, frozen {bool((r.get('scan') or {}).get('frozen'))}, "
                     f"charging {bool(r.get('charging'))})")
            return img, r
        except Exception as e:                          # noqa: BLE001
            self.warn(f'photo failed: {e}')
            return None

    def final_checks(self, sc, img, ro, b, Jn, best_q, rsize):
        pix = ro['pixel']
        x, y = stage_of(ro)
        dS = stage_delta(Jn, pix, (b['dx'], b['dy']))
        ans = (x + dS[0], y + dS[1])
        resid = float(np.hypot(*dS))
        h, w = img.shape
        r_px = 0.5 * b['diam_px']
        in_view = (b['u'] - r_px >= 2 and b['u'] + r_px <= w - 3 and b['v'] - r_px >= 2 and b['v'] + r_px <= h - 3)
        lock = self.summary.get('final_lock') or {}
        fpass = self.summary.get('final_focus_pass') or {}
        if lock.get('ok') and lock.get('answer') is not None and len(lock['answer']) == 2:
            ans = (float(lock['answer'][0]), float(lock['answer'][1]))     # averaged over fresh frames
            resid = float(np.hypot(ans[0] - x, ans[1] - y))
        q_edge = float('nan')
        if hasattr(self.FO, 'particle_edge_sharpness'):
            try:
                q_edge = float(self.FO.particle_edge_sharpness(img, (b['u'], b['v']), b['diam_px']))
            except Exception:                       # noqa: BLE001
                pass
        best_edge = fpass.get('best_q')
        edge = b.get('edge_px', float('nan'))
        # blocking checks: what the task requires (in view, >= 15 px, centred, the particle we verified) + safety
        er = None
        try:
            from proposals import focus_edge as FE
            st_ = self.SD.res_step(sc.cur.get('res', '1024x768')) if sc.has('res') else 1
            vals = []
            ph = self.photo(sc)                        # slow high-quality frame: what the operator's space bar does
            if ph is not None:
                img_p, ro_p = ph
                st_p = self.SD.res_step(sc.cur.get('res', '1024x768')) if sc.has('res') else 1
                e = FE.edge_ratio(img_p, (b['u'], b['v']), b['diam_px'], st_p, b.get('polarity', 'bright'))
                if e is not None:
                    vals.append(e['ratio'])
                    self.log(f"  photo edge ratio {e['ratio']:.3f}")
                if ro_p.get('charging'):
                    sc.charging = True
                try:
                    self.rec.phase = 'photo'
                    self.rec.frame(img_p, ro_p)
                except Exception:                      # noqa: BLE001
                    pass
            else:
                for k in range(3):                     # average 3 frames (free): one frame swings by +-0.1
                    im_k = img if k == 0 else sc.frame()[0]
                    e = FE.edge_ratio(im_k, (b['u'], b['v']), b['diam_px'], st_, b.get('polarity', 'bright'))
                    if e is not None:
                        vals.append(e['ratio'])
            er = float(np.mean(vals)) if vals else None
        except Exception:                           # noqa: BLE001
            pass
        self.summary['final_edge_ratio'] = er
        checks = {
            'in_view': bool(in_view),
            'size_px>=15': b['diam_px'] >= MIN_SIZE_PX,
            'centred<=0.5um': resid <= 0.5e-6 or bool(lock.get('ok')),
            'particle_edge_measurable': bool(np.isfinite(q_edge)) or not hasattr(self.FO, 'particle_edge_sharpness'),
            'not_charging': not getattr(sc, 'charging', False),
            'no_competing': not self.summary.get('competing'),
            'no_alarm': not sc.alarm,
        }
        # edge ratio: logged only (live: 0.65-0.87 accepted, 0.82-0.84 rejected - it does not predict 'sharp')
        self.summary['advisory'] = {'edge_ratio>=0.7': er is not None and er >= 0.7}
        self.summary['checks'] = checks
        self.summary['final'] = dict(stage=[x, y], answer=list(ans), residual_m=resid, mag=ro['mag'], pixel=pix,
                                     diam_m=b['diam_m'], diam_px=b['diam_px'], edge_px=b.get('edge_px'),
                                     sharp_ratio=b.get('sharp'), edge_sharpness=q_edge,
                                     polarity=b['polarity'], focus=ro.get('focus'), Jn=Jn.tolist(),
                                     offset_px=[b['dx'], b['dy']])
        self.final_img, self.final_blob = img, b
        er_s = '-' if er is None else f'{er:.3f}'
        pk_s = f', focus-pass peak {best_edge:.3f}' if isinstance(best_edge, (int, float)) and np.isfinite(best_edge) else ''
        self.log(f"final: {ro['mag']:.0f}x, particle {b['diam_m'] * 1e6:.2f} um = {b['diam_px']:.0f} px, edge ratio "
                 f"{er_s} (gate >= 0.7{pk_s}), residual {resid * 1e6:.2f} um (estimate)")
        self.log(f'answer estimate: x = {ans[0]:.4e} m, y = {ans[1]:.4e} m  ({ans[0] * 1e6:+.2f}, {ans[1] * 1e6:+.2f}) um')
        for k, v in checks.items():
            self.log(f"  check {k:26s} {'ok' if v else 'FAILED'}")
        self.phase('final check', guard=False)
        if self.do_submit:
            if not all(checks.values()):
                self.warn('a final check failed: the practice answer is NOT sent')
            else:
                run = self.run_state()                  # the one server state read before the answer
                used = run.get('actions_used')
                self.summary['actions_before_answer'] = used if used is not None else self.sess.writes
                remaining = PRACTICE_BUDGET['actions'] - self.summary['actions_before_answer']
                if remaining < 1:
                    raise Stop('no action left for the answer')
                r = self.sess.submit(x=float(ans[0]), y=float(ans[1]))
                self.summary['submitted'] = True
                self.summary['verdict'] = r
                self.log(f'PRACTICE answer sent -> {r}')
        return self.summary

    def _quick_reverify(self, sc, shift):
        """Same practice session as a saved earlier run of this script: go back to the saved position and check."""
        rs = self.resume
        self.log(f"resuming session {self.sess.id}: re-checking the saved position {rs['stage']}")
        sc.set(stageX=rs['stage'][0], stageY=rs['stage'][1], mag=rs['mag'], focus=rs['focus'], reduced=False,
               **shift)
        img, ro = sc.frame()
        b = measure_particle(img, ro['pixel'], rs['diam_m'], polarity=rs['polarity'])
        if b is None or not (0.7 < b['diam_m'] / rs['diam_m'] < 1.4):
            self.log('  particle not confirmed at the saved position: running the full search')
            return None
        self.K = ro['hfw'] * ro['mag']
        Jn = np.array(rs['Jn'])
        self.summary['mapping_particle'] = dict(ok=True, Jn=rs['Jn'], method='saved from the same session')
        self.summary['competing'] = rs.get('competing', [])
        img, ro, b, _ = self.centre(sc, img, ro, b, Jn, tol_px=2.0)
        return self.finish(sc, img, ro, b, Jn)


def penalise_pattern(merged):
    """Down-rank repeated structures and non-round blobs.

    Live run 20261217-003625: most top candidates were ~74 um blobs with fill ~0.5 (squares of the pattern rotated
    ~45 deg by the stage rotation), many of the same size; the loose particle is a unique, round blob.
    """
    for c in merged:
        alike = sum(1 for o in merged if o is not c and abs(o['diam_m'] - c['diam_m']) <= 0.2 * c['diam_m'])
        c['n_alike'] = alike
        pat = 1.0 if alike < 2 else 1.0 / (1 + 2 * (alike - 1))
        rnd = float(np.clip((c['fill'] - 0.55) / 0.15, 0.1, 1.0)) * math.exp(-max(0.0, c['aspect'] - 1.3) * 2)
        c['score'] = c['score'] * pat * rnd
    merged.sort(key=lambda c: -c['score'])
    return merged


def merge_candidates(cands):
    """Merge survey detections of the same object (overlapping frames) in stage coordinates."""
    cands = sorted(cands, key=lambda c: -c['score'])
    out = []
    for c in cands:
        for m in out:
            if math.hypot(c['sx'] - m['sx'], c['sy'] - m['sy']) < max(0.75 * max(c['diam_m'], m['diam_m']), 8e-6):
                m['seen'] += 1
                if m['border'] and not c['border']:
                    m.update({k: v for k, v in c.items() if k not in ('seen',)})
                break
        else:
            out.append(dict(c, seen=1))
    out.sort(key=lambda c: -c['score'])
    return out


# ---- output ---------------------------------------------------------------------------------------------------------

def save_outputs(solver, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    s = solver.summary
    paths = {}
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        if getattr(solver, 'final_img', None) is not None:
            from semtwin import view8
            v, _ = view8(solver.final_img)
            b = solver.final_blob
            fig = Figure(figsize=(10.24, 7.68 + 0.6), dpi=100)
            FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0.07, 1, 0.93])
            ax.imshow(v, cmap='gray', vmin=0, vmax=255)
            h, w = v.shape
            ax.axhline((h - 1) / 2, color='c', lw=0.6)
            ax.axvline((w - 1) / 2, color='c', lw=0.6)
            from matplotlib.patches import Circle
            ax.add_patch(Circle((b['u'], b['v']), b['diam_px'] / 2, fill=False, color='y', lw=1.2))
            ax.plot([b['u']], [b['v']], 'r+', ms=14)
            ax.set_axis_off()
            f = s['final']
            ok = all(s['checks'].values())
            fig.text(0.01, 0.02, f"stage answer ({f['answer'][0] * 1e6:+.2f}, {f['answer'][1] * 1e6:+.2f}) um | "
                     f"d {f['diam_m'] * 1e6:.2f} um = {f['diam_px']:.0f} px | residual {f['residual_m'] * 1e6:.2f} um | "
                     f"{f['mag']:.0f}x | checks {'all ok' if ok else 'FAILED'}", fontsize=10)
            p = os.path.join(out_dir, f'{tag}_final.png')
            fig.savefig(p)
            paths['final_png'] = p
        if s.get('candidates'):
            fig = Figure(figsize=(7, 6), dpi=100)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            for pos in (s.get('survey') or {}).get('positions', []):
                ax.plot(pos[0] * 1e6, pos[1] * 1e6, 's', color='0.8', ms=4)
            for i, c in enumerate(s['candidates']):
                col = 'orange' if c['polarity'] == 'bright' else 'blue'
                ax.scatter(c['sx'] * 1e6, c['sy'] * 1e6, s=20 + 400 * c['score'] / s['candidates'][0]['score'],
                           color=col, alpha=0.6)
                ax.annotate(str(i + 1), (c['sx'] * 1e6, c['sy'] * 1e6), fontsize=8)
            if s.get('final'):
                ax.plot(s['final']['answer'][0] * 1e6, s['final']['answer'][1] * 1e6, 'r+', ms=16)
            ax.set_xlabel('stage X [um]')
            ax.set_ylabel('stage Y [um]')
            ax.set_title('survey candidates (orange bright, blue dark; size = score), red + = answer')
            ax.invert_yaxis()
            p = os.path.join(out_dir, f'{tag}_survey.png')
            fig.savefig(p)
            paths['survey_png'] = p
    except Exception as e:                       # noqa: BLE001 - images are a convenience
        solver.log(f'  (could not save images: {e})')
    s['outputs'] = paths
    p = os.path.join(out_dir, f'{tag}_summary.json')
    with open(p, 'w') as fh:
        json.dump(s, fh, indent=1, default=_json_default)
    paths['summary_json'] = p
    return paths


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _clean(d):
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in d.items()
            if not k.startswith('_') and not isinstance(v, np.ndarray)}


def _f(v):
    return '-' if v is None else f'{v:.1f}'


def _um(v):
    return '-' if v is None else f'{v * 1e6:+.1f}'


def _mm(v):
    return '-' if v is None else f'{v * 1e3:.3f}'


# ---- entry points ---------------------------------------------------------------------------------------------------

def practice_entry(client):
    for ch in client.challenges():
        if ch.get('id') == PRACTICE_ID:
            return ch
    return None


def start_practice(client):
    """Start/resume the practice run. The id is the module constant; nothing else can be started here."""
    s = client.start(PRACTICE_ID)
    if _cid(s.challenge) != PRACTICE_ID:
        raise SafetyError(f'server returned a session for {_cid(s.challenge)!r}, not {PRACTICE_ID!r}')
    return s


def solve(client, mode='practice', submit=False, out_dir='hunt_runs', max_survey_frames=16, seed=None,
          resume=True, log=print, snapshots='off'):
    """Run the pipeline. ``client`` is a semtwin Client (or a test double with the same methods).

    ``snapshots``: 'off' (default, no per-frame debug output), 'key' or 'all' (what ``--debug-frames`` saves)."""
    _purge_helper_modules()
    if submit and mode != 'practice':
        raise SafetyError('--submit-practice only applies to the practice challenge')
    tag = _dt.datetime.now().strftime('%Y%m%d-%H%M%S') + f'_{mode}'
    lines = []
    outer = log

    def log(msg='', *a, **k):                                # console + saved log file
        outer(msg)
        lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
    attempt = 1
    if mode == 'practice':
        entry = practice_entry(client)
        if entry is None:
            log(f'{PRACTICE_ID} is not in your challenge list: stopping')
            return None
        status, open_sid = entry.get('status'), entry.get('session')
        log(f"{PRACTICE_ID}: status {status!r}, attempts left {entry.get('attempts_left')}, budget {entry.get('budget')}, "
            f"open session {'yes' if open_sid else 'no'}")
        if not open_sid and status not in FRESH_STATUSES:
            log(f'practice status is {status!r}: not starting (a restart is not verified). Run --inspect and check '
                f'the guide for how to restart a practice run, or use --sandbox.')
            return None
        if entry.get('attempts_left') == 0:
            log('no practice answers left: stopping')
            return None
        al = entry.get('attempts_left')
        if isinstance(al, int):
            attempt = PRACTICE_BUDGET['answers'] - al + 1
        raw = start_practice(client)
    else:
        spec = None
        try:
            info = client.challenge(PRACTICE_ID)           # read-only: which specimen the practice uses
            spec = info.get('specimen') if isinstance(info.get('specimen'), str) else None
        except Exception:                                  # noqa: BLE001
            pass
        for old in client.sessions():
            if _cid(old.challenge) is None:
                log(f'closing the leftover sandbox {old.id}')
                old.close()
        try:
            raw = client.session(specimen=spec, seed=seed)
        except Exception as e:                             # noqa: BLE001
            log(f'sandbox with specimen {spec!r} refused ({e}); opening the default sandbox')
            raw = client.session(seed=seed)
        log(f'sandbox {raw.id} (specimen {spec!r}, seed {seed})')
    sess = PracticeOnlySession(client, raw, mode, allow_submit=submit)
    sess.verify()
    if mode == 'sandbox':
        perturb_sandbox(sess, seed, log)
    saved = load_resume(out_dir) if (resume and mode == 'practice') else {}
    solver = Solver(sess, client, mode, submit=submit, max_survey_frames=max_survey_frames, out_dir=out_dir,
                    log=log, resume=saved)
    solver.rec = Recorder(out_dir, snapshots, log)
    solver.run()
    s = solver.summary
    s['tag'] = tag
    if s.get('final') and mode == 'practice':
        save_resume(out_dir, dict(session=sess.id, stage=s['final']['answer'], mag=s['final']['mag'],
                                  focus=s['final']['focus'], diam_m=s['final']['diam_m'],
                                  polarity=s['final']['polarity'], Jn=s['final']['Jn'],
                                  competing=s.get('competing', [])))
    paths = save_outputs(solver, out_dir, tag)
    paths.update(solver.rec.finish(s))
    lp = os.path.join(out_dir, f'{tag}_log.txt')
    paths['log_txt'] = lp
    report(s, paths, log)
    with open(lp, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    if mode == 'sandbox':
        try:
            raw.close()
        except Exception:                                  # noqa: BLE001
            pass
    return s


def perturb_sandbox(sess, seed, log):
    """A sandbox starts aligned: defocus it and move the stage so the pipeline has work to do."""
    rng = np.random.default_rng(seed)
    ro = sess.readouts()
    sch = {c['key']: c for c in sess.schema()['controls']}
    wd = (ro.get('stage') or {}).get('wd') or ro.get('focus')
    kv = {'focus': wd + 0.6e-3}
    for k in ('stageX', 'stageY'):
        if k in sch and sch[k].get('max') is not None:
            kv[k] = float(rng.uniform(0.3, 0.7) * sch[k]['max'] * rng.choice([-1, 1]))
    sess.set(**kv)
    log(f'sandbox perturbed: {kv}')


def load_resume(out_dir):
    try:
        with open(os.path.join(out_dir, 'last_practice_position.json')) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_resume(out_dir, d):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'last_practice_position.json'), 'w') as fh:
        json.dump(d, fh, indent=1, default=_json_default)


def report(s, paths, log=print):
    log('=' * 78)
    log(f"mode {s['mode']}; {'STOPPED: ' + s['stopped'] if s.get('stopped') else 'pipeline completed'}")
    v = s.get('verdict')
    log(f"verdict: {('correct' if v.get('correct') else 'wrong') if isinstance(v, dict) else 'not submitted'}"
        + (f" {v}" if v else ''))
    if s.get('final'):
        f = s['final']
        log(f"answer x = {f['answer'][0]:.4e} m, y = {f['answer'][1]:.4e} m")
        log(f"checks: {'all passed' if all(s['checks'].values()) else [k for k, ok in s['checks'].items() if not ok]}")
    a = s.get('actions_before_answer')
    log(f"server actions {'-' if a is None else a} before the answer{' (+1 answer)' if s.get('submitted') else ''}, "
        f"client writes {s.get('writes')}, frames {s.get('frames')}, local wall {_f(s.get('wall_s'))} s")
    for k, p in paths.items():
        log(f'  {k}: {p}')


def inspect(client, log=print):
    """Read-only: what the server says about the practice challenge."""
    me = client.me()
    log(f"operator: {me}")
    e = practice_entry(client)
    if e is None:
        log(f'{PRACTICE_ID} not in the track')
        return None
    info = client.challenge(PRACTICE_ID)
    for k in ('id', 'title', 'status', 'attempts_left', 'session', 'budget', 'clock', 'specimen', 'brief',
              'answer_format', 'scoring', 'locked', 'start'):
        log(f'{k}: {json.dumps(info.get(k, e.get(k)), default=str)}')
    extra = {k: v for k, v in info.items() if k not in ('id', 'title', 'status', 'attempts_left', 'session',
                                                         'budget', 'clock', 'specimen', 'brief', 'answer_format',
                                                         'scoring', 'locked', 'start')}
    if extra:
        log(f'other fields: {json.dumps(extra, default=str)[:3000]}')
    try:
        mine = [r for r in client.scores() if r.get('challenge') == PRACTICE_ID]
        log(f'my practice runs: {json.dumps(mine, default=str)[:2000]}')
    except Exception as ex:                                # noqa: BLE001
        log(f'scores: {ex}')
    return info


def _patient_client(url, key):
    from semtwin import Client, TwinError

    class Patient(Client):
        def request(self, method, path, **kw):
            for attempt in range(8):
                try:
                    return super().request(method, path, **kw)
                except TwinError as e:
                    if not (e.status == 503 or (e.status == 429 and e.retry_after)) or attempt == 7:
                        raise
                    time.sleep(min(e.retry_after or 2.0, 60.0))

    return Patient(url, key, timeout=600.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description='PRACTICE-ONLY particle finder for ' + PRACTICE_ID)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send one practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox session instead (no answer)')
    g.add_argument('--inspect', action='store_true', help='read-only: print the practice challenge status and rules')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    ap.add_argument('--max-survey-frames', type=int, default=16)
    ap.add_argument('--out-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hunt_runs'))
    ap.add_argument('--no-resume', action='store_true', help='ignore the saved position of this practice session')
    ap.add_argument('--debug-frames', action='store_true',
                    help='troubleshooting only (costs client CPU = counted wall time): save annotated frames to '
                         'hunt_runs/latest_frames, survey_N.png, latest_contact.png and the raw latest_survey.npz / '
                         'latest_zoom.npz that tests/replay.py reads. Default off: only the log, summary json and '
                         'one final + one survey PNG, written after the answer')
    ap.add_argument('--snapshots', choices=('key', 'all'), default='key',
                    help='with --debug-frames: key frames only (sweeps: best/worst + curve) or every frame')
    a = ap.parse_args(argv)
    url, key = os.environ.get('SEMTWIN_URL'), os.environ.get('SEMTWIN_KEY')
    if not url or not key:
        print('SEMTWIN_URL and SEMTWIN_KEY must be set in this environment (the key is never printed).')
        return 2
    from semtwin import TwinError
    c = _patient_client(url, key)
    try:
        if a.inspect:
            inspect(c)
            return 0
        s = solve(c, mode='sandbox' if a.sandbox else 'practice', submit=a.submit_practice, out_dir=a.out_dir,
                  max_survey_frames=a.max_survey_frames, seed=a.seed, resume=not a.no_resume, snapshots=a.snapshots if a.debug_frames else 'off')
        if s is None:
            return 1
        return 0 if (s.get('final') and not s.get('stopped')) else 1
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 2
    except SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    finally:
        c.close()


def _in_ipython():
    try:
        return __IPYTHON__                                  # noqa: F821  (defined in IPython/Spyder)
    except NameError:
        return False


if __name__ == '__main__':
    rc = main()
    if not _in_ipython():
        sys.exit(rc)
