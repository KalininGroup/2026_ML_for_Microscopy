#!/usr/bin/env python
# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver for ``try-hunt-patch-etched`` ("Missing pillars": an etched square patch in a metalens).

Refactor of the teammate's Previous_work/Python files/missing_pillars_v7.py (unchanged on disk). The DETECTION is
V7's, copied as is (lens_disk, matched-filter find_dark_square, subpixel fit_edges / measure_zoom, the same
thresholds); a live practice run with it found the right square (hunt_runs/specimens/metalens_pillars_practice/).

Safety (same pattern as hunt_pad_crack.py / hunt_gap_particle.py):
  * PRACTICE_ID is hard-coded; hunt_common.open_practice / SafeSession verify the session with the server before the
    first write and again right before the answer. There is NO scored mode and no challenge-id argument.
  * Default: locate + verify, NO answer.  ``--submit-practice`` sends ONE practice answer if every check passes.
  * SEMTWIN_URL / SEMTWIN_KEY are read from the environment; the key is never printed or logged.

Pipeline
  1. one set: geometry reset, BSE, 200x, stage (0, 0), focus = stage wd, slow 9 us dwell (~2.3 s frame)
  2. overview frame (V7 frame timing: probe + exact wait, rows past the scan seam masked) -> lens disk + dark square
     (escalation as V7: 100x lens recovery, lens survey, tiles with early stopping)
  3. zoom on the candidate (square ~1/3 of the field, 6 us slow frame) -> V7 zoom confirmation + subpixel centre;
     charging -> one notch (mag / 1.4) back
  4. focus / stig (``--focus always`` default; ``auto`` = only when the square's edge widths say the zoom frame is
     clearly blurred / astigmatic; ``never`` = V7, focus stays at wd), medium frames (~0.5-1 s), one action each:
       a. rough focus at low mag (zoom mag / 2.6): +-2 depth steps, max_extend 1, no widening, flat = keep focus
       b. stig on the pillar lattice (concentric rings + square edges: x AND y edges) at the zoom mag: stigX then
          stigY at 0, +-0.3/0.6/0.9 (a flat coarse curve keeps / restores the original value), a capped +-2 step
          focus bracket (correcting astigmatism moves best focus), then stigX / stigY +-0.1 fine; iso_metric
          (geometric mean of x / y gradients)
       c. a +-2 half-step focus bracket at the zoom mag (fine_focus.py is not used: it never returned 'ok' live)
     then a new zoom frame (defocus shifts the image: V7 measured 0.3 um per 50 um) is measured
  5. stage onto the measured centre, verification frame(s) (V7: must agree, re-centre once)
  6. final view only as large as needed (square ~``--final-px`` = 40 px across), photo, square re-detected on the
     photo (centred, size, in view); charging -> one notch back and one more photo; checks; answer only with
     --submit-practice

Spyder:  %run hunt_patch_etched.py                 (locate+verify)
         %run hunt_patch_etched.py --submit-practice (1 answer)
         %run ... --sandbox (unscored sandbox, never answers)   --focus always|never   --replay FOLDER (offline)
Logs: hunt_runs/patch_etched/ (log.txt, summary.json, frames .npy/.json, PNGs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi        # label / fill_holes / map_coordinates in V7's detector: kept (installed)

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRACTICE_ID = 'try-hunt-patch-etched'          # the ONLY challenge this file can start / write to / answer
TASK = 'patch_etched'
_HELPERS = ('hunt_common', 'hunt_particle_find', 'proposals', 'fine_focus', 'align_column', 'focus_edge')


def _purge_helper_modules():
    """Drop cached helper modules so a %run in a long-lived Spyder console uses the files on disk."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPERS:
            sys.modules.pop(name, None)


# ---- V7 constants (unchanged) -----------------------------------------------------------------------------------------
MARGIN_S = 0.05         # acquire margin after the frame end
PROBE_S = 0.02          # probe wait that reads frameTime / frame counter / progress after a change
SETTLE_S = 0.05
OVERVIEW_MAG = 200
ZOOM_FILL = 0.33        # square side as a fraction of the horizontal field width at the zoom magnification
OV_Z_MIN = 6.5
OV_RATIO_MIN = 1.5
OV_EDGE_MIN = 0.3
OV_EDGE_MEAN = 1.8
OV_SQ_MARGIN = -0.015
ZOOM_Z_MIN = 10.0
ZOOM_RATIO_MIN = 1.5
ZOOM_SQ_MARGIN = 0.01
EDGE_SNR_MIN = 3.0
SQUARE_ASPECT_MAX = 0.06
EDGE_BOW_MAX = 0.02

# ---- new constants --------------------------------------------------------------------------------------------------
DWELL_OV = 9e-6         # slow detection frames (V7: ~2.35 s)
DWELL_ZOOM = 6e-6       # slow zoom / verify frames (V7: ~2.16 s)
MIN_FRAME_S = 0.4       # the server never scans faster
FOCUS_FRAME_S = 0.75    # medium frames for focus / stig (0.5-1 s)
FINAL_PX = 40.0         # square side in the final view [px]: only as large as needed (>= 15 px required)
NOTCH = 1.4             # one magnification notch (charging back-off)
STIG_COARSE = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
STIG_FINE = (-0.1, 0.0, 0.1)
FLAT_FRAC = 0.03        # (max - min) / max below this: flat curve -> stop / restore
# --focus auto: refocus when the square's 10-90 % edge width exceeds BLUR_UM or x / y differ by > BLUR_RATIO. The
# etched edge itself is rough (pillar lattice): the saved practice frames measure 1.1-1.2 um (x) / 0.6-0.8 um (y) at
# focus = wd, and an added 3 px (0.29 um) Gaussian blur moves that by only ~0.2 um, so this gate only catches a
# clearly blurred column. Default is therefore --focus always.
BLUR_UM = 1.6
BLUR_RATIO = 2.0


# ======================================================================================================================
# Image processing: V7 (pure functions, unchanged logic)
# ======================================================================================================================
def block_factor(im):
    """2 when the server sent a reduced-resolution frame expanded into 2x2 blocks, else 1."""
    a = np.asarray(im)
    if a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0:
        if np.mean(a[:, 0::2] == a[:, 1::2]) > .98 and np.mean(a[0::2] == a[1::2]) > .98:
            return 2
    return 1


def bin2(a):
    a = np.asarray(a, float)
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def lens_disk(im):
    """Fit a complete bright disk, rejecting clipped arcs, pads and particles (V6/V7). Returns (u, v, r) px or None."""
    a = ndi.gaussian_filter(np.asarray(im, float), 4)[::2, ::2]
    h, w = a.shape
    low, high = np.percentile(a, [25, 98])
    best = None
    for level in (.5, .35, .65):
        mask = a > low + level * (high - low)
        labels, _ = ndi.label(mask)
        for idx, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
            dx, dy = xs.stop - xs.start, ys.stop - ys.start
            if min(dx, dy) < .16 * h or min(dx, dy) < .88 * max(dx, dy):
                continue
            if min(xs.start, ys.start, w - xs.stop, h - ys.stop) < 2:
                continue
            part = ndi.binary_fill_holes(labels[ys, xs] == idx)
            yy, xx = np.nonzero(part & ~ndi.binary_erosion(part))
            u, v, c = np.linalg.lstsq(np.c_[2 * xx, 2 * yy, np.ones(len(xx))], xx ** 2 + yy ** 2, rcond=None)[0]
            radius = np.sqrt(max(0, c + u * u + v * v))
            if radius < 1:
                continue
            residual = np.percentile(abs(np.hypot(xx - u, yy - v) - radius), 90) / radius
            if residual > .065 or abs(part.sum() / (np.pi * radius ** 2) - 1) > .1:
                continue
            u += xs.start
            v += ys.start
            t = np.linspace(0, 2 * np.pi, 180, endpoint=False)

            def ring(scale):
                return ndi.map_coordinates(a, [v + radius * scale * np.sin(t), u + radius * scale * np.cos(t)],
                                           order=1, mode="nearest")
            if np.mean(ring(.90) > ring(1.05)) < .85:
                continue
            result = (radius * (1 - residual), float(2 * u), float(2 * v), float(2 * radius))
            if best is None or result > best:
                best = result
    return best[1:] if best else None


def project_disk(shape, ro, lens):
    """Lens (stage x, y, radius in m) -> (u, v, r) in pixels of a frame with read-outs ro."""
    x, y, r = lens
    px = ro["pixel"]
    return ((ro["stage"]["x"] - x) / px + shape[1] / 2, (ro["stage"]["y"] - y) / px + shape[0] / 2, r / px)


def px_to_stage(shape, ro, u, v):
    """Pixel (u, v) -> stage position that centres it (V6/V7 convention, accepted by the server)."""
    px = ro["pixel"]
    return ro["stage"]["x"] - (u - shape[1] / 2) * px, ro["stage"]["y"] - (v - shape[0] / 2) * px


def _integral(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


def _boxes(s, n):
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def noise_sigma(a, mask=None):
    d = (a[:, 1:] - a[:, :-1])
    if mask is not None:
        d = d[mask[:, 1:] & mask[:, :-1]]
    d = d.ravel()
    if d.size < 50:
        return float(np.std(a)) + 1e-9
    return float(1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2)) + 1e-9


def _side_contrast(a, sigma, x, y, n):
    """z of (outside - inside) across each of the 4 sides, using strips 0.25n deep along the middle 70%."""
    h, w = a.shape
    d, half, L = max(2, int(round(.25 * n))), n / 2, max(2, int(round(.35 * n)))
    out = []
    yi, xi = int(round(y)), int(round(x))
    for axis, sign in ((1, -1), (1, 1), (0, -1), (0, 1)):
        if axis == 1:
            e = int(round(x + sign * half))
            rows = slice(max(0, yi - L), min(h, yi + L))
            inn = a[rows, max(0, e - d):e] if sign > 0 else a[rows, e:min(w, e + d)]
            outs = a[rows, e:min(w, e + d)] if sign > 0 else a[rows, max(0, e - d):e]
        else:
            e = int(round(y + sign * half))
            cols = slice(max(0, xi - L), min(w, xi + L))
            inn = a[max(0, e - d):e, cols] if sign > 0 else a[e:min(h, e + d), cols]
            outs = a[e:min(h, e + d), cols] if sign > 0 else a[max(0, e - d):e, cols]
        if inn.size < 4 or outs.size < 4:
            out.append(-99.)
            continue
        out.append(float((outs.mean() - inn.mean()) / (sigma * np.sqrt(1 / inn.size + 1 / outs.size))))
    return out


def _shape_scores(sm, x, y, side, blur):
    """Correlation of the dark patch with square versus disk templates."""
    yy, xx = np.mgrid[-40:41, -40:41] / 50.
    patch = ndi.map_coordinates(sm, [y + yy * side, x + xx * side], order=1, mode="nearest")
    sig = patch.mean() - patch
    sig /= max(sig.std(), 1e-9)
    cheb, eucl = np.maximum(abs(xx), abs(yy)), np.hypot(xx, yy)
    best = {}
    for name, dist in (("square", cheb), ("disk", eucl)):
        vals = []
        for r in np.arange(.38, .671, .02):
            t = ndi.gaussian_filter((dist <= r + 1e-7).astype(float), max(.5, blur * 50 / side))
            vals.append((sig * t).mean() / max(t.std(), 1e-9))
        best[name] = float(max(vals))
    return best["square"], best["disk"]


def find_dark_square(im, disk=None, expected=None, near=None, near_radius=None, row0=0):
    """V7 matched-filter search for a dark axis-aligned square (see missing_pillars_v7.py).

    disk: (u, v, r) lens circle [px] (overview / survey). expected: expected side [px] (zoom frames).
    near / near_radius: search window [px]. Returns a dict (always) with 'ok' and the evidence."""
    t0 = time.perf_counter()
    raw = np.asarray(im, float)
    k = 2
    a = bin2(raw)
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    if disk is not None:
        cu, cv, cr = disk[0] / k, disk[1] / k, disk[2] / k
        rr = np.hypot(xx - cu + .5, yy - cv + .5)
        mask = rr < .97 * cr
        lo, hi = max(5., .07 * cr), .45 * cr
    else:
        mask = np.ones_like(a, bool)
        cr = None
        lo, hi = (8., min(h, w) / 2.2) if expected is None else (.72 * expected / k, 1.38 * expected / k)
    hi = min(hi, min(h, w) / 2.3)
    if row0:
        mask[:int(np.ceil(row0 / k)) + 1] = False
    if hi <= lo or mask.sum() < 200:
        return dict(ok=False, reason="search region too small", t_proc=time.perf_counter() - t0)
    sigma = noise_sigma(a, ndi.binary_erosion(mask, iterations=3) if disk is not None else None)
    m = mask.astype(float)
    sa, sm_ = _integral(a * m), _integral(m)
    sizes = np.unique(np.round(np.geomspace(lo, hi, 18)).astype(int))
    if near is not None:
        nu, nv, nr = near[0] / k, near[1] / k, (near_radius or min(h, w) / 3) / k
    maps = []
    for n in sizes:
        g = max(2, int(round(.4 * n)))
        N = n + 2 * g
        if N >= min(h, w):
            continue
        bi, ci = _boxes(sa, n), _boxes(sm_, n)
        bo, co = _boxes(sa, N), _boxes(sm_, N)
        H2, W2 = h - N + 1, w - N + 1
        bi, ci = bi[g:g + H2, g:g + W2], ci[g:g + H2, g:g + W2]
        ring_c = co - ci
        with np.errstate(invalid="ignore", divide="ignore"):
            contrast = (bo - bi) / ring_c - bi / ci
            z = contrast / (sigma * np.sqrt(1 / ci + 1 / ring_c))
        valid = (ci >= .98 * n * n) & (ring_c >= .5 * (N * N - n * n))
        cy, cx = np.mgrid[:H2, :W2] + (N - 1) / 2.
        if near is not None:
            valid &= np.hypot(cx - nu, cy - nv) <= nr
        z = np.where(valid, z, -np.inf)
        if not np.isfinite(z).any():
            continue
        maps.append([n, N, z.copy(), cx, cy])
    if not maps:
        return dict(ok=False, reason="no valid positions", t_proc=time.perf_counter() - t0)
    peaks = []
    for _ in range(5):
        cand = [(float(zm.max()), i) for i, (nn, NN, zm, cx, cy) in enumerate(maps) if np.isfinite(zm).any()]
        if not cand:
            break
        zbest, i = max(cand)
        n, N, zmap, cx, cy = maps[i]
        p, q = np.unravel_index(int(np.argmax(zmap)), zmap.shape)
        dx = dy = 0.
        if 0 < q < zmap.shape[1] - 1 and np.isfinite(zmap[p, q - 1:q + 2]).all():
            l, c, r = zmap[p, q - 1:q + 2]
            dx = float(np.clip(.5 * (l - r) / (l - 2 * c + r - 1e-12), -.5, .5))
        if 0 < p < zmap.shape[0] - 1 and np.isfinite(zmap[p - 1:p + 2, q]).all():
            l, c, r = zmap[p - 1:p + 2, q]
            dy = float(np.clip(.5 * (l - r) / (l - 2 * c + r - 1e-12), -.5, .5))
        bx, by = q + (N - 1) / 2. + dx, p + (N - 1) / 2. + dy
        central = disk is not None and np.hypot(bx - cu, by - cv) < .1 * cr + .25 * n
        peaks.append(dict(z=zbest, n=int(n), bx=bx, by=by, central=bool(central)))
        for entry in maps:
            nn, zm, ex, ey = entry[0], entry[2], entry[3], entry[4]
            zm[(abs(ex - bx) < .5 * (n + nn)) & (abs(ey - by) < .5 * (n + nn))] = -np.inf
    floor = 3.0

    def evaluate(pk, others, strict):
        z2 = max([o["z"] for o in others] + [floor])
        edges = _side_contrast(a, sigma, pk["bx"], pk["by"], pk["n"])
        sq, dk = _shape_scores(ndi.gaussian_filter(a, 1.0), pk["bx"], pk["by"], pk["n"], 1.0)
        ratio = pk["z"] / z2
        if expected is None:
            checks = dict(z=pk["z"] >= OV_Z_MIN, ratio=ratio >= OV_RATIO_MIN,
                          edges=min(edges) >= OV_EDGE_MIN and np.mean(edges) >= OV_EDGE_MEAN,
                          square_vs_disk=sq - dk >= (.03 if strict else OV_SQ_MARGIN))
        else:
            checks = dict(z=pk["z"] >= ZOOM_Z_MIN, ratio=ratio >= ZOOM_RATIO_MIN,
                          edges=min(edges) >= 3.0, square_vs_disk=sq - dk >= ZOOM_SQ_MARGIN)
        out = dict(ok=all(checks.values()), checks=checks, z=pk["z"], z2=z2, ratio=float(ratio),
                   u=(pk["bx"] + .5) * k - .5, v=(pk["by"] + .5) * k - .5, side=float(pk["n"] * k),
                   edges_z=edges, square=sq, disk=dk, central=pk["central"], sigma=sigma)
        if not out["ok"]:
            out["reason"] = "failed: " + ",".join(key for key, val in checks.items() if not val)
        return out
    plain = [p for p in peaks if not p["central"]]
    centre = [p for p in peaks if p["central"]]
    res = None
    if plain:
        res = evaluate(plain[0], plain[1:], strict=False)
    if (res is None or not res["ok"]) and centre:
        alt = evaluate(centre[0], plain, strict=True)
        if alt["ok"] or res is None:
            res = alt
    res["peaks"] = [(round(p["z"], 2), int(p["n"] * k), p["central"]) for p in peaks]
    res["t_proc"] = time.perf_counter() - t0
    return res


def _edge_position(prof, lo_frac=.05):
    """Inside-first profile (dark -> bright). Step fit, then half-level crossing for subpixel position."""
    L = len(prof)
    c = np.concatenate([[0.], np.cumsum(prof)])
    k = np.arange(max(2, int(lo_frac * L)), L - max(2, int(lo_frac * L)))
    m_in, m_out = c[k] / k, (c[-1] - c[k]) / (L - k)
    score = k * (L - k) * (m_out - m_in) ** 2 * (m_out > m_in)
    kk = int(k[np.argmax(score)])
    g = max(1, int(.04 * L))
    lo, hi = np.median(prof[:max(1, kk - g)]), np.median(prof[min(L - 1, kk + g):])
    resid = np.concatenate([prof[:kk] - prof[:kk].mean(), prof[kk:] - prof[kk:].mean()])
    snr = float((hi - lo) / max(resid.std(), 1e-9) * np.sqrt(min(kk, L - kk)) / 4)
    s = ndi.gaussian_filter1d(prof, max(1., .012 * L))
    level = (lo + hi) / 2
    j = np.flatnonzero((s[:-1] <= level) & (s[1:] > level))
    pos = kk - .5
    if j.size:
        j = j[np.argmin(abs(j + .5 - pos))]
        if abs(j + .5 - pos) <= .06 * L:
            pos = j + (level - s[j]) / (s[j + 1] - s[j])
    return float(pos), float(hi - lo), snr


def edge_width(prof, pos):
    """NEW (not in V7): 10-90 % width [px] of an inside-first (dark -> bright) edge profile: least-squares fit of a
    blurred step lo + (hi - lo) * Phi((x - x0) / s) over a grid of s (x0 free within +-2 px of ``pos``; lo / hi
    linear). Width = 2.563 s. Used only to decide whether focus / stig is needed (--focus auto) and for the log."""
    from scipy.special import erf
    p = np.asarray(prof, float)
    x = np.arange(len(p), dtype=float)
    best = (np.inf, float('nan'))
    for s in np.geomspace(0.3, max(1.0, .25 * len(p)), 28):
        for x0 in np.arange(pos - 2.0, pos + 2.01, 0.5):
            t = 0.5 * (1 + erf((x - x0) / (s * math.sqrt(2))))
            A = np.column_stack([np.ones_like(t), t])
            coef, res, *_ = np.linalg.lstsq(A, p, rcond=None)
            sse = float(np.sum((A @ coef - p) ** 2))
            if coef[1] > 0 and sse < best[0]:
                best = (sse, float(s))
    return 2.563 * best[1]


def fit_edges(im, u, v, side, strips=6, row0=0):
    """V7 subpixel fit of the 4 edges of a dark square near (u, v) with approximate side [px] (+ edge widths).

    Returns dict with centre (u, v), widths, per-edge SNR, 1-sigma centre uncertainty [px] and blur [px]
    (10-90 % widths of left/right = x edges, top/bottom = y edges). Raises RuntimeError when clipped / weak / curved.
    """
    a = np.asarray(im, float)
    res = {}
    blur = {}
    for name, field, cross, along, sign in (("left", a, u, v, -1), ("right", a, u, v, 1),
                                            ("top", a.T, v, u, -1), ("bottom", a.T, v, u, 1)):
        hw = int(.22 * side)
        nominal = int(round(cross + sign * side / 2))
        idx = np.arange(nominal - hw, nominal + hw + 1)
        r0, r1 = int(round(along - .35 * side)), int(round(along + .35 * side))
        if idx.min() < 0 or idx.max() >= field.shape[1] or r0 < 0 or r1 > field.shape[0]:
            raise RuntimeError("square clipped by the frame")
        first_row = r0 if name in ("left", "right") else idx.min()
        if first_row < row0:
            raise RuntimeError(f"{name} edge window reaches the scan seam (row {row0})")
        band = field[r0:r1, idx]
        if sign < 0:
            band, idx = band[:, ::-1], idx[::-1]
        pos, contrast, snr = _edge_position(band.mean(0))
        if contrast <= 0 or snr < EDGE_SNR_MIN:
            raise RuntimeError(f"weak {name} edge (snr {snr:.1f})")
        blur[name] = edge_width(band.mean(0), pos)
        sub = []
        for part in np.array_split(band, strips):
            p2, c2, _ = _edge_position(part.mean(0))
            sub.append(p2 if c2 > 0 and abs(p2 - pos) < .12 * len(idx) else np.nan)
        sub = np.array(sub)
        good = sub[np.isfinite(sub)]
        spread = float(np.std(good) / np.sqrt(len(good))) if len(good) >= 3 else 1.0
        mid, ends = sub[[strips // 2 - 1, strips // 2]], sub[[0, strips - 1]]
        bow = float(np.nanmean(mid) - np.nanmean(ends)) / side if np.isfinite(mid).any() and np.isfinite(ends).any() else 1.0
        coord = idx[0] + (pos if sign > 0 else -pos)
        res[name] = (float(coord), snr, spread, bow)
    l, r, t, b = (res[k][0] for k in ("left", "right", "top", "bottom"))
    wx, wy = r - l, b - t
    if min(wx, wy) < 15 or abs(wx - wy) > SQUARE_ASPECT_MAX * (wx + wy) / 2:
        raise RuntimeError(f"edges disagree on square size ({wx:.1f} x {wy:.1f} px)")
    bows = [res[k][3] for k in ("left", "right", "top", "bottom")]
    if np.median(bows) > EDGE_BOW_MAX or sorted(bows)[2] > 2 * EDGE_BOW_MAX:
        raise RuntimeError("edges are curved (bow %s): not a square" % np.round(bows, 3))
    su = .5 * np.hypot(res["left"][2], res["right"][2])
    sv = .5 * np.hypot(res["top"][2], res["bottom"][2])
    bx = float(np.nanmean([blur["left"], blur["right"]]))
    by = float(np.nanmean([blur["top"], blur["bottom"]]))
    return dict(u=(l + r) / 2, v=(t + b) / 2, wx=wx, wy=wy, side=(wx + wy) / 2, edges=[l, r, t, b],
                snr=[res[k][1] for k in ("left", "right", "top", "bottom")], sigma_px=float(np.hypot(su, sv)),
                bows=bows, blur_x_px=bx, blur_y_px=by)


def measure_zoom(im, ro, expected_side_m, near_uv=None):
    """Detect the square in a zoom frame and return its stage-coordinate centre (or raise RuntimeError)."""
    px = ro["pixel"]
    h, w = np.shape(im)
    near = near_uv or (w / 2, h / 2)
    row0 = int(ro.get("_row0", 0))
    det = find_dark_square(im, expected=expected_side_m / px, near=near, near_radius=.3 * w, row0=row0)
    if not det["ok"]:
        raise RuntimeError("zoom: square not confirmed (%s, z %.1f, ratio %.2f)" %
                           (det.get("reason"), det.get("z", 0), det.get("ratio", 0)))
    fit = fit_edges(im, det["u"], det["v"], det["side"], row0=row0)
    if abs(fit["side"] * px / expected_side_m - 1) > .25:
        raise RuntimeError("zoom: size %.1f um inconsistent with %.1f um" % (fit["side"] * px * 1e6,
                                                                              expected_side_m * 1e6))
    x, y = px_to_stage(np.shape(im), ro, fit["u"], fit["v"])
    return dict(x=x, y=y, side_m=fit["side"] * px, sigma_m=fit["sigma_px"] * px,
                blur_x_m=fit["blur_x_px"] * px, blur_y_m=fit["blur_y_px"] * px, det=det, fit=fit)


def needs_focus(m, blur_um=BLUR_UM, ratio=BLUR_RATIO):
    """--focus auto: refocus / stig when the square's edges are wider than ``blur_um`` or x / y differ by > ratio."""
    bx, by = m["blur_x_m"] * 1e6, m["blur_y_m"] * 1e6
    if not (np.isfinite(bx) and np.isfinite(by)):
        return True, 'edge width not measurable'
    if max(bx, by) > blur_um:
        return True, f'edges {bx:.2f} / {by:.2f} um wide (> {blur_um} um)'
    if max(bx, by) > 0.15 and max(bx, by) / max(min(bx, by), 1e-3) > ratio:
        return True, f'astigmatic edges {bx:.2f} / {by:.2f} um (x / y ratio > {ratio})'
    return False, f'edges sharp ({bx:.2f} / {by:.2f} um)'


# ---- focus metric (copied from hunt_gap_particle.py) --------------------------------------------------------------------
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
    """Vertical 3-pixel median: removes 1-row horizontal scan streaks."""
    a = np.asarray(a, np.float64)
    p = np.pad(a, ((1, 1), (0, 0)), mode='edge')
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def iso_metric(roi=None, step=1, top=0.10, smooth=2):
    """Focus / stig metric (hunt_gap_particle.iso_metric): geometric mean of the top-10 % x and y gradient energies
    of a lightly smoothed crop / mean^2. Rewards sharpness in BOTH directions (the stig search cannot trade one line
    focus for the other); the ring lattice + square edges of the metalens give x and y edges."""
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


def sweep_best(xs, ys, flat_frac=FLAT_FRAC):
    """Peak of a sweep: (best, status). Parabola through the max and its neighbours; 'flat' when the curve depth
    (max - min) / max is below ``flat_frac`` (caller restores / keeps the original value)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 3:
        return None, 'too few points'
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if (ys.max() - ys.min()) < flat_frac * abs(ys.max()):
        return None, 'flat'
    i = int(np.argmax(ys))
    best = float(xs[i])
    if 0 < i < len(xs) - 1:
        a, b, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
        if a < 0:
            best = float(np.clip(-b / (2 * a), xs[i - 1], xs[i + 1]))
        return best, 'fit'
    return best, 'edge'


# ======================================================================================================================
# Live solver
# ======================================================================================================================
class PatchSolver:
    def __init__(self, sess, log, submit=False, focus_mode='always', final_px=FINAL_PX, inspect=3, budget=None):
        import hunt_common as HC
        self.HC, self.sess, self.log = HC, sess, log
        self.S = log.summary
        self.submit_ok = bool(submit)
        self.focus_mode = focus_mode
        self.final_px = float(final_px)
        self.inspect = int(inspect)
        b = budget or {}
        self.budget_actions = int(b.get('actions') or 400)
        self.budget_time = float(b.get('time') or 900.0)
        self.t0 = time.time()
        self.frames = {}                 # name -> (img, ro); written after the verdict
        self.last_digest = None
        self.focus_status = 'not needed'

    # ---- helpers --------------------------------------------------------------------------------------------------
    def guard(self, reserve_actions=10, reserve_time=30.0):
        self.HC.budget_guard(self.sess, self.sc, self.t0, actions=self.budget_actions, time_s=self.budget_time,
                             reserve_actions=reserve_actions, reserve_time=reserve_time)

    def phase(self, name):
        self.log.phase(name, self.sess, self.sc)
        self.guard()

    def wait(self, seconds):
        rep = self.sess.wait(min(60., max(.01, seconds)))
        if rep.get('run'):
            self.S['run'] = rep['run']
        ro = rep['readouts']
        if (ro.get('scan') or {}).get('frozen'):
            raise self.HC.Stop('scan frozen: switch Freeze off in the viewer, then rerun')
        return ro

    def _to_frame_end(self):
        """V7 frame timing (live-proven): every control change restarts the scan frame; a 0.02 s probe reads the
        true frameTime / counter / progress, one exact wait lands just after the frame end."""
        ro = self.wait(PROBE_S)
        ft, p, f = ro['frameTime'], ro['scan']['progress'], ro['scan']['frame']
        fresh = p * ft <= PROBE_S + MARGIN_S + .05
        target = f + 1 if fresh else f + 2
        ro = self.wait((1 - p) * ft + (0 if fresh else ft) + MARGIN_S)
        for _ in range(3):
            if ro['scan']['frame'] >= target:
                break
            ro = self.wait((1 - ro['scan']['progress']) * ro['frameTime'] + MARGIN_S)
        else:
            raise self.HC.Stop('scan frame counter did not advance; check that the scan is LIVE')
        return ro

    def grab(self, name):
        """One complete SLOW frame scanned after the last change (rows past the scan seam masked via _row0). Without
        scan-counter read-outs (offline fakes) hunt_common.Scope.frame is used instead (full fresh frame)."""
        if not self.has_scan:
            im, ro = self.sc.frame()
            self.sc.frames -= 1                          # counted below
            im = np.asarray(im)
            ro = dict(ro, scan=dict(progress=0.0, frame=None, frozen=False))
            d = None
        else:
            ro = self._to_frame_end()
        for _ in range(2 if self.has_scan else 0):
            im = np.asarray(self.sess.image())
            d = hashlib.sha1(im.tobytes()).digest()
            if d != self.last_digest:
                break
            ro = self._to_frame_end()
        else:
            if self.has_scan:
                raise self.HC.Stop('no fresh pixels; check that the scan is LIVE')
        self.last_digest = d
        self.sc.frames += 1
        ro = dict(ro, _row0=int(np.ceil(ro['scan']['progress'] * im.shape[0])) + 2)
        if ro.get('touchAlarm'):
            self.sc.alarm = True
            raise self.HC.Stop('touch alarm active')
        if any(abs((ro.get('stage') or {}).get(k, 0) or 0) > 1e-5 for k in ('tilt', 'rot')):
            raise self.HC.Stop('stage tilted or rotated')
        im = im.astype(np.float32)
        self.frames[name] = (im, ro)
        self.sc.last_ro = ro
        self.log(f"  frame {name}: {ro['mag']:.0f}x, frameTime {ro['frameTime']:.2f} s, seam row {ro['_row0']}"
                 + (', CHARGING' if ro.get('charging') else ''))
        return im, ro

    def in_range(self, x, y):
        sc = self.sc
        return all(abs(sc.clip(k, v) - v) < 1e-12 for k, v in (('stageX', x), ('stageY', y)))

    def slow(self, dwell):
        return {'dwell': self.sc.clip('dwell', dwell)} if self.sc.has('dwell') else {}

    # ---- pipeline -------------------------------------------------------------------------------------------------
    def run(self):
        HC, S = self.HC, self.S
        self.sc = sc = HC.Scope(self.sess, self.log)
        need = {'focus', 'mag', 'stageX', 'stageY', 'detector'}
        if need - set(sc.ctrl):
            raise HC.Stop(f'controls unavailable: {need - set(sc.ctrl)}')
        ro0 = self.sess.readouts()
        sc0 = ro0.get('scan') if isinstance(ro0.get('scan'), dict) else {}
        self.has_scan = 'progress' in sc0 and 'frame' in sc0
        S['start'] = {k: ro0.get(k) for k in ('mag', 'focus', 'stage', 'dwell', 'frameTime', 'detector', 'hv')}
        S['start']['stig'] = [sc.cur.get('stigX'), sc.cur.get('stigY')]
        self.log(f"schema controls: {sorted(sc.ctrl)}; actions: {sorted(sc.actions)}")
        base = dict(tilt=0, rot=0, srot=0, bsX=0, bsY=0, reduced=False, tvScan=False)
        settings = {k: v for k, v in base.items() if sc.has(k)}
        settings.update(detector='bse', mag=OVERVIEW_MAG, stageX=0.0, stageY=0.0,
                        focus=float(ro0['stage']['wd']), **self.slow(DWELL_OV))
        if sc.has('hv'):
            settings['hv'] = 5000
        sc.set(**settings)                            # one write sets up the whole overview
        self.K = float(ro0['hfw']) * float(ro0['mag'])
        self.phase('setup')

        im, ro = self.grab('overview_0')
        disk = lens_disk(im)
        if disk is None:
            disk, im, ro = self.find_lens_wide()
        self.lens = (*px_to_stage(im.shape, ro, disk[0], disk[1]), disk[2] * ro['pixel'])
        det = find_dark_square(im, disk=disk, row0=ro.get('_row0', 0))
        S['overview'] = dict(z=det.get('z'), ratio=det.get('ratio'), ok=det['ok'], reason=det.get('reason'),
                             peaks=det.get('peaks'), lens=self.lens)
        self.log(f"overview: ok {det['ok']}, z {det.get('z', 0):.1f}, ratio {det.get('ratio', 0):.2f}"
                 + (f", {det.get('reason')}" if not det['ok'] else ''))
        if det['ok']:
            x, y = px_to_stage(im.shape, ro, det['u'], det['v'])
            cands = [dict(x=x, y=y, side=det['side'] * ro['pixel'], source='overview', z=det['z'])]
        else:
            cands = self.survey(self.lens)
        self.phase('overview')
        if not cands:
            raise HC.Stop('no convincing dark square found')
        for cand in cands[:self.inspect]:
            try:
                res = self.confirm(cand)
            except RuntimeError as e:
                if isinstance(e, HC.SafetyError) or type(e).__name__ == 'TwinError':
                    raise
                self.log(f"candidate from {cand['source']} rejected: {e}")
                continue
            return self.finish(res)
        raise HC.Stop('no candidate passed zoom confirmation')

    def find_lens_wide(self):
        """V7/V6 fallback: overlapping 100x views to recover a lens outside the 200x field."""
        sc = self.sc
        for i, (dx, dy) in enumerate([(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]):
            sc.set(stageX=dx * 550e-6, stageY=dy * 475e-6, mag=100)
            im, ro = self.grab(f'wide_{i}')
            disk = lens_disk(im)
            if disk:
                return disk, im, ro
            self.guard()
        raise self.HC.Stop('no complete circular lens detected')

    def survey(self, lens):
        """V7 escalation: one survey framed on the lens, then tiles with early stopping."""
        sc = self.sc
        lx, ly, lr = lens
        base_mag = int(round(sc.clip('mag', self.K / (3.45 * lr))))
        if not self.in_range(lx, ly):
            raise self.HC.Stop('lens centre beyond stage limits')
        sc.set(stageX=lx, stageY=ly, mag=base_mag, **self.slow(DWELL_OV))
        im, ro = self.grab('survey_full')
        det = find_dark_square(im, disk=project_disk(im.shape, ro, lens), row0=ro['_row0'])
        self.log(f"survey_full: ok {det['ok']}, z {det.get('z', 0):.1f}")
        if det['ok']:
            x, y = px_to_stage(im.shape, ro, det['u'], det['v'])
            return [dict(x=x, y=y, side=det['side'] * ro['pixel'], source='survey_full', z=det['z'])]
        weak = []
        if det.get('z', 0) > 0 and 'u' in det:
            x, y = px_to_stage(im.shape, ro, det['u'], det['v'])
            weak.append(dict(x=x, y=y, side=det['side'] * ro['pixel'], source='survey_full(weak)', z=det['z']))
        order = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]
        for i, (dx, dy) in enumerate(order):
            self.guard()
            sc.set(stageX=lx + dx * .66 * lr, stageY=ly + dy * .66 * lr, mag=base_mag * 2.55)
            im, ro = self.grab(f'tile_{i}')
            det = find_dark_square(im, disk=project_disk(im.shape, ro, lens), row0=ro['_row0'])
            if 'u' in det:
                x, y = px_to_stage(im.shape, ro, det['u'], det['v'])
                c = dict(x=x, y=y, side=det['side'] * ro['pixel'], source=f'tile_{i}', z=det['z'])
                if det['ok'] and self.in_range(x, y):
                    return [c] + sorted(weak, key=lambda e: -e['z'])
                if det.get('z', 0) >= .6 * OV_Z_MIN:
                    weak.append(c)
        return sorted(weak, key=lambda e: -e['z'])

    def zoom_measure(self, name, side, ref=None):
        """Slow zoom frame + V7 measurement; charging -> one notch back (mag / NOTCH) once."""
        im, ro = self.grab(name)
        if ro.get('charging') and not getattr(self, 'zoom_notched', False):
            self.zoom_notched = True
            self.log.warn(f"charging at {ro['mag']:.0f}x: one notch back")
            self.sc.set(mag=float(ro['mag']) / NOTCH)
            im, ro = self.grab(name + '_notch')
        m = measure_zoom(im, ro, side)
        if ref is not None:
            shift = math.hypot(m['x'] - ref[0], m['y'] - ref[1])
            if shift > max(6e-6, .2 * side):
                raise RuntimeError(f'{name}: centre {shift * 1e6:.1f} um from the candidate: different feature?')
        self.log(f"  {name}: centre ({m['x'] * 1e6:.3f}, {m['y'] * 1e6:.3f}) um, sigma {m['sigma_m'] * 1e6:.3f} um, "
                 f"side {m['side_m'] * 1e6:.2f} um, z {m['det']['z']:.0f}, edge widths x {m['blur_x_m'] * 1e6:.2f} / "
                 f"y {m['blur_y_m'] * 1e6:.2f} um")
        self.S.setdefault('measurements', {})[name] = dict(
            x=m['x'], y=m['y'], sigma_m=m['sigma_m'], side_m=m['side_m'], z=m['det']['z'], blur_x_m=m['blur_x_m'],
            blur_y_m=m['blur_y_m'], snr=m['fit']['snr'], mag=ro['mag'])
        return m, ro

    def confirm(self, cand):
        """Zoom on a candidate, (focus / stig if needed), subpixel centre, stage onto it, verification (V7)."""
        sc = self.sc
        if not self.in_range(cand['x'], cand['y']):
            raise RuntimeError('candidate beyond stage limits')
        mag = sc.clip('mag', self.K * ZOOM_FILL / cand['side'])
        sc.set(stageX=cand['x'], stageY=cand['y'], mag=mag, **self.slow(DWELL_ZOOM))
        m1, ro = self.zoom_measure('zoom_0', cand['side'], ref=(cand['x'], cand['y']))
        self.phase('zoom')
        need, why = needs_focus(m1)
        do = self.focus_mode == 'always' or (self.focus_mode == 'auto' and need)
        self.log(f"focus / stig: {'yes' if do else 'no'} ({self.focus_mode}: {why})")
        self.S['focus_gate'] = dict(mode=self.focus_mode, needed=need, why=why, done=do)
        if do:
            self.focus_stig(m1, ro)
            self.phase('focus / stig')
            sc.set(stageX=m1['x'], stageY=m1['y'], mag=float(ro['mag']), **self.slow(DWELL_ZOOM))
            m1, ro = self.zoom_measure('zoom_1', m1['side_m'], ref=(m1['x'], m1['y']))
        est, side = (m1['x'], m1['y']), m1['side_m']
        sc.set(stageX=float(est[0]), stageY=float(est[1]))
        checks = [m1]
        for cycle in range(2):
            m2, ro = self.zoom_measure(f'verify_{cycle}', side)
            checks.append(m2)
            d = math.hypot(m2['x'] - est[0], m2['y'] - est[1])
            self.log(f'  verification {cycle}: change {d * 1e6:.3f} um')
            if d > max(1.5e-6, 4 * math.hypot(checks[-2]['sigma_m'], m2['sigma_m'])):
                raise RuntimeError(f'zoom and verification disagree by {d * 1e6:.2f} um')
            w = np.array([1 / max(c['sigma_m'], 2e-8) ** 2 for c in checks[-2:]])
            est = tuple(float(np.average([c[k] for c in checks[-2:]], weights=w)) for k in ('x', 'y'))
            if math.hypot(est[0] - ro['stage']['x'], est[1] - ro['stage']['y']) <= .6e-6:
                break
            sc.set(stageX=float(est[0]), stageY=float(est[1]))
        self.phase('verify')
        return dict(x=est[0], y=est[1], side=side, ro=ro, checks=checks)

    # ---- focus / stig ---------------------------------------------------------------------------------------------
    def medium_dwell(self, ro):
        """Dwell for a ~FOCUS_FRAME_S frame (never below MIN_FRAME_S), from the current frameTime / dwell ratio."""
        sc = self.sc
        if not sc.has('dwell'):
            return {}
        d0 = float(sc.cur.get('dwell') or ro.get('dwell') or 1e-6)
        ft0 = float(ro.get('frameTime') or 1.0)
        d = d0 * FOCUS_FRAME_S / ft0 if ft0 > 0 else 1e-6
        return {'dwell': sc.clip('dwell', max(d, d0 * MIN_FRAME_S / ft0 if ft0 > 0 else d))}

    def focus_stig(self, m, ro):
        HC, sc, log, S = self.HC, self.sc, self.log, self.S
        mag_z = float(ro['mag'])
        f0 = float(sc.cur.get('focus'))
        s0 = {k: float(sc.cur.get(k) or 0.0) for k in ('stigX', 'stigY') if sc.has(k)}
        out = dict(focus0=f0, stig0=s0)
        met = iso_metric()
        md = self.medium_dwell(ro)
        # a. rough focus at low mag (capped: +-2 depth steps, one extension, no widening; flat = keep focus)
        mag_r = max(float(OVERVIEW_MAG), mag_z / 2.6)
        sc.set(mag=mag_r, **md)
        img, ro_r = sc.frame()
        log(f'  medium frames: dwell {sc.cur.get("dwell")}, frameTime {ro_r.get("frameTime")}')
        if float(ro_r.get('frameTime') or 1) < MIN_FRAME_S and sc.has('dwell'):
            sc.set(dwell=sc.clip('dwell', float(sc.cur['dwell']) * MIN_FRAME_S / float(ro_r['frameTime']) * 1.2))
        dstep = HC.depth_step(self.K / mag_r / 1024)
        r1 = HC.focus_bracket(sc, met, centre=f0, step=dstep, n_each_side=2, n_avg=1, log=log, max_extend=1,
                              max_widen=0)
        if r1['status'] in ('flat', 'too few valid points'):
            sc.set(focus=f0)
            log('  rough focus: flat curve -> focus kept at the working distance')
        out['rough_focus'] = r1
        # b. stig on the ring lattice + square at the zoom mag (coarse -> fine per axis, flat -> restore)
        if s0:
            sc.set(mag=mag_z)
            sc.frame()                       # settle after the mag change (not scored)

            def sweep(ax, offsets):
                c0 = float(sc.cur.get(ax) or 0.0)
                pts = []
                for o in offsets:
                    v = sc.clip(ax, c0 + o)
                    sc.set(**{ax: v})
                    img_, ro_ = sc.frame()
                    val = met(img_, ro_)
                    pts.append((v, float(val) if val is not None else float('nan')))
                best, status = sweep_best([p[0] for p in pts], [p[1] for p in pts])
                if best is None:
                    best = c0
                sc.set(**{ax: sc.clip(ax, best)})
                log(f'  {ax} sweep ({status}): best {best:+.3f}; curve '
                    + ' '.join(f'{x:+.2f}:{y:.4g}' for x, y in pts))
                return dict(best=best, status=status, curve=pts)
            out['stigX'] = sweep('stigX', STIG_COARSE)
            out['stigY'] = sweep('stigY', STIG_COARSE)
            if out['stigX']['status'] != 'flat' or out['stigY']['status'] != 'flat':
                # astigmatism corrected -> best focus moves: one capped bracket at the zoom mag before the fine pass
                fz = float(sc.cur.get('focus'))
                rz = HC.focus_bracket(sc, met, centre=fz, step=HC.depth_step(self.K / mag_z / 1024), n_each_side=2,
                                      n_avg=1, log=log, max_extend=1, max_widen=0)
                if rz['status'] in ('flat', 'too few valid points'):
                    sc.set(focus=fz)
                out['focus_after_stig'] = rz
                out['stigX_fine'] = sweep('stigX', STIG_FINE)
                out['stigY_fine'] = sweep('stigY', STIG_FINE)
            else:
                sc.set(**s0)
                log('  stig: both coarse curves flat -> original stig restored')
        # c. half-step focus bracket at the zoom mag (gap-particle lesson: fine_focus.py never returned 'ok' live, so
        #    it is not called; +-2 half depth steps, flat = keep). The final view is a LOWER mag: no further touch-up.
        self.guard(reserve_actions=20)
        sc.set(mag=mag_z, **md)
        fc = float(sc.cur.get('focus'))
        r2 = HC.focus_bracket(sc, met, centre=fc, step=0.5 * HC.depth_step(self.K / mag_z / 1024), n_each_side=2,
                              n_avg=1, log=log, max_extend=1, max_widen=0)
        if r2['status'] in ('flat', 'too few valid points'):
            sc.set(focus=fc)
        out['focus_check'] = r2
        self.focus_status = r2['status']
        out['focus'] = sc.cur.get('focus')
        out['stig'] = [sc.cur.get('stigX'), sc.cur.get('stigY')]
        log(f"  focus / stig done: focus {out['focus']}, stig {out['stig']} (status {self.focus_status})")
        S['focus_stig'] = out

    # ---- finish ---------------------------------------------------------------------------------------------------
    def final_view(self, x, y, side):
        """Final view only as large as needed (square ~final_px), photo, re-detect; charging -> one notch back."""
        HC, sc, log = self.HC, self.sc, self.log
        mag = sc.clip('mag', HC.mag_for(self.K, side, self.final_px))
        sc.set(mag=mag, **self.slow(DWELL_ZOOM))
        shot = None
        for attempt in range(2):
            ph = HC.photo(sc, self.sess, log) if 'photo' in (sc.actions or ()) else None
            if ph is None:
                img, ro = self.grab(f'final_live_{attempt}')
                src = 'live slow frame'
            else:
                img, ro = np.asarray(ph[0], np.float32), dict(ph[1], _row0=0)
                self.frames[f'final_photo_{attempt}'] = (img, ro)
                src = 'photo'
            shot = (img, ro, src)
            if not ro.get('charging') or attempt == 1:
                break
            log.warn(f"charging on the final view at {ro['mag']:.0f}x: one notch back")
            if ph is not None:
                for name in ('resume', 'live', 'unfreeze'):
                    if name in (sc.actions or ()):
                        self.sess.act(name)
                        break
            sc.set(mag=float(ro['mag']) / NOTCH)
        img, ro, src = shot
        px = float(ro['pixel'])
        h, w = np.shape(img)
        det = find_dark_square(img, expected=side / px, near=(w / 2, h / 2), near_radius=.25 * w,
                               row0=int(ro.get('_row0', 0)))
        out = dict(source=src, mag=ro['mag'], pixel=px, charging=bool(ro.get('charging')), det_z=det.get('z'),
                   det_ok=det.get('ok'))
        if 'u' in det:
            dx, dy = px_to_stage((h, w), ro, det['u'], det['v'])
            out.update(u=det['u'], v=det['v'], side_px=det['side'], offset_m=math.hypot(dx - x, dy - y))
        self.log.image('final', img, marks=[(det['u'], det['v'], det['side'] / 2)] if 'u' in det else (),
                       caption=f"{ro['mag']:.0f}x {src}")
        return out, ro

    def finish(self, res):
        HC, sc, log, S = self.HC, self.sc, self.log, self.S
        x, y, side = res['x'], res['y'], res['side']
        sig = [c['sigma_m'] for c in res['checks']]
        log(f'answer estimate: x = {x:.6e} m, y = {y:.6e} m ({x * 1e6:+.3f}, {y * 1e6:+.3f}) um, side '
            f'{side * 1e6:.2f} um, sigma {min(sig) * 1e6:.3f} um')
        fv, ro = self.final_view(x, y, side)
        S['final_view'] = fv
        self.phase('final view')
        st = ro.get('stage') or {}
        checks = {
            'found_in_final_view': fv.get('det_z') is not None and (fv.get('det_z') or 0) >= OV_Z_MIN,
            'size_px>=15': (fv.get('side_px') or 0) >= 15.0,
            'centred<=max(2px,1um)': (fv.get('offset_m') if fv.get('offset_m') is not None else 1.0)
            <= max(2 * fv['pixel'], 1e-6),
            'in_view': 'u' in fv and fv['side_px'] / 2 + 2 <= fv['u'] <= 1021 - fv['side_px'] / 2
            and fv['side_px'] / 2 + 2 <= fv['v'] <= 765 - fv['side_px'] / 2,
            'size_consistent': abs((fv.get('side_px') or 0) * fv['pixel'] / side - 1) <= .25,
            'stage_on_target<=1.5um': math.hypot(float(st.get('x', 1)) - x, float(st.get('y', 1)) - y) <= 1.5e-6,
            'verified': len(res['checks']) >= 2,
            'not_charging': not fv['charging'],
            'detector_bse': ro.get('detector', 'bse') == 'bse',
            'no_alarm': not ro.get('touchAlarm') and not getattr(sc, 'alarm', False),
            'focus_ok': self.focus_status != 'too few valid points',
        }
        S['checks'] = checks
        for k, v in checks.items():
            log(f'  check {k:<24} {"ok" if v else "FAIL"}')
        ans = dict(x=float(x), y=float(y))
        S['answer'] = ans
        if not all(checks.values()):
            log('NOT answering: a final check failed (' + ', '.join(k for k, v in checks.items() if not v) + ')')
            return ans
        if not self.submit_ok:
            log('all checks passed; no answer sent (run with --submit-practice to answer the practice)')
            return ans
        r = self.sess.submit(x=ans['x'], y=ans['y'])
        S['verdict'] = r
        log(f'PRACTICE answer sent -> {r}')
        return ans

    def save_frames(self):
        d = self.log.dir
        for name, (im, ro) in self.frames.items():
            try:
                np.save(os.path.join(d, f'{name}.npy'), np.asarray(im, np.float32))
                with open(os.path.join(d, f'{name}.json'), 'w', encoding='utf-8') as fh:
                    json.dump(ro, fh, indent=1, default=str)
                if name.startswith(('overview', 'zoom', 'verify', 'survey')):
                    self.log.image(name, im, caption=f"{name} {ro.get('mag', 0):.0f}x")
            except Exception as e:                       # noqa: BLE001
                self.log(f'  (saving {name} failed: {e})')


# ==== offline replay ====================================================================================================

def replay(folder, log=print):
    """Offline analysis of a saved run folder (V7's overview_*/zoom_*/verify_* .npy + .json). No network.
    Returns rows: overview frames -> detector result; zoom / verify frames -> V7 measurement + edge widths."""
    names = sorted(f[:-4] for f in os.listdir(folder) if f.endswith('.npy'))
    names.sort(key=lambda n: (0 if n.startswith(('overview', 'survey', 'wide', 'tile')) else 1, n))
    rows, side_m = [], None
    for n in names:
        p = os.path.join(folder, n + '.json')
        if not os.path.exists(p):
            continue
        im = np.load(os.path.join(folder, n + '.npy'))
        with open(p, encoding='utf-8') as fh:
            ro = json.load(fh)
        row = dict(frame=n, mag=ro['mag'])
        if ro['mag'] <= 400:
            disk = lens_disk(im)
            if disk is None:
                row['result'] = 'no lens'
            else:
                d = find_dark_square(im, disk=disk, row0=ro.get('_row0', 0))
                row.update(ok=d['ok'], z=d.get('z'), ratio=d.get('ratio'))
                if 'u' in d:
                    x, y = px_to_stage(im.shape, ro, d['u'], d['v'])
                    row.update(x=x, y=y, side_m=d['side'] * ro['pixel'])
                    if d['ok']:
                        side_m = side_m or d['side'] * ro['pixel']
        else:
            try:
                m = measure_zoom(im, ro, side_m or 30e-6)
                row.update(ok=True, x=m['x'], y=m['y'], side_m=m['side_m'], sigma_m=m['sigma_m'],
                           blur_x_m=m['blur_x_m'], blur_y_m=m['blur_y_m'], needs_focus=needs_focus(m))
            except RuntimeError as e:
                row.update(ok=False, result=str(e))
        rows.append(row)
        log(row)
    return rows


# ==== entry point =======================================================================================================

def solve(client, sandbox=False, submit=False, focus_mode='always', final_px=FINAL_PX, seed=None, log=None, root=None):
    """``root``: output parent (default hunt_runs/; files go to <root>/patch_etched/)."""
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
    solver = PatchSolver(sess, log, submit=submit and not sandbox, focus_mode=focus_mode, final_px=final_px,
                         budget=budget)
    ans = None
    try:
        ans = solver.run()
    except (HC.Stop, RuntimeError) as e:
        if isinstance(e, HC.SafetyError):
            raise
        log(f'STOP: {e}')
        log.summary['stopped'] = str(e)
    finally:
        try:
            log.summary['run_state'] = (sess.state() or {}).get('run')
        except Exception:                                # noqa: BLE001
            pass
        log.summary['writes'] = sess.writes
        log.summary['frames'] = getattr(getattr(solver, 'sc', None), 'frames', None)
        solver.save_frames()
        p = log.save()
        log(f'summary: {p}')
        sess.close()
    return dict(answer=ans, summary=log.summary, solver=solver, session=sess)


def build_parser():
    ap = argparse.ArgumentParser(description='PRACTICE-ONLY etched-patch (missing pillars) solver for ' + PRACTICE_ID,
                                 allow_abbrev=False)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox session, no answer')
    g.add_argument('--replay', metavar='FOLDER', help='offline analysis of a saved run folder (no network)')
    ap.add_argument('--focus', choices=('auto', 'always', 'never'), default='always',
                    help='focus / stig step (default always; auto = only when the square edges look clearly blurred; '
                         'never = V7 behaviour, focus stays at the working distance)')
    ap.add_argument('--final-px', type=float, default=FINAL_PX, help='square side in the final view [px] (>= 20)')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    return ap


def main(argv=None):
    _purge_helper_modules()
    a = build_parser().parse_args(argv)
    if a.replay:
        replay(a.replay)
        return 0
    if a.final_px < 20:
        print('--final-px must be >= 20 (the answer needs >= 15 px with margin)')
        return 2
    import hunt_common as HC
    client = HC.client_from_env()
    try:
        from semtwin import TwinError
    except Exception:                                    # noqa: BLE001
        TwinError = RuntimeError                         # noqa: N806
    try:
        r = solve(client, sandbox=a.sandbox, submit=a.submit_practice, focus_mode=a.focus, final_px=a.final_px,
                  seed=a.seed)
        return 0 if r and r.get('answer') else 1
    except HC.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    except TwinError as e:
        print(f'server refused: {getattr(e, "status", "")} {getattr(e, "code", "")}: {getattr(e, "detail", e)}')
        return 2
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
