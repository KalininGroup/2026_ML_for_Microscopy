"""Proposal: scan-control discovery, dwell policy and a noise-robust blob detector for hunt_particle_find.py.

Offline only, numpy only. Every function is pure (no instrument call) except ``slow_look``, which takes a
``Scope``-like object (``set(**kv)``, ``frame() -> (img, ro)``, ``lim(k)``, ``has(k)``, ``cur``).

Why ``detect_blobs`` (v1) fails on the dark BSE practice image
  * Its noise is ``noise_sigma`` (median |horizontal difference|) divided by 3 for the 3x3 box blur. Both steps
    assume white Gaussian noise. Real scan noise is correlated ALONG the scan line (detector bandwidth), and at
    low counts it is shot noise (sigma grows with the signal) with clipping at 0. Horizontal differences then
    under-estimate sigma, and the blur reduces correlated noise by much less than 3x: the z-map is inflated and
    k = 8 lets through 4-6 px blobs that are elongated along the scan (aspect 1.9-2.8 in the practice log).
  * Size enters the score only as log(area); a 5 um speck can outrank a large particle with less peak contrast.

``detect_blobs_v2``
  * Measures the noise of the *filtered residual itself* (robust MAD, per tile, interpolated): correct for any
    noise colour, blur and signal dependence (local noise map), no white-noise assumption.
  * Hysteresis segmentation (seed at ``k_seed``, grow to ``k_grow``) so a blurred large particle is segmented
    to its real size, and an integrated SNR (sum of z over the blob / sqrt(area x correlation area)).
  * Rejects elongated / sparse blobs (stricter for small ones) and blobs smaller than ``min_diam_px``
    (default: a resolved blob, >= 3 px or 2 x the measured blur, whichever is larger).
  * Ranks by size RELATIVE to the population of compact blobs in the frame (``size_rel``), integrated SNR,
    compactness and isolation. ``rerank_population`` repeats the size ranking over all merged survey detections.
  Same return format as ``detect_blobs`` plus extra keys (snr_int, size_rel, sigma_local, k_used).
"""
from __future__ import annotations

import math
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(_HERE))

from hunt_particle_find import block_background, box_blur, label, region_stats  # noqa: E402

FULL = 65535.0

# ---- scan controls ---------------------------------------------------------------------------------------------

_PATTERNS = {
    # role: regex on the control key (case-insensitive)
    'dwell': r'^(dwell|dwelltime|dwell_time|pixeldwell)$',
    'reduced': r'^(reduced|reducedarea|reduced_area|roi)$',
    'rsize': r'^(rsize|reducedsize|roisize|roi_size)$',
    'line_avg': r'(line.?av|lineint|line.?integ|lavg)',
    'frame_avg': r'(frame.?av|frame.?integ|favg|^avg$|^average|navg|nframes|integrat)',
    'resolution': r'^(res|resolution|scanres|scan_res|scanresolution|step|scanstep|binning|scanbin)$',
    'speed': r'(scan.?speed|^speed$|scanrate)',
}


def scan_controls(schema):
    """Scan knobs available in ``schema`` (``Session.schema()`` dict or a list of control dicts).

    Returns:
        dict: role -> {'key', 'min', 'max', 'options', 'value'} for each role found among
        dwell, reduced, rsize, line_avg, frame_avg, resolution, speed. Missing roles are absent. ``'_unknown'``
        lists keys that look scan-related (contain scan/avg/integr/res/dwell) but matched no role, so the lead can
        log them on the live microscope.
    """
    ctl = schema.get('controls', schema) if isinstance(schema, dict) else schema
    out, unknown = {}, []
    for c in ctl:
        k = str(c.get('key', ''))
        kl = k.lower()
        hit = None
        for role, pat in _PATTERNS.items():
            if re.search(pat, kl):
                hit = role
                break
        entry = {'key': k, 'min': c.get('min'), 'max': c.get('max'), 'options': c.get('options'),
                 'value': c.get('value')}
        if hit and hit not in out:
            out[hit] = entry
        elif re.search(r'(scan|avg|integr|dwell|^res|tvres)', kl):
            unknown.append(entry)
    if unknown:
        out['_unknown'] = unknown
    return out


def frame_time_model(dwell, ft_ref, dwell_ref, reduced_frac=1.0, overhead=0.0):
    """Frame time [s] at ``dwell``, scaled from one measured ``frameTime`` (``ft_ref`` at ``dwell_ref``).

    ``overhead`` [s] is a per-frame constant (line flyback etc.) if two dwells were measured; else 0.
    """
    return overhead + (ft_ref - overhead) * (dwell / dwell_ref) * reduced_frac


def choose_dwell(scan, *, z_ref=None, dwell_ref=None, z_need=12.0, ft_per_dwell=1.6 * 1024 * 768,
                 n_frames=7, t_max=30.0, d_default=1e-6, d_cap=4e-6):
    """Survey dwell: the shortest dwell that should give the particle ``z_need`` integrated SNR, within budget.

    SNR grows as sqrt(dwell) (shot noise). With no measurement yet (``z_ref`` None) return a fast default.

    Args:
        scan: ``scan_controls(...)`` result (dwell limits).
        z_ref, dwell_ref: integrated SNR (``snr_int``) of the best candidate measured at ``dwell_ref``.
        z_need: target integrated SNR (>= 12 separates a real blob from noise with a wide margin).
        ft_per_dwell: frame time / dwell [s/s] (measure: readouts frameTime / dwell; fake 1.26e6, practice
            log ~1.3e6..2.1e6).
        n_frames: number of survey frames that will use this dwell.
        t_max: simulated-time budget for those frames [s].
        d_default: dwell when nothing is measured; d_cap: never survey slower than this.

    Returns:
        float: dwell [s], clipped to the schema range.
    """
    lo = (scan.get('dwell') or {}).get('min') or 1e-7
    hi = (scan.get('dwell') or {}).get('max') or 1e-4
    if z_ref is None or dwell_ref is None or z_ref <= 0:
        d = d_default
    else:
        d = dwell_ref * (z_need / z_ref) ** 2
    d_budget = t_max / max(n_frames * ft_per_dwell, 1e-9)
    d = min(d, d_budget, d_cap)
    return float(min(max(d, lo), hi))


# ---- noise -----------------------------------------------------------------------------------------------------

def noise_sigma_v2(img):
    """White-noise-equivalent pixel sigma from differences ACROSS scan lines (rows are scanned independently, so
    vertical differences are not reduced by the detector bandwidth along x). Also returns the horizontal
    estimate; ratio h/v < 0.8 means noise correlated along the scan line (v1's estimator is then too low)."""
    a = np.asarray(img, np.float64)
    dv = np.abs(np.diff(a, axis=0)).ravel()
    dh = np.abs(np.diff(a, axis=1)).ravel()
    sv = max(1.4826 * float(np.median(dv)) / math.sqrt(2.0), 1e-6)
    sh = max(1.4826 * float(np.median(dh)) / math.sqrt(2.0), 1e-6)
    return sv, sh


def local_noise_map(f, block):
    """Robust local sigma of a zero-mean residual ``f``: 1.4826 x tile median |f|, interpolated; floored at 0.5 x
    the global value so a flat clipped tile cannot make the threshold vanish."""
    m = block_background(np.abs(f), block) * 1.4826
    g = 1.4826 * float(np.median(np.abs(f)))
    return np.maximum(m, 0.5 * max(g, 1e-6))


def corr_area(f, sample=256):
    """Noise correlation area [px] of a residual: 1 / sum of the normalised autocorrelation over +-3 px,
    estimated on the central ``sample`` x ``sample`` block with the brightest/darkest 2 % clipped."""
    h, w = f.shape
    y0, x0 = max(0, h // 2 - sample // 2), max(0, w // 2 - sample // 2)
    b = f[y0:y0 + sample, x0:x0 + sample].astype(np.float64)
    lo, hi = np.percentile(b, (2, 98))
    b = np.clip(b, lo, hi)
    b = b - b.mean()
    v = float((b * b).mean()) or 1e-12
    s = 0.0
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            a1 = b[max(0, dy):b.shape[0] + min(0, dy), max(0, dx):b.shape[1] + min(0, dx)]
            a2 = b[max(0, -dy):b.shape[0] + min(0, -dy), max(0, -dx):b.shape[1] + min(0, -dx)]
            s += max(float((a1 * a2).mean()) / v, 0.0)
    return max(s, 1.0)


# ---- detector --------------------------------------------------------------------------------------------------

def detect_blobs_v2(img, pixel, *, block=96, blur=1, scales=(1, 2, 4), k_seed=6.0, k_grow=3.0, min_diam_px=None,
                    max_diam_px=None, polarities=('bright', 'dark'), border=3, max_aspect_small=1.8, max_aspect=2.6,
                    min_fill=0.35, return_info=False):
    """Compact blobs with a measured (not assumed) noise level. Drop-in for ``detect_blobs``.

    Args:
        img: frame (uint16 or float). pixel: [m].
        block: background tile [px]; >= 3 x the largest particle diameter expected in px.
        blur: box-blur radius of the finest scale (kept for detect_blobs compatibility; used if ``scales`` None).
        scales: box-blur radii of a matched-filter bank. Each scale is normalised by its OWN measured local noise and
            the per-pixel maximum z is segmented: a large faint particle (per-pixel SNR ~1 at few electrons/pixel)
            is found at radius 4 although no 3x3 average reaches k. Diameters are corrected for the kernel.
        k_seed: a component must contain a pixel beyond this many LOCAL sigmas of the filtered residual.
        k_grow: the component extends over the connected pixels beyond this level (hysteresis).
        min_diam_px: smallest accepted diameter [px]; default max(3, 2 x blur + 1).
        max_aspect_small / max_aspect: elongation limit for blobs < 8 px / larger blobs.
        min_fill: minimum fill of the bounding box.
        return_info: also return a dict with the noise diagnostics.

    Returns:
        list[dict] sorted by score (and info dict if ``return_info``). Keys as ``detect_blobs`` (u, v, diam_px,
        diam_half_px, diam_m, area_px, fill, aspect, peak_z, polarity, border, ann_frac, n_similar, score) plus
        snr_int, size_rel, sigma_local, k_used.
    """
    a = np.asarray(img, np.float64)
    h, w = a.shape
    bg = block_background(box_blur(a, 1), block)
    res = a - bg
    scales = tuple(scales) if scales else (blur,)
    z, zscale, sig = None, None, None
    for r_ in scales:
        f_ = box_blur(res, r_) if r_ else res
        s_ = local_noise_map(f_, max(32, block // 2, 16 * r_))
        z_ = f_ / s_
        if z is None:
            z, zscale, sig, f = z_, np.full(z_.shape, r_, np.int16), s_, f_
            z1 = z_
        else:
            better = np.abs(z_) > np.abs(z)
            z = np.where(better, z_, z)
            zscale = np.where(better, r_, zscale)
    carea = corr_area(f)
    sv, sh = noise_sigma_v2(a)
    min_diam_px = min_diam_px if min_diam_px is not None else 3.0
    max_diam_px = max_diam_px or 0.45 * min(h, w)
    sig_mask = np.abs(z) > k_grow
    cands, comps_all = [], []
    for pol in polarities:
        sgn = 1.0 if pol == 'bright' else -1.0
        zs = sgn * z
        lab, n = label(zs > k_grow)
        if n == 0:
            continue
        st = region_stats(lab, n, zs)
        ys, xs, lab_p, v = st['_pix']
        zsum = np.bincount(lab_p, sgn * z1[ys, xs], n + 1)
        half = v >= 0.5 * st['peak'][lab_p]
        area_half = np.bincount(lab_p[half], minlength=n + 1).astype(float)
        for i in range(1, n + 1):
            A = st['area'][i]
            if st['peak'][i] < k_seed or A < 3:
                continue
            d_seg = 2 * math.sqrt(A / math.pi)
            r_k = int(zscale[int(round(st['cy'][i])), int(round(st['cx'][i]))])
            d_full = max(d_seg - 1.4 * r_k, 0.5 * d_seg) if r_k > blur else d_seg   # remove the kernel growth
            bw, bh = st['x1'][i] - st['x0'][i] + 1, st['y1'][i] - st['y0'][i] + 1
            fill = A / (bw * bh)
            tr = st['vxx'][i] + st['vyy'][i]
            det = st['vxx'][i] * st['vyy'][i] - st['vxy'][i] ** 2
            disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
            aspect = math.sqrt((tr / 2 + disc) / max(tr / 2 - disc, 1e-9))
            snr_int = float(zsum[i] / math.sqrt(A * carea))
            comps_all.append((st['cx'][i], st['cy'][i], A, d_full, aspect, fill))
            if d_full < min_diam_px or d_full > max_diam_px:
                continue
            if fill < min_fill or aspect > (max_aspect_small if d_full < 8 else max_aspect):
                continue
            on_border = (st['x0'][i] < border or st['y0'][i] < border or st['x1'][i] >= w - border
                         or st['y1'][i] >= h - border)
            cands.append(dict(u=float(st['cx'][i]), v=float(st['cy'][i]), area_px=float(A), diam_px=d_full,
                              diam_half_px=max(2 * math.sqrt(area_half[i] / math.pi), 1.0), diam_m=d_full * pixel,
                              fill=float(fill), aspect=float(aspect), peak_z=float(st['peak'][i]), snr_int=snr_int,
                              polarity=pol, border=bool(on_border), scale_px=r_k,
                              sigma_local=float(sig[int(st['cy'][i]), int(st['cx'][i])]), k_used=k_seed,
                              _label=i, _lab=lab))
    info = dict(sigma_v=sv, sigma_h=sh, corr_ratio=sh / sv, corr_area=carea,
                sigma_filtered=float(np.median(sig)), n_components=len(comps_all))
    if not cands:
        return ([], info) if return_info else []
    allc = np.array(comps_all)
    compact = allc[(allc[:, 4] < 2.0) & (allc[:, 5] > 0.35)]
    pop_d = float(np.median(compact[:, 3])) if len(compact) >= 3 else float(min_diam_px)
    for c in cands:
        r = c['diam_px'] / 2
        r_in, r_out = 1.3 * r + 2, max(2.5 * r + 4, r + 8)
        x0, x1 = int(max(0, c['u'] - r_out)), int(min(w, c['u'] + r_out + 1))
        y0, y1 = int(max(0, c['v'] - r_out)), int(min(h, c['v'] + r_out + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - c['u'], yy - c['v'])
        ring = (rr >= r_in) & (rr <= r_out)
        own = c['_lab'][y0:y1, x0:x1] == c['_label']
        c['ann_frac'] = float((sig_mask[y0:y1, x0:x1] & ring & ~own).sum() / max(ring.sum(), 1))
        dist = np.hypot(allc[:, 0] - c['u'], allc[:, 1] - c['v'])
        ratio = allc[:, 2] / c['area_px']
        c['n_similar'] = int(((dist > 0.5) & (dist < max(8 * r, 25)) & (ratio > 0.4) & (ratio < 2.5)).sum())
        c['size_rel'] = c['diam_px'] / max(pop_d, 1.0)
        c['score'] = _score(c)
        del c['_label'], c['_lab']
    cands.sort(key=lambda c: -c['score'])
    return (cands, info) if return_info else cands


def _score(c):
    s_size = 1.0 + 2.0 * math.log(max(c['size_rel'], 0.5))          # relative size dominates
    s_size = max(s_size, 0.2)
    s_snr = math.log1p(min(c['snr_int'], 500.0) / 6.0)
    s_shape = min(max((c['fill'] - 0.35) / 0.35, 0.0), 1.0) * math.exp(-max(0.0, c['aspect'] - 1.3) * 2)
    s_iso = (1 - c['ann_frac']) ** 2 / (1 + max(0, c['n_similar'] - 1))
    prior = 1.0 if c['polarity'] == 'bright' else 0.85
    return s_size * s_snr * s_shape * s_iso * prior * (0.3 if c['border'] else 1.0)


def rerank_population(merged):
    """Recompute ``size_rel`` and ``score`` over all merged survey candidates (call after ``merge_candidates``):
    the large particle is the size outlier of the whole survey, not only of its frame. In place; returns list."""
    ds = np.array([c['diam_m'] for c in merged if c.get('aspect', 1) < 2.0]) if merged else np.zeros(0)
    if len(ds) >= 3:
        med = float(np.median(ds))
        for c in merged:
            c['size_rel'] = c['diam_m'] / med
            if 'snr_int' in c:
                c['score'] = _score(c) * (1.0 + 0.15 * min(c.get('seen', 1) - 1, 2))
    merged.sort(key=lambda c: -c['score'])
    return merged


def is_ambiguous(cands, ratio=0.6, snr_min=12.0):
    """True when a confirmation look is worth its time: the best candidate is weak (snr_int < ``snr_min``) or the
    runner-up scores within ``ratio`` of it."""
    if not cands:
        return True
    if cands[0]['snr_int'] < snr_min:
        return True
    return len(cands) > 1 and cands[1]['score'] > ratio * cands[0]['score']


# ---- confirmation ----------------------------------------------------------------------------------------------

def confirm_candidate(img, pixel, cand, expect_uv=None, *, search_px=None, k_seed=6.0, snr_min=10.0,
                      size_tol=(0.5, 2.0), block=None):
    """Re-detect ``cand`` (a survey candidate with diam_m, polarity) in a new (slower / averaged / zoomed) frame.

    Args:
        img, pixel: the confirmation frame (any magnification).
        expect_uv: where the candidate should be [px] (default: frame centre).
        search_px: search radius [px] (default 0.35 x frame height).
        snr_min: integrated SNR required.
        size_tol: accepted ratio of measured to expected diameter.

    Returns:
        dict: confirmed (bool), reason (str), blob (dict | None, detect_blobs_v2 format, with dx, dy from the
        frame centre), n_found (blobs of the right polarity in the search window).
    """
    h, w = img.shape
    eu, ev = expect_uv if expect_uv is not None else ((w - 1) / 2, (h - 1) / 2)
    exp_px = cand['diam_m'] / pixel
    block = block or int(min(max(3 * exp_px, 48), 512))
    search_px = search_px or 0.35 * h
    found = detect_blobs_v2(img, pixel, block=block, k_seed=k_seed, polarities=(cand.get('polarity', 'bright'),),
                            min_diam_px=max(3.0, 0.3 * exp_px), max_diam_px=0.9 * min(h, w))
    near = [c for c in found if math.hypot(c['u'] - eu, c['v'] - ev) <= search_px]
    if not near:
        return dict(confirmed=False, reason='nothing in the search window', blob=None, n_found=0)
    ok = [c for c in near if size_tol[0] <= c['diam_px'] / exp_px <= size_tol[1]]
    if not ok:
        best = max(near, key=lambda c: c['score'])
        return dict(confirmed=False, reason=f"size {best['diam_px'] / exp_px:.2f} x expected", blob=best,
                    n_found=len(near))
    b = min(ok, key=lambda c: math.hypot(c['u'] - eu, c['v'] - ev) / search_px
            + 0.7 * abs(math.log(c['diam_px'] / exp_px)) - 0.05 * math.log1p(c['score']))
    b = dict(b, dx=b['u'] - (w - 1) / 2, dy=b['v'] - (h - 1) / 2)
    if b['snr_int'] < snr_min:
        return dict(confirmed=False, reason=f"weak (snr_int {b['snr_int']:.1f})", blob=b, n_found=len(near))
    return dict(confirmed=True, reason='ok', blob=b, n_found=len(near))


def slow_look(scope, *, dwell=None, n_avg=1, reduced=None, rsize=None, **move):
    """Acquire a low-noise frame: optional stage move / dwell / reduced area in ONE ``set`` (one action), then
    ``n_avg`` consecutive frames averaged in software (waits only: no extra action).

    Averaging n frames at dwell d has the same shot noise as one frame at n x d, but the decision to take the
    extra frames can be made after seeing the first one. Does NOT restore the previous settings (fold the restore
    into the caller's next ``set`` to save an action).

    Returns:
        tuple: (mean image float64, last read-outs, previous values of the changed controls).
    """
    kv = dict(move)
    if dwell is not None and scope.has('dwell') and abs(float(scope.cur.get('dwell') or 0) - dwell) > 1e-12:
        kv['dwell'] = dwell
    if reduced is not None and scope.has('reduced') and bool(scope.cur.get('reduced')) != bool(reduced):
        kv['reduced'] = bool(reduced)
    if rsize is not None and scope.has('rsize') and scope.cur.get('rsize') != rsize:
        kv['rsize'] = rsize
    prev = {k: scope.cur.get(k) for k in kv}
    if kv:
        scope.set(**kv)
    acc, ro = None, None
    for _ in range(max(1, int(n_avg))):
        im, ro = scope.frame()
        acc = im.astype(np.float64) if acc is None else acc + im
    return acc / max(1, int(n_avg)), ro, prev


# ---- low-magnification slow survey -------------------------------------------------------------------------------

def res_step(res_value):
    """'512x384' -> 2 (image() is always 1024 x 768; each scanned value covers step x step image pixels)."""
    try:
        return max(1, int(round(1024 / int(str(res_value).lower().split('x')[0]))))
    except (ValueError, ZeroDivisionError):
        return 1


def detect_on_res(img, pixel, step=1, **kw):
    """``detect_blobs_v2`` on a frame scanned at a lower ``res`` (expanded to 1024 x 768 by the client): detect on
    the native grid (img[::step, ::step], pixel x step) and return u, v, diam_px, area_px in 1024 x 768 pixels.
    v1's ``noise_sigma`` collapses on expanded frames (adjacent copies differ by 0): thousands of false blobs."""
    if step <= 1:
        return detect_blobs_v2(img, pixel, **kw)
    sub = np.asarray(img)[::step, ::step]
    kw.setdefault('block', max(32, 96 // step))
    kw.setdefault('scales', (1, 2) if step >= 2 else (1, 2, 4))
    out = detect_blobs_v2(sub, pixel * step, **kw)
    for c in out:
        c['u'] = c['u'] * step + (step - 1) / 2
        c['v'] = c['v'] * step + (step - 1) / 2
        c['diam_px'] *= step
        c['diam_half_px'] *= step
        c['area_px'] *= step * step
    return out


def frame_time_live(dwell, step=1, overhead=0.584, per_line=True):
    """Live frame time model [s]: overhead + pixels x dwell (practice log: 1.056 s at 0.6 us, 1024x768).
    ``per_line``: the overhead scales with the number of lines (unverified; False = constant)."""
    n = (1024 // step) * (768 // step)
    return (overhead / step if per_line else overhead) + n * dwell


def survey_scan_settings(scan, *, n_frames=2, t_max=24.0, dose_target=3.9, overhead=0.584):
    """Scan settings for the low-magnification (minimum mag) survey that identifies the particle.

    Dose, not resolution, decides detection: the integrated SNR of a blob grows with the total pixel time of the
    frame, T = pixels x dwell (offline: T ~ 4 s found a weak 10-30 um particle in 100 % of fields where 0.47 s,
    the start setting, found it in 0 %). Prefer 1024 x 768 (10 um = 8 px at 100x) with dwell = T / 786432,
    clipped to the dwell range; drop to 512 x 384 only if the dwell limit or the time budget requires it.

    Args:
        scan: ``scan_controls`` result. n_frames: frames needed to cover the stage range at minimum mag.
        t_max: simulated-time budget for the survey frames [s]. dose_target: T [s].

    Returns:
        dict: controls to set (dwell, and res if the control exists), plus '_t_frame' (estimated s),
        '_step', '_dose' (T).
    """
    dlo = (scan.get('dwell') or {}).get('min') or 1e-7
    dhi = (scan.get('dwell') or {}).get('max') or 1e-5
    opts = (scan.get('resolution') or {}).get('options') or []
    steps = sorted({res_step(o) for o in opts} | {1}) if opts else [1]
    best = None
    for st in steps:
        if st > 2:
            break                                   # 4 x 4 blocks: a 10 um particle is ~2 native px at 100x
        n = (1024 // st) * (768 // st)
        d = min(max(dose_target / n, dlo), dhi)
        t = frame_time_live(d, st, overhead)
        if n_frames * t > t_max:
            d = min(max((t_max / n_frames - overhead / st) / n, dlo), dhi)
            t = frame_time_live(d, st, overhead)
        cand = (n * d, -st, d, st, t)
        if best is None or cand[0] > best[0] * 1.25:   # keep full res unless the lower res gives > 25 % more dose
            best = cand
    T, _, d, st, t = best
    out = {'dwell': float(d)}
    if 'resolution' in scan and opts:
        out[scan['resolution']['key']] = next((o for o in opts if res_step(o) == st), opts[0])
    out.update(_t_frame=t, _step=st, _dose=T)
    return out
