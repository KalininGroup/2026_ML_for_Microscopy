"""Drop-in manual-focus functions for hunt_particle_find.py (practice-only solver). numpy only, offline-tested.

Root causes of the flat coarse sweep of run 20261216-233557 (see proposals/test_focus.py):
  * ``sharpness`` = gradient energy after a 5x5 box blur. On a dark, sparse BSE frame almost all of that energy is
    pixel noise, which does not depend on focus, so the relative change over +-1.5 mm stayed below the 5 % test.
    The 5x5 blur also removes exactly the 0.5..2 px blur differences that carry the focus information at 100x.
  * ``feature_rich_box`` and the reduced-vs-feature box choice compare noise-dominated energies, so the
    featureless centre box always "wins" (e_centre >= 0.3 e_rich).
  * On 'flat' the step is tripled around the SAME centre, so the second round re-samples wd and wd +- 3 step.
    ``curve_peak`` then fits a parabola through duplicate x values: numpy RankWarning, and the answer is the
    duplicated sample wd + 3 step = 11.331 mm, exactly the focus the run ended at.

Here: noise-floor-subtracted multi-band sharpness (a detection significance, ~0 on pure noise), a feature region
chosen from a frame with an explicit "no visible features" outcome, a duplicate-safe closed-form peak, and a
bounded coarse-to-fine sweep that reports 'no_info' instead of wandering.

Scope interface used (same as hunt_particle_find.Scope): set(**kv), frame(extra=0) -> (img, ro), lim(k), has(k),
cur (dict), alarm (bool), frame_time().
"""
from __future__ import annotations

import math

import numpy as np

FULL = 65535.0
DEFAULT_SCALES = (0, 1, 2, 4, 8)      # box radii [px]; bands are differences of consecutive levels


# ---- helpers ---------------------------------------------------------------------------------------------------------

def _box_blur(a, r):
    """Mean over a (2r+1)^2 window, edge padded (same as hunt_particle_find.box_blur)."""
    a = np.asarray(a, np.float64)
    if r <= 0:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def pixel_noise(a):
    """Pixel noise sigma from the median absolute adjacent-pixel difference (x and y averaged; robust to edges)."""
    a = np.asarray(a, np.float64)
    dx = np.median(np.abs(np.diff(a, axis=1)))
    dy = np.median(np.abs(np.diff(a, axis=0)))
    return max(1.4826 * 0.5 * float(dx + dy) / math.sqrt(2.0), 1e-6)


def native(img, box=None):
    """Undo pixel-replication upsampling (a low ``res`` frame returned as 1024x768): returns (array, box, k)."""
    a = np.asarray(img, np.float64)
    k = 1
    while a.shape[0] >= 8 and a.shape[1] >= 8 and a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0 \
            and np.array_equal(a[:, 0::2], a[:, 1::2]) and np.array_equal(a[0::2], a[1::2]):
        a = a[::2, ::2]
        k *= 2
    if box is not None and k > 1:
        box = tuple(int(v // k) for v in box)
    return a, box, k


_FLOOR_CACHE = {}


def _band_noise_factors(scales):
    """sum(k^2) of each band kernel (white-noise variance gain) and the kernel area (for the z normalisation)."""
    key = tuple(scales)
    if key not in _FLOOR_CACHE:
        out = []
        for r0, r1 in zip(scales[:-1], scales[1:]):
            n0, n1 = (2 * r0 + 1) ** 2, (2 * r1 + 1) ** 2
            out.append((1.0 / n0 - 1.0 / n1, float(n1)))   # box r0 lies inside box r1: sum(b0 b1) = 1/n1
        _FLOOR_CACHE[key] = out
    return _FLOOR_CACHE[key]


def _bands(a, scales):
    levels = [_box_blur(a, r) for r in scales]
    return [levels[i] - levels[i + 1] for i in range(len(scales) - 1)]


def _crop(img, box, margin):
    h, w = img.shape
    if box is None:
        box = (0, 0, w, h)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    X0, Y0, X1, Y1 = max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin)
    return np.asarray(img, np.float64)[Y0:Y1, X0:X1], (x0 - X0, y0 - Y0, x0 - X0 + (x1 - x0), y0 - Y0 + (y1 - y0))


# ---- sharpness -------------------------------------------------------------------------------------------------------

def sharpness_v2(img, box=None, scales=DEFAULT_SCALES, sigma=None, directional=False, info=False):
    """Noise-robust sharpness of ``img`` inside ``box`` (x0, y0, x1, y1).

    Band-pass (difference of box blurs at radii ``scales``) energy in excess of the white-noise floor
    sigma^2 * sum(k^2), expressed as a detection significance: sum over bands of excess / std(noise estimate).
    Pure noise gives ~0 (std ~ sqrt(n_bands)); visible structure gives large positive values that grow as the
    image gets sharper. It is invariant to contrast/brightness changes. ``sigma`` (pixel noise) is measured from
    the box by default.

    Returns:
        float q, or with ``directional`` (q, ex, ey, ed1, ed2) (noise-subtracted gradient energies of the finest
        two bands, in units of their noise floor - for the astigmatism split), or with ``info`` a dict
        {q, sigma, floor, raw, contrast (raw/floor), bands, n_px} (plus ex.. when directional).
    """
    rmax = max(scales)
    img, box, _k = native(img, box)
    a, (bx0, by0, bx1, by1) = _crop(img, box, rmax + 2)
    sig = float(sigma) if sigma else pixel_noise(a[by0:by1, bx0:bx1])
    bands = _bands(a, scales)
    fac = _band_noise_factors(scales)
    n_px = max(1, (by1 - by0) * (bx1 - bx0))
    q, raw_t, floor_t, per = 0.0, 0.0, 0.0, []
    for B, (f, area) in zip(bands, fac):
        e = float((B[by0:by1, bx0:bx1] ** 2).mean())
        fl = sig * sig * f
        sd = fl * math.sqrt(2.0 * area / n_px)           # std of the noise-energy estimate
        z = (e - fl) / max(sd, 1e-30)
        q += z
        raw_t += e / fl
        floor_t += 1.0
        per.append(z)
    out = dict(q=q, sigma=sig, floor=floor_t, raw=raw_t, contrast=raw_t / floor_t, bands=per, n_px=n_px)
    if directional:
        # gradient of the fine band-limited image (levels 0..2): white-noise gain measured on an impulse
        r_hi = scales[min(2, len(scales) - 1)]
        G = a - _box_blur(a, r_hi)
        imp = np.zeros((4 * r_hi + 9, 4 * r_hi + 9))
        imp[imp.shape[0] // 2, imp.shape[1] // 2] = 1.0
        Gi = imp - _box_blur(imp, r_hi)
        ops = (lambda g: g[1:-1, 2:] - g[1:-1, :-2], lambda g: g[2:, 1:-1] - g[:-2, 1:-1],
               lambda g: (g[2:, 2:] - g[:-2, :-2]) / math.sqrt(2), lambda g: (g[2:, :-2] - g[:-2, 2:]) / math.sqrt(2))
        Gc = G[max(0, by0 - 1):by1 + 1, max(0, bx0 - 1):bx1 + 1]
        dirs = []
        for op in ops:
            fl = sig * sig * float((op(Gi) ** 2).sum())
            dirs.append(float((op(Gc) ** 2).mean()) / fl - 1.0)
        out.update(ex=dirs[0], ey=dirs[1], ed1=dirs[2], ed2=dirs[3])
        if not info:
            return (q, dirs[0], dirs[1], dirs[2], dirs[3])
    return out if info else q


def excess_map(img, scales=DEFAULT_SCALES, sigma=None):
    """Per-pixel band-energy excess over the noise floor, in units of the floor of each band, summed over bands
    with the same weights as sharpness_v2 (so a window mean of it is proportional to sharpness_v2)."""
    a = np.asarray(img, np.float64)
    sig = float(sigma) if sigma else pixel_noise(a)
    m = np.zeros_like(a)
    for B, (f, area) in zip(_bands(a, scales), _band_noise_factors(scales)):
        fl = sig * sig * f
        m += (B * B - fl) / (fl * math.sqrt(2.0 * area))
    return m, sig


def pick_feature_box(img, size, scales=DEFAULT_SCALES, valid=None, margin=None, min_z=10.0, sigma=None):
    """The ``size`` = (w, h) window of ``img`` with the most structure above the noise floor.

    ``valid`` optional (x0, y0, x1, y1) region the window must lie in (e.g. the fresh part of a reduced frame);
    ``margin`` keeps clear of the frame edge and the scan-edge rim (default max(8, h/16)).

    Returns:
        (box, fig): box (x0, y0, x1, y1) and a dict {z: significance of the window (sharpness_v2 of it),
        z_centre: same for the centred window, contrast: raw/floor, features: z >= min_z, sigma}.
        With ``features`` False do not trust a focus sweep scored on this frame.
    """
    a0 = np.asarray(img, np.float64)
    a, _, kk = native(a0)
    if kk > 1:                                         # work at the native resolution, report full-size boxes
        b, f = pick_feature_box(a, (max(8, size[0] // kk), max(8, size[1] // kk)), scales,
                                None if valid is None else tuple(v // kk for v in valid),
                                None if margin is None else margin // kk, min_z, sigma)
        f['box_centre'] = tuple(v * kk for v in f['box_centre'])
        f['native_k'] = kk
        return tuple(v * kk for v in b), f
    h, w = a.shape
    bw, bh = int(size[0]), int(size[1])
    margin = int(max(8, h // 16) if margin is None else margin)
    vx0, vy0, vx1, vy1 = valid or (0, 0, w, h)
    sub = a[vy0:vy1, vx0:vx1]
    m, sig = excess_map(sub, scales, sigma)
    sm = _box_blur(m, max(1, min(bw, bh) // 2))
    hh, ww = sm.shape
    mask = np.zeros_like(sm, bool)
    ly0, ly1 = bh // 2 + margin, hh - bh // 2 - margin
    lx0, lx1 = bw // 2 + margin, ww - bw // 2 - margin
    if ly1 <= ly0 or lx1 <= lx0:                      # window larger than the region: take the centred one
        cy, cx = hh // 2, ww // 2
    else:
        mask[ly0:ly1, lx0:lx1] = True
        cy, cx = np.unravel_index(np.argmax(np.where(mask, sm, -np.inf)), sm.shape)
    box = (int(vx0 + cx - bw // 2), int(vy0 + cy - bh // 2), int(vx0 + cx + bw // 2), int(vy0 + cy + bh // 2))
    fi = sharpness_v2(a, box, scales, sigma=sig, info=True)
    cbox = ((w - bw) // 2, (h - bh) // 2, (w + bw) // 2, (h + bh) // 2)
    zc = sharpness_v2(a, cbox, scales, sigma=sig)
    return box, dict(z=fi['q'], z_centre=zc, contrast=fi['contrast'], features=bool(fi['q'] >= min_z), sigma=sig,
                     box_centre=cbox)


def rsize_covering(box, shape, lo=10, hi=60, pad=6):
    """Smallest centred reduced-area size [%] whose fresh area contains ``box`` (with ``pad`` px and the
    reduced_box rim margin of hunt_particle_find), or None when it would have to be the full frame."""
    h, w = shape
    x0, y0, x1, y1 = box
    fx = 2 * max(w / 2 - x0, x1 - w / 2) + 2 * pad
    fy = 2 * max(h / 2 - y0, y1 - h / 2) + 2 * pad
    r = int(math.ceil(100 * max(fx / w, fy / h) / 0.8))     # reduced_box keeps the inner 80 %
    r = max(lo, r)
    return r if r <= hi else None


def candidate_box(shape, uv, diam_px, grow=2.2, min_px=24):
    """Box around a candidate at pixel (u, v) of diameter ``diam_px``: the particle and its edge."""
    h, w = shape
    s = max(min_px, grow * diam_px)
    u, v = uv
    return (int(max(0, u - s / 2)), int(max(0, v - s / 2)), int(min(w, u + s / 2)), int(min(h, v + s / 2)))


# ---- peak ------------------------------------------------------------------------------------------------------------

def _merge_dupes(fs, q, tol):
    o = np.argsort(fs)
    fs, q = np.asarray(fs, float)[o], np.asarray(q, float)[o]
    F, Q, N = [], [], []
    for f, v in zip(fs, q):
        if F and abs(f - F[-1] / N[-1]) <= tol:
            F[-1] += f
            Q[-1] += v
            N[-1] += 1
        else:
            F.append(f)
            Q.append(v)
            N.append(1)
    N = np.array(N, float)
    return np.array(F) / N, np.array(Q) / N


def curve_peak_v2(fs, q, tol=None):
    """Focus of the maximum of a sharpness curve. Duplicate-safe, no polyfit on raw metres (no RankWarning).

    Repeated focus values (within ``tol``, default 1e-3 of the smallest spacing or 1e-9 m) are averaged. Vertex of
    the parabola through the best sample and its neighbours, in closed form on offsets from the best sample.

    Returns:
        (focus, status): 'ok', 'edge' (best at an end of the range), 'flat' (no curvature), 'single'.
    """
    fs, q = np.asarray(fs, float), np.asarray(q, float)
    if len(fs) == 0:
        raise ValueError('no samples')
    if tol is None:
        u = np.unique(fs)
        tol = max(1e-9, 1e-3 * float(np.min(np.diff(u)))) if len(u) > 1 else 1e-9
    f, v = _merge_dupes(fs, q, tol)
    if len(f) < 3:
        return float(f[int(np.argmax(v))]), 'single' if len(f) == 1 else 'edge'
    i = int(np.argmax(v))
    if i == 0 or i == len(v) - 1:
        return float(f[i]), 'edge'
    h0, h2 = f[i - 1] - f[i], f[i + 1] - f[i]
    y0, y1, y2 = v[i - 1], v[i], v[i + 1]
    det = h0 * h2 * (h0 - h2)
    a = ((y0 - y1) * h2 - (y2 - y1) * h0) / det
    b = (h0 * h0 * (y2 - y1) - h2 * h2 * (y0 - y1)) / det
    if not a < 0:
        return float(f[i]), 'flat'
    t = -b / (2 * a)
    return float(f[i] + np.clip(t, h0, h2)), 'ok'


# ---- sweep -----------------------------------------------------------------------------------------------------------

def _centroid_peak(fs, q):
    f, v = _merge_dupes(fs, q, 1e-9)
    i = int(np.argmax(v))
    lo, hi = max(0, i - 3), min(len(v), i + 4)
    wgt = np.clip(v[lo:hi] - np.median(v), 0, None)
    return float((wgt * f[lo:hi]).sum() / wgt.sum()) if wgt.sum() > 0 else float(f[i])


def focus_sweep_v2(scope, centre, step, n=7, box=None, rsize=None, wd=None, max_dev=1e-3, img=None,
                   region_px=96, pick_controls=None, sweep_controls=None, rsize_max=60, min_z=10.0, k_sigma=5.0, n_refine=2, min_step=None, max_rounds=6,
                   directional=False, after=None, log=print, label_=''):
    """Bounded coarse-to-fine manual focus scored only on a region with visible features.

    Region: ``box`` if given; otherwise the ``region_px`` square window with the strongest structure (normally
    the particle or the brightest dust) of ``img`` - pass the slow, high-SNR low-mag survey frame - or of a fresh
    full frame taken with ``pick_controls`` (e.g. dict(dwell=4e-6) or dict(res='512x384', dwell=2.4e-6)).
    If the centred reduced area (<= ``rsize_max`` %) can hold the window, sweep frames are reduced-area frames of
    the smallest covering size (cheap); else full frames with ``sweep_controls`` (e.g. lower res + longer dwell).
    ``rsize`` forces a reduced size (box then the best window inside it). Restore res/dwell with ``after``.

    Policy: n samples centre +- step; never outside wd +- ``max_dev`` (and the focus limits); samples already taken
    are re-used, never re-acquired. The last sample of round 1 is re-acquired once without a set (0 actions) to
    measure the metric's own noise. A curve is *informative* when (max - min) > k_sigma * noise and the peak has
    q >= min_z. Not informative: one explicit wide look over the whole wd +- max_dev range; still nothing ->
    status 'no_info', focus restored to its value at entry. Peak at an end: move (status 'bound' at the limit).
    Interior peak: refine (step / 3, n = 5) up to ``n_refine`` times or until step <= ``min_step``.

    Returns:
        dict: focus, best_q, samples [(f, q, ex, ey, ed1, ed2)], status, step, informative, contrast (peak q over
        the metric noise), region (box, rsize, z, features), noise_q, bounds, frames, actions
        (+ split_xy, split_diag with ``directional``).
    """
    f_entry = float(scope.cur.get('focus', centre))
    wd = centre if wd is None else wd
    lo, hi = wd - max_dev, wd + max_dev
    flo, fhi = scope.lim('focus') if scope.has('focus') else (None, None)
    lo, hi = max(lo, flo if flo is not None else -np.inf), min(hi, fhi if fhi is not None else np.inf)
    frames = actions = 0
    region = {}
    first_restore = {}

    # -- region with visible features: chosen on a (preferably slow, high-SNR, low-mag) frame
    if box is None:
        if img is None:
            restore = {k: scope.cur.get(k) for k in (pick_controls or {}) if k in scope.cur}
            scope.set(reduced=False, **(pick_controls or {}))
            actions += 1
            img, _ = scope.frame(extra=scope.frame_time() if pick_controls else 0.0)
            frames += 1
            if restore:
                first_restore.update(restore)
        H_, W_ = img.shape
        rp = int(region_px)
        if rsize:
            from_r = _rbox(img.shape, rsize)
            box, fig = pick_feature_box(img, (min(rp, from_r[2] - from_r[0] - 4), min(rp, from_r[3] - from_r[1] - 4)),
                                        valid=from_r, margin=2, min_z=min_z)
        else:
            box, fig = pick_feature_box(img, (rp, rp), min_z=min_z)
            rsize = rsize_covering(box, img.shape, hi=rsize_max)
        region = dict(box=box, rsize=rsize, z=fig['z'], z_centre=fig['z_centre'], features=fig['features'],
                      contrast=fig['contrast'], sigma=fig['sigma'], native_k=fig.get('native_k', 1))
        log(f"  focus region{label_}: box {box}, z {fig['z']:.1f} (centred window {fig['z_centre']:.1f}), "
            f"{'reduced ' + str(rsize) + ' %' if rsize else 'full frames' + (' ' + str(sweep_controls) if sweep_controls else '')}"
            + ('' if fig['features'] else ' - NO VISIBLE FEATURE at the current focus: sweep result will be checked'))
    else:
        region = dict(box=box, rsize=rsize, z=None, features=None)

    first = dict(first_restore)
    first.update(dict(reduced=True, rsize=int(rsize)) if rsize else dict(reduced=False, **(sweep_controls or {})))
    samples = {}
    order = []
    noise_q = None
    status = 'none'
    widened = False
    refines = 0

    def sample(f, repeat=False):
        nonlocal first, frames, actions, noise_q
        if repeat:
            img_, _ = scope.frame()
        else:
            kv = dict(focus=float(f), **first)
            scope.set(**kv)
            actions += 1
            extra = 0.0
            if first:                                   # first frame after a scan change is not clean
                extra = 1.2 * scope.frame_time()
            img_, _ = scope.frame(extra=extra)
            first = {}
        frames += 1
        s = sharpness_v2(img_, box, directional=True)
        return s

    def q_noise():
        # metric noise: measured repeat if any, at least the white-noise expectation sqrt(n_bands)
        nb = len(DEFAULT_SCALES) - 1
        return max(math.sqrt(nb), noise_q or 0.0)

    for rnd in range(max_rounds):
        fs = np.clip(centre + step * (np.arange(n) - n // 2), lo, hi)
        new = [float(f) for f in np.unique(fs) if all(abs(f - g) > 0.05 * step for g in samples)]
        for f in new:
            samples[f] = sample(f)
            order.append(f)
            if scope.alarm:
                break
        if rnd == 0 and order and not scope.alarm:
            r = sample(order[-1], repeat=True)
            noise_q = abs(r[0] - samples[order[-1]][0]) / math.sqrt(2)
            samples[order[-1]] = tuple((np.array(r) + np.array(samples[order[-1]])) / 2)
        if scope.alarm:
            status = 'alarm'
            break
        F = np.array(sorted(samples))
        Q = np.array([samples[f][0] for f in F])
        best, st = curve_peak_v2(F, Q)
        span = float(Q.max() - Q.min())
        informative = span > k_sigma * q_noise() and Q.max() >= min_z
        if not informative:
            if not widened and step * (n // 2) < 0.99 * max_dev:
                widened = True
                centre, step = wd, max_dev / (n // 2)       # one explicit look over the whole allowed range
                status = 'widen'
                log(f'  focus{label_}: curve not informative (span {span:.1f}, noise {q_noise():.1f}, '
                    f'peak {Q.max():.1f}); one wide look over wd +- {max_dev * 1e3:.1f} mm')
                continue
            status = 'no_info'
            break
        if st == 'edge':
            at_bound = (best <= lo + 1e-12) or (best >= hi - 1e-12)
            if at_bound:
                status = 'bound'
                break
            centre = float(np.clip(best + np.sign(best - centre) * step * (n // 2), lo, hi)) if best != centre else best
            status = 'edge'
            continue
        if refines < n_refine and (min_step is None or step / 3 >= min_step):
            refines += 1
            centre, step, n = best, step / 3, 5
            status = 'refine'
            continue
        status = 'ok' if st == 'ok' else st
        break

    F = np.array(sorted(samples))
    Q = np.array([samples[f][0] for f in F])
    best, st2 = curve_peak_v2(F, Q)
    informative = status not in ('no_info', 'alarm', 'none') and float(Q.max() - Q.min()) > k_sigma * q_noise()
    if not informative:
        best = f_entry
    contrast = float(Q.max() / q_noise())
    out = dict(focus=float(best), best_q=float(Q.max()), samples=[(f,) + tuple(samples[f]) for f in order],
               status=status, step=float(step), informative=bool(informative), contrast=contrast, region=region,
               noise_q=float(q_noise()), bounds=(float(lo), float(hi)), frames=frames, actions=actions + 1,
               curve=[(float(f), float(q)) for f, q in zip(F, Q)])
    if directional:
        A = np.array([(f,) + tuple(samples[f]) for f in F])
        out.update(split_xy=_centroid_peak(A[:, 0], A[:, 2]) - _centroid_peak(A[:, 0], A[:, 3]),
                   split_diag=_centroid_peak(A[:, 0], A[:, 4]) - _centroid_peak(A[:, 0], A[:, 5]))
    scope.set(focus=float(best), **(after or {}))
    log(f'  focus sweep v2{label_}: {frames} frames, {status}, best {best * 1e3:.4f} mm, step {step * 1e6:.1f} um, '
        f'peak q {Q.max():.1f}, noise {q_noise():.1f}, informative {informative}; curve '
        + ' '.join(f'{f * 1e3:.3f}:{q:.0f}' for f, q in zip(F, Q)))
    return out


def _rbox(shape, rsize):
    """Same as hunt_particle_find.reduced_box."""
    h, w = shape
    bw, bh = w * rsize // 100, h * rsize // 100
    mx, my = max(4, bw // 10), max(4, bh // 10)
    return ((w - bw) // 2 + mx, (h - bh) // 2 + my, (w + bw) // 2 - mx, (h + bh) // 2 - my)


def coarse_step(pixel, lo=60e-6, hi=0.5e-3):
    """Coarse step at the survey magnification: ~300 px of beam convergence (alpha 3 mrad -> 1 px blur)."""
    return float(np.clip(300 * pixel, lo, hi))


def fine_focus_on_candidate(scope, uv, diam_px, img, wd, step=None, log=print, robust=True, **kw):
    """Fine focus at an intermediate magnification on a candidate at pixel ``uv`` of ``img`` (the current frame).

    Default (``robust``): fine_focus_robust - particle edge metric + fitted peak (see there). ``robust=False``: the
    old focus_sweep_v2 path (box sharpness, 3-point parabola). Call BEFORE the final zoom.
    """
    if robust:
        return fine_focus_robust(scope, uv, diam_px, img, wd, step=step, log=log, **kw)
    ro_pix = kw.pop('pixel', None)
    box = candidate_box(img.shape, uv, diam_px)
    rs = rsize_covering(box, img.shape)
    if step is None:
        step = float(np.clip(300 * (ro_pix or 1e-7), 5e-6, 0.2e-3))
    centre = float(scope.cur.get('focus', wd))
    return focus_sweep_v2(scope, centre, step, n=kw.pop('n', 7), box=box, rsize=rs, wd=wd, log=log,
                          label_=kw.pop('label_', ' (fine, on the candidate)'), **kw)


def verify_sharp(img, box, min_z=10.0):
    """After a zoom: is the region in focus enough to see features? Returns (ok, info)."""
    i = sharpness_v2(img, box, info=True)
    return bool(i['q'] >= min_z), i


# ---- robust particle focus (live run 20261217-105425: one-sample spike chosen) -----------------------------------------

_GRAD_GAIN = {}


def _grad_gain(r):
    """White-noise variance gain of (box blur r) + central-difference gradient (gx^2 + gy^2)."""
    if r not in _GRAD_GAIN:
        rng = np.random.default_rng(0)
        z = _box_blur(rng.standard_normal((160, 160)), r)
        gx, gy = (z[1:-1, 2:] - z[1:-1, :-2]) / 2, (z[2:, 1:-1] - z[:-2, 1:-1]) / 2
        _GRAD_GAIN[r] = float((gx[8:-8, 8:-8] ** 2 + gy[8:-8, 8:-8] ** 2).mean())
    return _GRAD_GAIN[r]


def particle_edge_sharpness(img, uv, diam_px, info=False):
    """Focus metric of ONE particle: noise-floor-subtracted edge-gradient energy in an annulus around the particle
    edge, divided by the squared particle/background contrast (cf. rim_score of previous_work loose_particle_v5_3).

    For a disc edge blurred by sigma it is ~ 1/sigma, independent of brightness, contrast and dose darkening (which
    scale gradient and contrast together). Works at the native scan resolution (undoes pixel replication). The
    centre is re-found in each frame (brightness-weighted, polarity from the contrast), so small drift is harmless.

    Returns float q (nan when no particle contrast), or with ``info`` a dict {q, contrast, sigma, centre, r}.
    """
    a, _, k = native(img)
    u, v = uv[0] / k, uv[1] / k
    R = max(1.5, 0.5 * diam_px / k)
    W = int(math.ceil(2.4 * R + 6))
    h, w = a.shape
    x0, x1, y0, y1 = max(0, int(u) - W), min(w, int(u) + W + 1), max(0, int(v) - W), min(h, int(v) + W + 1)
    c = a[y0:y1, x0:x1]
    nan = float('nan')
    if c.shape[0] < 8 or c.shape[1] < 8:
        return dict(q=nan) if info else nan
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    sig = pixel_noise(c)
    for _ in range(2):                                   # re-centre on the particle (polarity from contrast)
        rr = np.hypot(xx - u, yy - v)
        inside, bg = rr < 0.6 * R, (rr > 1.9 * R) & (rr < 2.4 * R + 5)
        if inside.sum() < 3 or bg.sum() < 8:
            break
        b = float(np.median(c[bg]))
        wgt = np.clip((c - b) * np.sign(np.median(c[inside]) - b), 0, None) * (rr < 1.5 * R)
        if wgt.sum() > 0:
            u, v = float((wgt * xx).sum() / wgt.sum()), float((wgt * yy).sum() / wgt.sum())
    rr = np.hypot(xx - u, yy - v)
    inside, bg = rr < 0.6 * R, (rr > 1.9 * R) & (rr < 2.4 * R + 5)
    if inside.sum() < 3 or bg.sum() < 8:
        return dict(q=nan) if info else nan
    # blur-invariant contrast: particle flux (sum over r < 1.9 R above the background) over the disc area
    con = float((c[rr < 1.9 * R] - np.median(c[bg])).sum() / (math.pi * R * R))
    rb = 1 if R >= 4 else 0
    z = _box_blur(c, rb)
    gx, gy = (z[1:-1, 2:] - z[1:-1, :-2]) / 2, (z[2:, 1:-1] - z[:-2, 1:-1]) / 2
    g2 = gx * gx + gy * gy
    ann = ((rr > 0.35 * R) & (rr < 1.65 * R + 2))[1:-1, 1:-1]
    e = float(g2[ann].mean()) - sig * sig * _grad_gain(rb)
    q = nan if abs(con) < 3 * sig / math.sqrt(max(1.0, math.pi * R * R)) else float(e / (con * con) * R)
    if info:
        return dict(q=q, contrast=con, sigma=sig, centre=(u * k, v * k), r=R * k)
    return q


def robust_peak(fs, q, f_lo=None, f_hi=None):
    """Focus of the peak of q(f) from a fit of q = C + A / sqrt(B^2 + (f - f0)^2) to ALL samples.

    Grid search over f0 and B (A >= 0, C by linear least squares), with outlier rejection (residual > 3.5 robust
    sigma, worst first, while >= 5 samples remain), so a single spike cannot set the answer: the peak must be
    supported by its neighbours. Falls back to a 3-point median-smoothed maximum when the fit fails.

    Returns (f0, status, info): status 'ok', 'edge' (f0 at an end of the sampled range), 'fallback'.
    """
    fs, q = np.asarray(fs, float), np.asarray(q, float)
    ok = np.isfinite(q)
    fs, q = fs[ok], q[ok]
    if len(fs) < 4:
        i = int(np.argmax(q)) if len(q) else 0
        return (float(fs[i]) if len(fs) else float('nan')), 'fallback', {}
    fmin, fmax = float(fs.min()), float(fs.max())
    span = fmax - fmin
    lo = fmin - 0.15 * span if f_lo is None else f_lo
    hi = fmax + 0.15 * span if f_hi is None else f_hi
    d = np.diff(np.unique(fs))
    dmin = float(d.min()) if len(d) else span
    F0 = np.linspace(lo, hi, 241)
    Bs = dmin * np.geomspace(0.3, max(1.0, 3 * span / max(dmin, 1e-15)), 14)
    def _fit(fk, qk):
        best = None
        D = fk[None, :] - F0[:, None]
        for B in Bs:
            X = 1.0 / np.sqrt(B * B + D * D)
            xm, ym = X.mean(1, keepdims=True), qk.mean()
            Xc, yc = X - xm, qk - ym
            A = np.maximum((Xc * yc).sum(1) / np.maximum((Xc * Xc).sum(1), 1e-300), 0)
            Cc = ym - A * xm[:, 0]
            sse = ((qk[None, :] - Cc[:, None] - A[:, None] * X) ** 2).sum(1)
            j = int(np.argmin(sse))
            if best is None or sse[j] < best[0]:
                best = (float(sse[j]), float(F0[j]), float(B), float(A[j]), float(Cc[j]))
        return best

    keep = np.ones(len(fs), bool)
    best = _fit(fs, q)
    if len(fs) >= 6:                                    # leave-one-out: drop the sample that does not fit
        trials = []
        for i in range(len(fs)):
            m = np.ones(len(fs), bool)
            m[i] = False
            trials.append((_fit(fs[m], q[m]), i))
        (b1, i1) = min(trials, key=lambda t: t[0][0])
        s1 = math.sqrt(b1[0] / max(1, len(fs) - 1 - 4))
        _, f1, B1, A1, C1 = b1
        r1 = q[i1] - (C1 + A1 / math.sqrt(B1 * B1 + (fs[i1] - f1) ** 2))
        if abs(r1) > 4.0 * s1:
            keep[i1] = False
            best = b1
    sse, f0, B, A, C = best
    info = dict(B=B, A=A, C=C, kept=int(keep.sum()), rejected=[float(f) for f in fs[~keep]])
    if A <= 0:
        o = np.argsort(fs)
        qs = np.convolve(np.pad(q[o], 1, mode='edge'), np.ones(3) / 3, 'valid')
        return float(fs[o][int(np.argmax(qs))]), 'fallback', info
    edge = f0 <= fmin + 0.02 * span or f0 >= fmax - 0.02 * span
    return f0, 'edge' if edge else 'ok', info


def fine_focus_robust(scope, uv, diam_px, img, wd, step=None, pixel=None, n=7, n2=5, n_refine=1, max_dev=1e-3,
                      after=None, log=print, label_=' (fine robust, on the candidate)', max_actions=15, **_ignored):
    """Particle focus: particle_edge_sharpness on each frame, robust_peak over all samples.

    Pass 1: ``n`` samples centre + k*step in centre-out alternating order (0, +1, -1, +2, -2, ...) so dose
    darkening / drift is symmetric and cannot shift the peak. Fitted peak at an end: one more ``n2`` pass shifted
    that way. Then ``n_refine`` passes of ``n2`` samples at step/3 around the fitted peak (the first one IS the
    re-measurement of the chosen focus); final fit on all samples. Same reduced-area frame as before.
    <= ``max_actions`` scope.set calls. Falls back to the old sweep if the particle has no measurable contrast.

    Returns a focus_sweep_v2-style dict (focus, status, informative, samples, curve, region, frames, actions...).
    """
    f_entry = float(scope.cur.get('focus', wd))
    if step is None:
        step = float(np.clip(300 * (pixel or 1e-7), 5e-6, 0.2e-3))
    flo, fhi = scope.lim('focus') if scope.has('focus') else (None, None)
    lo = max(wd - max_dev, flo if flo is not None else -np.inf)
    hi = min(wd + max_dev, fhi if fhi is not None else np.inf)
    box = candidate_box(img.shape, uv, diam_px)
    rs = rsize_covering(box, img.shape)
    first = dict(reduced=True, rsize=int(rs)) if rs else dict(reduced=False)
    if not np.isfinite(particle_edge_sharpness(img, uv, diam_px)):
        log(f'  fine focus{label_}: particle contrast not measurable; old sweep')
        return fine_focus_on_candidate(scope, uv, diam_px, img, wd, step=step, log=log, robust=False, pixel=pixel,
                                       n_refine=n_refine, after=after, max_dev=max_dev)
    S = []
    st_ = dict(frames=0, actions=0, uv=tuple(uv), first=first)

    def sample(f):
        f = float(np.clip(f, lo, hi))
        scope.set(focus=f, **st_['first'])
        st_['actions'] += 1
        img_, _ = scope.frame(extra=1.2 * scope.frame_time() if st_['first'] else 0.0)
        st_['frames'] += 1
        st_['first'] = {}
        inf = particle_edge_sharpness(img_, st_['uv'], diam_px, info=True)
        if np.isfinite(inf.get('q', np.nan)):
            cu, cv = inf['centre']
            if math.hypot(cu - st_['uv'][0], cv - st_['uv'][1]) < 0.5 * diam_px:
                st_['uv'] = (cu, cv)
        S.append((f, inf['q']))

    def pas(c, st, m, remeasure=False):
        ks = [0]
        for j in range(1, m // 2 + 1):
            ks += [j, -j]
        for kk in ks[:m]:
            if st_['actions'] >= max_actions - 1 or scope.alarm:
                return
            f = float(np.clip(c + kk * st, lo, hi))
            if (kk == 0 and remeasure) or all(abs(f - g) > 0.3 * st for g, _ in S):
                sample(f)

    def fit():
        F = np.array([s[0] for s in S])
        Q = np.array([s[1] for s in S])
        return robust_peak(F, Q, max(lo, F.min() - 0.5 * step), min(hi, F.max() + 0.5 * step))

    pas(f_entry, step, n)
    best, st, inf = fit()
    if st == 'edge' and not scope.alarm:
        c = float(np.clip(best + np.sign(best - f_entry) * 2 * step, lo, hi))
        pas(c, step, n2)
        best, st, inf = fit()
    s2 = step
    for _ in range(max(0, n_refine)):
        if scope.alarm:
            break
        s2 /= 3
        pas(best, s2, n2, remeasure=True)
        best, st, inf = fit()
    F = np.array([s[0] for s in S])
    Q = np.array([s[1] for s in S])
    fin = np.isfinite(Q)
    o = np.argsort(F[fin])
    noise = 1.4826 * float(np.median(np.abs(np.diff(Q[fin][o])))) / math.sqrt(2) if fin.sum() > 2 else 0.0
    span = float(np.nanmax(Q) - np.nanmin(Q)) if fin.any() else 0.0
    informative = bool(fin.sum() >= 4 and st != 'fallback' and span > 0.15 * abs(np.nanmax(Q)))
    status = 'alarm' if scope.alarm else ('ok' if st == 'ok' else st)
    if not informative or not np.isfinite(best):
        best = f_entry
    best = float(np.clip(best, lo, hi))
    scope.set(focus=best, **(after or {}))
    st_['actions'] += 1
    oo = np.argsort(F)
    curve = [(float(F[i]), float(Q[i])) for i in oo]
    log(f'  focus robust{label_}: {st_["frames"]} frames, {status}, best {best * 1e3:.4f} mm, step {step * 1e6:.1f} um, '
        f'rejected {[round(r * 1e3, 4) for r in inf.get("rejected", [])]}, informative {informative}; curve '
        + ' '.join(f'{f * 1e3:.4f}:{q:.2f}' for f, q in curve))
    return dict(focus=best, best_q=float(np.nanmax(Q)) if fin.any() else float('nan'), samples=list(S),
                status=status, step=float(s2), informative=informative, contrast=float(span / max(noise, 1e-12)),
                region=dict(box=box, rsize=rs), noise_q=float(noise), bounds=(float(lo), float(hi)),
                frames=st_['frames'], actions=st_['actions'], curve=curve, fit=inf)


# ---- manual stigmator correction on a particle (directional rim metric) ----------------------------------------------

def _bilinear(a, x, y):
    """Bilinear samples of a at float coords (x, y), edge clamped."""
    h, w = a.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
            + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def particle_rim_score(img, uv, diam_px, n_sec=24, pct=35.0, info=False):
    """Directional particle sharpness (rim_score of previous_work loose_particle_v5_3): max radial edge slope in each
    of ``n_sec`` angular sectors, the ``pct`` percentile over sectors, divided by the particle contrast, times R.

    A low percentile makes astigmatism (blur along one direction) lower the score even when the other direction is
    sharp. Centre is re-found with particle_edge_sharpness. Native grid. Returns q (nan if no particle) or a dict.
    """
    nan = float('nan')
    pe = particle_edge_sharpness(img, uv, diam_px, info=True)
    if not np.isfinite(pe.get('q', nan)) or 'centre' not in pe:
        return dict(q=nan) if info else nan
    a, _, k = native(img)
    u, v = pe['centre'][0] / k, pe['centre'][1] / k
    R = max(2.0, 0.5 * diam_px / k)
    dr = 0.5
    r = np.arange(0.0, 2.0 * R + 3, dr)
    per = 6
    ang = (np.arange(n_sec * per) + 0.5) * (2 * np.pi / (n_sec * per))
    X = u + np.cos(ang)[:, None] * r[None, :]
    Y = v + np.sin(ang)[:, None] * r[None, :]
    p = _bilinear(a, X, Y) * (1.0 if pe['contrast'] >= 0 else -1.0)
    p = p.reshape(n_sec, per, -1).mean(axis=1)
    s = max(0.6, 0.08 * R) / dr                            # smoothing along r (samples)
    rk = int(math.ceil(3 * s))
    g = np.exp(-0.5 * (np.arange(-rk, rk + 1) / s) ** 2)
    g /= g.sum()
    pp = np.pad(p, ((0, 0), (rk, rk)), mode='edge')
    p = np.stack([np.convolve(row, g, 'valid') for row in pp])
    con = float(np.median(p[:, r < 0.4 * R]) - np.median(p[:, r > 1.6 * R]))
    if con <= 0:
        return dict(q=nan) if info else nan
    sl = -np.gradient(p, dr, axis=1)[:, (r > 0.5 * R) & (r < 1.5 * R)]
    smax = sl.max(axis=1)
    q = float(np.percentile(smax, pct) / con * R)
    if info:
        return dict(q=q, contrast=con, centre=(u * k, v * k), r=R * k, sectors=smax / con * R)
    return q


def particle_sector_sharpness(img, uv, diam_px, n_sec=12, pct=35.0, info=False):
    """Directional particle focus metric for the stigmator: energy of the RADIAL gradient in the edge annulus, per
    angular sector (``n_sec``), noise floor subtracted, over contrast^2, times R; the ``pct`` percentile over sectors.

    Like particle_edge_sharpness (~1/sigma) but per direction, so astigmatism (blur along one axis) lowers the low
    percentile. Uses all annulus pixels (lower noise than the max-slope rim score). nan when no particle.
    """
    nan = float('nan')
    pe = particle_edge_sharpness(img, uv, diam_px, info=True)
    if not np.isfinite(pe.get('q', nan)) or 'centre' not in pe:
        return dict(q=nan) if info else nan
    a, _, k = native(img)
    u, v = pe['centre'][0] / k, pe['centre'][1] / k
    R = max(1.5, 0.5 * diam_px / k)
    W = int(math.ceil(2.4 * R + 6))
    h, w = a.shape
    x0, x1, y0, y1 = max(0, int(u) - W), min(w, int(u) + W + 1), max(0, int(v) - W), min(h, int(v) + W + 1)
    c = a[y0:y1, x0:x1]
    if c.shape[0] < 8 or c.shape[1] < 8:
        return dict(q=nan) if info else nan
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    sig = pixel_noise(c)
    rb = 1 if R >= 4 else 0
    z = _box_blur(c, rb)
    gx, gy = (z[1:-1, 2:] - z[1:-1, :-2]) / 2, (z[2:, 1:-1] - z[:-2, 1:-1]) / 2
    dx, dy = (xx - u)[1:-1, 1:-1], (yy - v)[1:-1, 1:-1]
    rr = np.hypot(dx, dy)
    gr = (gx * dx + gy * dy) / np.maximum(rr, 1e-6)
    ann = (rr > 0.5 * R) & (rr < 1.5 * R + 2)
    sec = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * n_sec).astype(int) % n_sec
    e = np.full(n_sec, nan)
    for i in range(n_sec):
        m = ann & (sec == i)
        if m.sum() >= 4:
            e[i] = float((gr[m] ** 2).mean())
    e = e - 0.5 * sig * sig * _grad_gain(rb)           # radial component carries half the white-noise energy
    con = pe['contrast']
    if not np.isfinite(e).any():
        return dict(q=nan) if info else nan
    q = float(np.nanpercentile(e, pct) / (con * con) * R)
    if info:
        return dict(q=q, contrast=con, centre=pe['centre'], r=R * k, sectors=e / (con * con) * R)
    return q


def stig_search_robust(scope, uv, diam_px, img, step=0.15, n_rounds=2, max_actions=10, n_avg=3, log=print,
                       metric=None):
    """Manual stigmator correction on one particle at the final magnification (after a focus pass).

    For stigX then stigY (round 2 at step/2): probe c-step and c+step (one set each), fit a parabola through
    (c-step, c, c+step) of the directional rim score, move to the vertex (clipped to +-1.5 step) only when the
    predicted gain is > 3 %, confirm with a fresh frame (keep only if > 2 % above the baseline, else revert to c).
    An axis is started only if >= 4 actions remain (probe, probe, move, revert). Stops (restoring the start value of
    the axis) as soon as the particle cannot be measured. Each measurement averages ``n_avg`` fresh frames (free).
    ``metric`` defaults to particle_sector_sharpness (particle_rim_score is the max-slope alternative).

    Returns dict(stigX, stigY, q0, q, actions, improved).
    """
    st = dict(actions=0, uv=(float(uv[0]), float(uv[1])))
    metric = metric or particle_sector_sharpness
    uv0 = st['uv']
    nan = float('nan')

    def clip(k, x):
        if hasattr(scope, 'clip'):
            return float(scope.clip(k, x))
        lo, hi = scope.lim(k) if hasattr(scope, 'lim') else (-1.0, 1.0)
        return float(min(max(x, lo), hi))

    def setk(k, x):
        scope.set(**{k: x})
        st['actions'] += 1

    def measure(first=None):
        qs = []
        for i in range(n_avg):
            im = first if (i == 0 and first is not None) else scope.frame()[0]
            d = metric(im, st['uv'], diam_px, info=True)
            if not np.isfinite(d.get('q', nan)):
                continue
            c = d['centre']
            if math.hypot(c[0] - uv0[0], c[1] - uv0[1]) > 0.3 * diam_px + 2:
                continue                                    # jumped to something else: ignore
            st['uv'] = c
            qs.append(d['q'])
        return float(np.mean(qs)) if qs else nan

    q0 = measure(img)
    out = dict(stigX=float(scope.cur.get('stigX', 0.0)), stigY=float(scope.cur.get('stigY', 0.0)),
               q0=q0, q=q0, actions=0, improved=False)
    if not np.isfinite(q0):
        log('  stig: particle not measurable, skipped')
        return out
    qc = q0
    for rnd in range(n_rounds):
        h = step / (2 ** rnd)
        for k in ('stigX', 'stigY'):
            if max_actions - st['actions'] < 4:
                break
            c = float(scope.cur.get(k, 0.0))
            xm, xp = clip(k, c - h), clip(k, c + h)
            setk(k, xm)
            qm = measure()
            if not np.isfinite(qm):
                setk(k, c)
                log(f'  stig: lost particle at {k}={xm:.3f}, stop')
                out.update(q=qc, actions=st['actions'])
                return out
            setk(k, xp)
            qp = measure()
            if not np.isfinite(qp):
                setk(k, c)
                log(f'  stig: lost particle at {k}={xp:.3f}, stop')
                out.update(q=qc, actions=st['actions'])
                return out
            b, a2 = (qp - qm) / 2, (qp + qm - 2 * qc) / 2
            # concave: vertex (clipped); otherwise the better probe
            t = float(np.clip(-b / (2 * a2), -1.5, 1.5)) if a2 < 0 else (1.0 if qp >= qm else -1.0)
            qpred = qc + b * t + a2 * t * t
            target = clip(k, c + t * h)
            log(f'  stig r{rnd + 1} {k}: {xm:+.3f}:{qm:.3f} {c:+.3f}:{qc:.3f} {xp:+.3f}:{qp:.3f} '
                f'-> {target:+.3f} pred {qpred:.3f}')
            if qpred > 1.03 * qc:
                if abs(target - xp) > 1e-9:
                    setk(k, target)
                qn = measure()
                if np.isfinite(qn) and qn > 1.02 * qc:
                    qc = qn
                    out['improved'] = True
                    log(f'    keep {k}={target:+.3f} q {qn:.3f}')
                    continue
                log(f'    confirm failed (q {qn:.3f}), revert {k}={c:+.3f}')
            setk(k, c)
    out.update(stigX=float(scope.cur.get('stigX', 0.0)), stigY=float(scope.cur.get('stigY', 0.0)),
               q=qc, actions=st['actions'])
    log(f"  stig: X {out['stigX']:+.3f} Y {out['stigY']:+.3f}, q {q0:.3f} -> {qc:.3f}, {st['actions']} actions")
    return out


# ---- low-dose final focus at the final magnification (focus + stig in one bounded routine) ---------------------------

def final_focus_lowdose(scope, uv, diam_px, img, wd, pixel, budget_frames=16, max_actions=14, log=print, step=None,
                        stig_step=0.12, max_dev=1e-3, dof_px=250.0):
    """Final focus + stigmator on one particle with a hard frame / action budget (the sample charges after ~20
    frames at the final magnification, so the old 22 + 10 + ~10 frame sequence lost the particle).

    (a) coarse 5-point symmetric pass, centre-out (0, +1, -1, +2, -2) x ``step``; the centre sample IS ``img``
        (current focus: no set, no frame). ``step`` defaults to one depth of field ~ ``dof_px`` * pixel (1 px blur),
        clipped to [8, 150] um, so the pass spans ~ +-2 DoF however poor the earlier focus was.
    (b) pass at step/3 around the robust_peak of (a) (centre first; truncated so the stig keeps its actions).
    (c) stig: X probe -h/+h, then Y probe -h/+h (Y- probe frame already carries the X decision), parabola vertex per
        axis; the combined setting is kept only if a confirm frame at the chosen focus beats the baseline (the (b)
        centre frame) by > 3 %, otherwise reverted (the revert rides on the next set).
    (d) 3-point check at step/6 (centre = the confirm frame) only if budget remains.
    Every scope.frame() counts against ``budget_frames`` and every scope.set against ``max_actions``.
    Metric: particle_edge_sharpness (focus) / particle_sector_sharpness (stig): both contrast-normalised, so dose
    darkening does not bias; the particle centre is re-found in every frame.

    Returns dict(focus, best_q, status, informative, frames, actions, stig, samples, step).
    """
    nan = float('nan')
    f_entry = float(scope.cur.get('focus', wd))
    if step is None:
        step = float(np.clip(dof_px * pixel * native(img)[2], 8e-6, 250e-6))
    flo, fhi = scope.lim('focus') if scope.has('focus') else (None, None)
    lo = max(wd - max_dev, flo if flo is not None else -np.inf)
    hi = min(wd + max_dev, fhi if fhi is not None else np.inf)
    st = dict(frames=0, actions=0, uv=(float(uv[0]), float(uv[1])), pend={}, focus=f_entry)
    uv0 = st['uv']
    S = []                                                   # (focus, q) at the entry stigmator
    stig0 = dict(stigX=float(scope.cur.get('stigX', 0.0)), stigY=float(scope.cur.get('stigY', 0.0)))
    has_stig = all(scope.has(k) for k in stig0) if hasattr(scope, 'has') else True

    def aleft():
        return max_actions - st['actions']

    def fleft():
        return budget_frames - st['frames']

    def clipk(k, x):
        if hasattr(scope, 'clip'):
            return float(scope.clip(k, x))
        a, b = scope.lim(k) if hasattr(scope, 'lim') else (-1.0, 1.0)
        return float(min(max(x, a), b))

    def setv(**kv):
        kv = {**st['pend'], **kv}
        st['pend'] = {}
        scope.set(**kv)
        st['actions'] += 1
        if 'focus' in kv:
            st['focus'] = kv['focus']

    def grab(metric=particle_edge_sharpness, im=None):
        if im is None:
            im = scope.frame()[0]
            st['frames'] += 1
        d = metric(im, st['uv'], diam_px, info=True)
        q = d.get('q', nan)
        if np.isfinite(q) and 'centre' in d:
            c = d['centre']
            if math.hypot(c[0] - st['uv'][0], c[1] - st['uv'][1]) < 0.4 * diam_px:
                st['uv'] = (float(c[0]), float(c[1]))
            else:
                q = nan                                      # jumped to something else
        return q

    def sample(f, im=None):
        f = float(np.clip(f, lo, hi))
        if im is None:
            setv(focus=f)
        S.append((f, grab(im=im)))
        return S[-1][1]

    def fit():
        F = np.array([s[0] for s in S])
        Q = np.array([s[1] for s in S])
        if np.isfinite(Q).sum() < 3:
            return f_entry, 'fallback', {}
        return robust_peak(F, Q, max(lo, F.min() - step), min(hi, F.max() + step))

    def done(f, status, stig_out):
        f = float(np.clip(f, lo, hi))
        if (abs(f - st['focus']) > 1e-12 or st['pend']) and aleft() >= 1:
            setv(focus=f)
        Q = np.array([s[1] for s in S]) if S else np.array([nan])
        fin = np.isfinite(Q)
        informative = bool(fin.sum() >= 4 and status != 'fallback'
                           and np.nanmax(Q) - np.nanmin(Q) > 0.15 * abs(np.nanmax(Q)))
        out = dict(focus=float(st['focus']), best_q=float(np.nanmax(Q)) if fin.any() else nan, status=status,
                   informative=informative, frames=st['frames'], actions=st['actions'], stig=stig_out,
                   samples=list(S), step=float(step))
        log(f"  final focus lowdose: {status}, focus {out['focus'] * 1e3:.4f} mm (entry {f_entry * 1e3:.4f}), "
            f"step {step * 1e6:.1f} um, {st['frames']} frames, {st['actions']} actions, informative {informative}, "
            f"stig {stig_out}")
        return out

    stig_out = dict(stigX=stig0['stigX'], stigY=stig0['stigY'], improved=False, q0=nan, q=nan)
    stig_need = 6 if has_stig else 0                         # 4 probes + final set + possible revert
    # (a) coarse pass
    if not np.isfinite(sample(f_entry, im=img)):
        log('  final focus lowdose: particle not measurable in the entry frame; unchanged')
        return done(f_entry, 'no_particle', stig_out)
    for kk in (1, -1, 2, -2):
        if aleft() < 2 or fleft() < 1 or scope.alarm:
            break
        sample(f_entry + kk * step)
    best, fst, inf = fit()
    status = fst
    # (b) refine at step/3 around the peak (the centre frame is the stig baseline)
    s2 = step / 3
    nb = max(0, min(5, aleft() - stig_need, fleft() - (5 if has_stig else 0)))
    nb = max(nb, min(3, aleft() - 1, fleft()))               # focus has priority over the stig
    base = (nan, best)
    base_img = None
    for j, kk in enumerate((0, 1, -1, 2, -2)[:nb]):
        if scope.alarm or aleft() < 2 or fleft() < 1:
            break
        if j == 0:
            setv(focus=float(np.clip(best, lo, hi)))
            base_img = scope.frame()[0]
            q = sample(best, im=base_img)
            st['frames'] += 1
            base = (q, S[-1][0])
        else:
            sample(best + kk * s2)
    if nb:
        best, fst, inf = fit()
        status = fst
    if not np.isfinite(best):
        best = f_entry
    # (c) stig: needs the baseline (focus-pass centre frame) and enough budget
    if has_stig and np.isfinite(base[0]) and aleft() >= stig_need and fleft() >= 5 and not scope.alarm:
        tgt = dict(stig0)
        qc = particle_sector_sharpness(base_img, st['uv'], diam_px)  # baseline: the (b) centre frame
        st['pend']['focus'] = base[1]                        # probes at the baseline focus
        q_dir = {}
        for k in ('stigX', 'stigY'):
            c = stig0[k]
            xm, xp = clipk(k, c - stig_step), clipk(k, c + stig_step)
            setv(**{k: xm})
            qm = grab(particle_sector_sharpness)
            setv(**{k: xp})
            qp = grab(particle_sector_sharpness)
            q_dir[k] = (qm, qp)
            if not (np.isfinite(qm) and np.isfinite(qp)):
                st['pend'][k] = c
                continue
            if np.isfinite(qc):
                b, a2 = (qp - qm) / 2, (qp + qm - 2 * qc) / 2
                t = float(np.clip(-b / (2 * a2), -1.5, 1.5)) if a2 < 0 else (1.0 if qp >= qm else -1.0)
                gain = b * t + a2 * t * t
                tgt[k] = clipk(k, c + t * stig_step) if gain > 0.03 * qc else c
            else:                                            # no centre: move half a step to the clearly better side
                tgt[k] = clipk(k, c + 0.5 * stig_step * np.sign(qp - qm)) \
                    if abs(qp - qm) > 0.06 * max(abs(qp), abs(qm)) else c
            st['pend'][k] = tgt[k]                           # rides on the next set (Y probe / confirm)
        moved = any(abs(tgt[k] - stig0[k]) > 1e-9 for k in tgt)
        stig_out.update(probes=q_dir, q0=qc)
        if moved and aleft() >= 2 and fleft() >= 1:
            setv(focus=float(np.clip(best, lo, hi)), **tgt)
            qn = grab(particle_sector_sharpness)
            ref = qc if np.isfinite(qc) else max(v for pr in q_dir.values() for v in pr if np.isfinite(v))
            if np.isfinite(qn) and qn > 1.03 * ref:
                stig_out.update(stigX=tgt['stigX'], stigY=tgt['stigY'], improved=True, q=qn)
                log(f"  lowdose stig: keep X {tgt['stigX']:+.3f} Y {tgt['stigY']:+.3f}, q {ref:.3f} -> {qn:.3f}")
            else:
                st['pend'].update(stig0)
                stig_out.update(q=qn)
                log(f"  lowdose stig: confirm failed ({qn:.3f} vs {ref:.3f}), revert")
        else:
            st['pend'].update(stig0)
    # (d) final 3-point check at step/6 (only with spare budget); re-fit only these (stig may have changed)
    s6 = step / 6
    if aleft() >= 4 and fleft() >= 3 and not scope.alarm:
        T = []
        for kk in (0, 1, -1):
            f = float(np.clip(best + kk * s6, lo, hi))
            setv(focus=f)
            T.append((f, grab()))
        qs = np.array([t[1] for t in T])
        if np.isfinite(qs).all():
            qm_, q0_, qp_ = qs[2], qs[0], qs[1]
            den = qm_ + qp_ - 2 * q0_
            if den < 0:
                best = best + float(np.clip(0.5 * (qm_ - qp_) / den, -1.0, 1.0)) * s6
            elif max(qm_, qp_) > q0_ * 1.03:
                best = best + (s6 if qp_ > qm_ else -s6)
        S.extend(T if not stig_out['improved'] else [])
    return done(best, 'alarm' if scope.alarm else status, stig_out)
