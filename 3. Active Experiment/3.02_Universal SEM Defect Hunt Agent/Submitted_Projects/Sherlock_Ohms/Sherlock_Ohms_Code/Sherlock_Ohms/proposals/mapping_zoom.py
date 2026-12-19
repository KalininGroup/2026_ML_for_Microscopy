# SPDX-License-Identifier: CECILL-B
"""Drop-in stage mapping + zoom ladder for hunt_particle_find.py (PRACTICE-ONLY solver). Offline module: it never
talks to a server by itself; every instrument call goes through the ``scope`` object it is given (the ``Scope``
class of hunt_particle_find.py, or anything with ``set(**kv)``, ``frame() -> (img, ro)``, ``lim(k)``, ``cur``).

Convention (same as hunt_particle_find.stage_delta): ``Jn`` maps a stage change to an image-content shift,
``shift_px = Jn @ dStage / pixel``; image u to the right, v down. The documented mapping is Jn = I.

Why: the practice run (hunt_runs/20261216-233557) had srot = 1.087 rad (62 deg) and stage tilt 0.433 rad. The
phase-correlation calibration on dark, blurred 100x frames was rejected (ratios 2.31 / 0.52, det -1.00) and the
solver fell back to Jn = I. With a 62 deg scan rotation, identity misplaces a candidate r from the centre by about
2 sin(31 deg) r ~ 1.03 r: ~300 um for r = 300 um, while the 1253x verification field is 101 um wide.

Contents
  prior_mapping(ro, controls)                      -> [(name, Jn, weight)]  geometric model + sign/reflection variants
  calibrate_mapping(scope, img0, ro0, priors, log) -> (Jn, info)            measured / prior-selected / prior (flagged)
  plan_mags(m_now, m_final, max_ratio)             -> [mag, ...]            geometric steps <= max_ratio
  zoom_ladder(scope, start_frame, cand, Jn, ...)   -> (img, ro, blob, Jn, trace)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import hunt_particle_find as H  # noqa: E402  (image processing helpers only; no network code is called)


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _stage(ro):
    st = ro['stage']
    return np.array([float(st['x']), float(st['y'])])


def _fmtJ(J):
    J = np.asarray(J)
    return f'[[{J[0, 0]:+.3f} {J[0, 1]:+.3f}] [{J[1, 0]:+.3f} {J[1, 1]:+.3f}]]'


def _jdist(A, B):
    """Relative distance between two mappings (0 = equal)."""
    return float(np.linalg.norm(np.asarray(A) - np.asarray(B)) / max(np.linalg.norm(B), 1e-12))


# ---- 1a. geometric prior ------------------------------------------------------------------------------------------

def prior_mapping(ro, controls):
    """Candidate mappings from the read-outs and controls, most plausible first.

    Model: content offset = R(srot) @ diag(1, cos tilt) @ dStage (scan rotation + tilt foreshortening), with
    variants for the sign of srot, a possible coupling with the stage rotation, and the four sign/reflection
    variants (as is, image-y flipped, image-x flipped, 180 deg). Tilt is read from ro['stage']['tilt'] (or the
    stageT control), stage rotation from ro['stage']['rot'] (or stageR), srot from the srot control.

    Returns:
        list[(name, Jn 2x2, weight)]: weight 1.0 for the primary model family, lower for exotic ones.
    """
    st = ro.get('stage') or {}
    srot = float(controls.get('srot') or 0.0)
    tilt = st.get('tilt', controls.get('tilt', controls.get('stageT', 0.0))) or 0.0
    srt = st.get('rot', controls.get('rot', controls.get('stageR', 0.0))) or 0.0
    D = np.diag([1.0, math.cos(float(tilt))])
    # live practice survey (3 views of one dot): Jn = [[0.684,-0.749],[0.667,0.635]] = D @ rot(stage rot 0.82)
    # -> stage moves are rotated by the stage rotation; that model is the primary one when the stage is rotated
    base = [('srot.tilt', rot(srot) @ D, 0.95 if srt else 1.0), ('srot', rot(srot), 0.9), ('doc', np.eye(2), 0.8),
            ('tilt', D, 0.8), ('-srot.tilt', rot(-srot) @ D, 0.6), ('-srot', rot(-srot), 0.5)]
    if srt:
        base += [('srot.tilt.rot', rot(srot) @ D @ rot(srt), 1.0), ('srot.tilt.-rot', rot(srot) @ D @ rot(-srt), 0.5),
                 ('srot+rot', rot(srot + srt), 0.4), ('srot-rot', rot(srot - srt), 0.4)]
    flips = [('', np.eye(2), 1.0), ('flipY.', np.diag([1.0, -1.0]), 0.7), ('flipX.', np.diag([-1.0, 1.0]), 0.6),
             ('rot180.', -np.eye(2), 0.5)]
    out = []
    for fn, F, fw in flips:
        for n, J, w in base:
            Jv = F @ J
            if all(_jdist(Jv, o[1]) > 0.02 for o in out):
                out.append((fn + n, Jv, w * fw))
    out.sort(key=lambda e: -e[2])
    return out


# ---- 1b. measurements of a frame-to-frame translation --------------------------------------------------------------

def _bandpass(img, lo=1, hi=24):
    """Smoothed minus background, scaled by the noise: the same for dark/bright, blurred or sharp frames."""
    a = np.asarray(img, np.float64)
    g = H.box_blur(a, lo)
    b = g - H.box_blur(g, hi)
    s = 1.4826 * np.median(np.abs(b - np.median(b))) + 1e-9
    return np.clip(b / s, -8, 8)


def correlation_surface(a, b, p=0.5):
    """Partially whitened cross-correlation surface (fftshifted) as robust z-scores.

    A feature at (x, y) in ``a`` appears at (x + dx, y + dy) in ``b``; the surface value at index
    (h//2 + dy, w//2 + dx) measures that hypothesis. ``p`` = 1 is phase correlation (noise-amplifying on blurred,
    low-texture frames), 0 is plain cross-correlation; 0.5 is a compromise.
    """
    A, B = _bandpass(a), _bandpass(b)
    win = np.outer(np.hanning(A.shape[0]), np.hanning(A.shape[1]))
    fa, fb = np.fft.fft2(A * win), np.fft.fft2(B * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) ** p + 1e-9
    c = np.fft.fftshift(np.fft.ifft2(r).real)
    c = H.box_blur(c, 1)
    med = np.median(c)
    mad = 1.4826 * np.median(np.abs(c - med)) + 1e-12
    return (c - med) / mad


def surface_at(z, shift, tol):
    """Max z of the surface within ``tol`` px of ``shift`` (dx, dy) and its location."""
    hh, ww = z.shape
    cx, cy = ww // 2 + shift[0], hh // 2 + shift[1]
    x0, x1 = int(max(0, math.floor(cx - tol))), int(min(ww, math.ceil(cx + tol) + 1))
    y0, y1 = int(max(0, math.floor(cy - tol))), int(min(hh, math.ceil(cy + tol) + 1))
    if x0 >= x1 or y0 >= y1:
        return -np.inf, None
    sub = z[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub[iy, ix]), (ix + x0 - ww // 2, iy + y0 - hh // 2)


def surface_peaks(z, n=5, excl=6, max_shift=None):
    """Top ``n`` local peaks [(dx, dy, z)] of a correlation surface."""
    z = z.copy()
    hh, ww = z.shape
    if max_shift:
        yy, xx = np.mgrid[0:hh, 0:ww]
        z[np.hypot(xx - ww // 2, yy - hh // 2) > max_shift] = -np.inf
    out = []
    for _ in range(n):
        iy, ix = np.unravel_index(np.argmax(z), z.shape)
        if not np.isfinite(z[iy, ix]):
            break
        out.append((ix - ww // 2, iy - hh // 2, float(z[iy, ix])))
        z[max(0, iy - excl):iy + excl + 1, max(0, ix - excl):ix + excl + 1] = -np.inf
    return out


def frame_blobs(img, pixel, k=5.0):
    """Small compact blobs (sparse dust works) as an (n, 2) array of (u, v)."""
    bl = H.detect_blobs(img, pixel, block=32, blur=1, k=k, min_diam_px=2.0)
    return np.array([[b['u'], b['v']] for b in bl[:300]]) if bl else np.zeros((0, 2))


def blob_votes(pa, pb, shift, tol, shape):
    """Fraction (and number) of blobs of ``pa`` that, moved by ``shift``, land within ``tol`` of a blob of ``pb``."""
    if len(pa) == 0 or len(pb) == 0:
        return 0.0, 0
    h, w = shape
    q = pa + np.asarray(shift, float)
    inside = (q[:, 0] > 5) & (q[:, 0] < w - 5) & (q[:, 1] > 5) & (q[:, 1] < h - 5)
    if not inside.any():
        return 0.0, 0
    q = q[inside]
    d = np.hypot(q[:, None, 0] - pb[None, :, 0], q[:, None, 1] - pb[None, :, 1]).min(1)
    m = int((d <= tol).sum())
    return m / len(q), m


def blob_translation(pa, pb, max_shift, bin_px=4.0):
    """Translation voted by all blob pairs (RANSAC-like Hough vote). Returns (dx, dy, votes, second) or None."""
    if len(pa) < 3 or len(pb) < 3:
        return None
    d = (pb[None, :, :] - pa[:, None, :]).reshape(-1, 2)
    d = d[np.hypot(d[:, 0], d[:, 1]) <= max_shift]
    if len(d) == 0:
        return None
    nb = int(2 * max_shift / bin_px) + 1
    hist, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=nb, range=[[-max_shift, max_shift]] * 2)
    hist = H.box_blur(hist, 1) * 9                 # 3x3 bin sum: a translation on a bin edge is not split
    i, j = np.unravel_index(np.argmax(hist), hist.shape)
    votes = float(hist[i, j])
    cx, cy = (ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2
    near = d[np.hypot(d[:, 0] - cx, d[:, 1] - cy) <= 1.5 * bin_px]
    if len(near):
        cx, cy = np.median(near[:, 0]), np.median(near[:, 1])
    h2 = hist.copy()
    h2[max(0, i - 3):i + 4, max(0, j - 3):j + 4] = 0
    return float(cx), float(cy), votes, float(h2.max())


def _n_inside(pa, shift, shape, m=5):
    if len(pa) == 0:
        return 0
    h, w = shape
    q = pa + np.asarray(shift, float)
    return int(((q[:, 0] > m) & (q[:, 0] < w - m) & (q[:, 1] > m) & (q[:, 1] < h - m)).sum())


def _poisson_sig(n, lam):
    """-log10 P(X >= n) for X ~ Poisson(lam), capped at 10 (log space, no overflow)."""
    if n <= 0:
        return 0.0
    lam = max(lam, 1e-12)
    n = int(n)
    logt = [-lam + k * math.log(lam) - math.lgamma(k + 1) for k in range(n, n + 60)]
    mx = max(logt)
    log_tail = mx + math.log(sum(math.exp(v - mx) for v in logt))
    return float(min(10.0, max(0.0, -log_tail / math.log(10))))


def _subpixel(z, pk):
    hh, ww = z.shape
    ix, iy = int(pk[0]) + ww // 2, int(pk[1]) + hh // 2

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.0 if den >= 0 else 0.5 * (cm - cp) / den
    dx = sub(z[iy, (ix - 1) % ww], z[iy, ix], z[iy, (ix + 1) % ww])
    dy = sub(z[(iy - 1) % hh, ix], z[iy, ix], z[(iy + 1) % hh, ix])
    return (float(pk[0] + dx), float(pk[1] + dy))


# ---- 1c. calibration with validation against the prior -------------------------------------------------------------

def calibrate_mapping(scope, img0, ro0, priors, log=print, frac=0.06, z_min=7.0, vote_min=5, frame_kw=None,
                      steps=((1.0, 0.0), (0.0, 1.0))):
    """Two stage moves (X, then Y; ``frac`` of the field each), measured by blob matching AND correlation, then
    validated against the prior variants.

    Decision:
      1. both moves measured reliably (blob vote and/or a correlation peak that agree) -> J_meas = P S^-1;
         if it is within 25 % of a prior variant (same det sign) use J_meas ('measured'), otherwise use J_meas only
         if it is well conditioned ('measured-unmodelled'), else fall through.
      2. variants scored at their predicted shifts (correlation z + blob matches): a clear winner -> that variant
         ('prior-selected').
      3. otherwise the most plausible prior ('prior-unverified'): the zoom ladder must verify it with the first
         centring move and switch to ``info['alternates']`` when the offset does not shrink.

    Returns:
        frame_kw: controls merged into the first move (e.g. dict(dwell=6e-6) for slow, high-SNR 100x frames;
            ``img0`` should then be a slow frame too). The caller restores the fast dwell (zoom_ladder first_set).

        steps: move directions in units of ``frac`` * hfw. One diagonal move ((1, 1),) separates the four sign /
            reflection variants of a known geometry (no J_meas then: the variant scoring decides).

        (Jn, info): info has method, ok, verified, variant, J_meas, moves (per move: dS, blob/corr translation),
        scores (per variant), alternates [(name, Jn)], frames [(img, ro)] (reuse them for the survey).
    """
    s0 = _stage(ro0)
    pix = ro0['pixel']
    d = frac * ro0['hfw']
    shape = img0.shape
    pa = frame_blobs(img0, pix)
    frames, moves = [(img0, ro0)], []
    for i, (dx, dy) in enumerate((d * a_, d * b_) for a_, b_ in steps):
        scope.set(stageX=float(s0[0] + dx), stageY=float(s0[1] + dy), **((frame_kw or {}) if i == 0 else {}))
        img, ro = scope.frame()
        frames.append((img, ro))
        dS = _stage(ro) - s0                     # read-back, not the command
        max_shift = 2.0 * np.linalg.norm(dS) / pix + 20
        z = correlation_surface(img0, img)
        pk = surface_peaks(z, n=3, max_shift=max_shift)
        pb = frame_blobs(img, ro['pixel'])
        bt = blob_translation(pa, pb, max_shift)
        moves.append(dict(dS=dS, z=z, peaks=pk, blob=bt, pb=pb, nblobs=(len(pa), len(pb))))
    # measured translations (free: no prior)
    meas = []
    for m in moves:
        t, how = None, None
        bt, pk = m['blob'], m['peaks']
        blob_ok = bt is not None and bt[2] >= vote_min and bt[2] >= 2.0 * max(bt[3], 1)
        sep = pk[0][2] >= 1.3 * pk[1][2] if len(pk) > 1 else True
        corr_strong = bool(pk) and pk[0][2] >= 2 * z_min and sep
        if corr_strong:
            t = _subpixel(m['z'], pk[0][:2])
            how = 'corr+blob' if blob_ok and math.hypot(bt[0] - t[0], bt[1] - t[1]) <= 6 else 'corr'
        elif blob_ok and (not pk or surface_at(m['z'], bt[:2], 4)[0] >= 0.5 * pk[0][2]):
            t, how = (bt[0], bt[1]), 'blob'
        m['t'], m['how'] = t, how
        meas.append(t)
    info = dict(frac=frac, moves=[dict(dS=m['dS'].tolist(), how=m['how'], t=m['t'],
                                       peaks=[(int(a_), int(b_), round(c_, 1)) for a_, b_, c_ in m['peaks'][:3]],
                                       blob=m['blob'], nblobs=m['nblobs']) for m in moves])
    J_meas = None
    if len(meas) == 2 and all(t is not None for t in meas):
        S = np.column_stack([m['dS'] for m in moves])
        P = np.column_stack([np.asarray(t, float) for t in meas]) * pix
        if abs(np.linalg.det(S)) > 1e-18:
            J_meas = P @ np.linalg.inv(S)
    # score every variant at its predicted shifts: blob coincidences (Poisson significance against chance) and
    # the correlation value there (counted only when it is near the global maximum of the surface)
    h, w = shape
    scores = []
    for name, J, wgt in priors:
        tot, per, zs, vs = math.log10(max(wgt, 1e-3)), [], [], []
        for m in moves:
            pred = J @ m['dS'] / pix
            tol = 3.0 + 0.03 * np.linalg.norm(pred)
            zv, _ = surface_at(m['z'], pred, tol)
            fv, nv = blob_votes(pa, m['pb'], pred, tol, shape)
            n_in = _n_inside(pa, pred, shape)
            lam = n_in * len(m['pb']) * math.pi * tol ** 2 / (w * h)
            sig_b = _poisson_sig(nv, lam)
            zmax = m['peaks'][0][2] if m['peaks'] else 0.0
            sig_c = min(10.0, max(0.0, zv - z_min) / 2) if zv >= 0.8 * zmax else 0.0
            sg = max(sig_b, sig_c)
            per.append(sg)
            zs.append(zv)
            vs.append(nv)
            tot += sg
        scores.append(dict(name=name, score=tot, per=per, z=zs, votes=vs, J=J))
    scores.sort(key=lambda e: -e['score'])
    info['scores'] = [dict(name=e['name'], score=round(e['score'], 2), per=[round(v, 1) for v in e['per']],
                           z=[round(v, 1) for v in e['z']], votes=e['votes']) for e in scores[:8]]
    info['J_meas'] = None if J_meas is None else J_meas.tolist()
    if J_meas is not None:
        near = min(priors, key=lambda p: _jdist(J_meas, p[1]))
        dist = _jdist(J_meas, near[1])
        sv = np.linalg.svd(J_meas, compute_uv=False)
        log(f'  mapping measured {_fmtJ(J_meas)} ({moves[0]["how"]}, {moves[1]["how"]}); nearest prior '
            f'{near[0]} {_fmtJ(near[1])} (rel. distance {dist:.2f}), singular values {sv[0]:.2f} {sv[1]:.2f}')
    else:
        near, dist, sv = None, np.inf, None

    def distinct(e1, e2):
        return any(np.linalg.norm((e1['J'] - e2['J']) @ m['dS']) / pix > 2 * (3.0 + 0.03 * np.linalg.norm(
            e1['J'] @ m['dS']) / pix) for m in moves)

    top = scores[0]
    second = next((e for e in scores[1:] if distinct(e, top)), None)
    margin = top['score'] - (second['score'] if second else 0.0)
    prior_clear = min(top['per']) >= 1.0 and top['score'] >= 3.0 and margin >= 2.0
    if J_meas is not None and dist < 0.25 and np.sign(np.linalg.det(J_meas)) == np.sign(np.linalg.det(near[1])):
        Jn, method, variant, verified = J_meas, 'measured', near[0], True
    elif J_meas is not None and 0.6 < sv[1] <= sv[0] < 1.4 and sv[0] / sv[1] < 1.6 and not prior_clear:
        Jn, method, variant, verified = J_meas, 'measured-unmodelled', None, True
    elif prior_clear:
        Jn, method, variant, verified = top['J'], 'prior-selected', top['name'], True
    else:
        Jn, method, variant, verified = priors[0][1], 'prior-unverified', priors[0][0], False
    info['margin'] = margin
    order = sorted(priors, key=lambda p: -next((e['score'] for e in scores if e['name'] == p[0]), 0.0))
    info.update(method=method, ok=verified, verified=verified, variant=variant, Jn=np.asarray(Jn).tolist(),
                alternates=[(n, J) for n, J, _ in order if _jdist(J, Jn) > 0.15], frames=frames)
    log(f'  mapping: {method} variant {variant} Jn = {_fmtJ(Jn)}; top variants '
        + ', '.join(f"{e['name']}={e['score']:.1f}" for e in scores[:4]))
    return np.asarray(Jn, float), info


# ---- 2. zoom ladder -----------------------------------------------------------------------------------------------

def plan_mags(m_now, m_final, max_ratio=2.5):
    """Geometric magnification steps from ``m_now`` (excluded) to ``m_final`` (included), each <= max_ratio."""
    if m_final <= m_now * 1.05:
        return []
    n = max(1, math.ceil(math.log(m_final / m_now) / math.log(max_ratio) - 1e-9))
    return [float(m_now * (m_final / m_now) ** ((i + 1) / n)) for i in range(n)]


def default_measure(img, ro, uv, search_px, diam_m=None, polarity=None):
    """Particle nearest ``uv`` within ``search_px``; the expected size is used only when it is trustworthy."""
    pix = ro['pixel']
    use_d = diam_m if (diam_m and diam_m / pix >= 6) else None
    b = H.measure_particle(img, pix, use_d, expect_uv=uv, polarity=polarity, search_px=search_px)
    if b is None and use_d is not None:
        b = H.measure_particle(img, pix, None, expect_uv=uv, polarity=polarity, search_px=search_px)
        if b is not None and not (0.25 < b['diam_m'] / diam_m < 4.0):
            b = None
    return b


def _clip_stage(scope, k, v):
    lo, hi = scope.lim(k)
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return float(v)


def zoom_ladder(scope, start_frame, cand, Jn, mags_plan=None, measure=None, log=print, *, final_px=250.0,
                max_ratio=2.5, map_err=None, alternates=(), stop_px=None, tol_px=3.0, tol_m=0.3e-6, max_centre=2,
                K=None,
                refocus=None, refocus_ratio=2.4, first_set=None, stage_err=0.5e-6, first_ratio=None):
    """Zoom from the frame where a candidate was seen to the final magnification in steps <= ``max_ratio``,
    re-detecting and re-centring at every step (stage move + mag change share one ``set``).

    Args:
        start_frame: (img, ro) where ``cand`` was detected, or None when ``cand`` carries fx, fy, frame_pixel
            (stage and pixel of its frame) in addition to u, v.
        cand: dict with u, v [px in that frame], diam_m, polarity (optional).
        Jn: mapping (shift_px = Jn @ dStage / pixel). ``map_err``: its relative error (default 0.05 if
            verified, 0.12 otherwise); ``alternates``: [(name, Jn)] tried when the first move loses the target or
            does not shrink the offset (from calibrate_mapping info['alternates']).
        mags_plan: explicit magnifications, or None (planned from the particle size, re-planned every step).
        measure: f(img, ro, uv, search_px, diam_m, polarity) -> blob dict (u, v, dx, dy, diam_m, polarity) | None.
        final_px: particle size [px] at the end; ``stop_px``: stop early when the particle reaches this size
            (cheap verification), the call can be repeated from the returned frame.
        refocus: optional f(scope, img, ro) -> (img, ro) | None (the focus agent's routine, normal fast frames).
            Called after a detection once the magnification has grown by ``refocus_ratio`` since the last focus,
            and once on a loss before stepping back (a blurred particle is the usual reason for a loss).
        first_ratio: magnification ratio cap of the first step only (from the coarse survey frame, where the size
            estimate is poor); later steps use ``max_ratio``.
        first_set: controls merged into the first ``set`` (e.g. dwell back to the fast value after slow
            low-mag scans; costs no extra action).

    Returns:
        (img, ro, blob | None, Jn, trace): trace is a list of per-step dicts (mag, hfw, predicted/detected uv,
        offset_px, search_px, found, note) plus a final dict with actions, frames and the step where it was lost.
    """
    measure = measure or default_measure
    if start_frame is not None:
        img, ro = start_frame
        s_ref, pix0 = _stage(ro), ro['pixel']
    else:
        img, ro = None, None
        s_ref, pix0 = np.array([cand['fx'], cand['fy']]), cand['frame_pixel']
    if K is None:
        K = (ro['hfw'] * ro['mag']) if ro is not None else scope.cur.get('mag', 100) * pix0 * 1024
    shape = img.shape if img is not None else (768, 1024)
    h, w = shape
    cxf, cyf = (w - 1) / 2, (h - 1) / 2
    off = np.array([cand['u'] - cxf, cand['v'] - cyf]) * pix0     # target offset in the image plane [m]
    diam = cand.get('diam_m') or 5e-6
    pol = cand.get('polarity')
    sig = max(1.5, 0.25 * diam / pix0) * pix0                        # centroid uncertainty [m]
    Jn = np.asarray(Jn, float)
    J0 = Jn.copy()
    verified = map_err is not None and map_err <= 0.06
    map_err = 0.12 if map_err is None else map_err
    e0 = map_err
    alts = list(alternates)
    pairs = []                                                       # (dS, d_offset) for the online J update
    m_now = float(ro['mag']) if ro is not None else K / (pix0 * 1024)
    trace = []
    actions = frames = 0
    blob = None
    lo_m, hi_m = scope.lim('mag')
    plan = list(mags_plan) if mags_plan else None
    ratio = min(first_ratio, max_ratio) if first_ratio else max_ratio   # first step from the coarse survey frame
    centring = 0
    lost_at = None
    b_prev_ok = True

    def mag_final(dm):
        m = K / (1024 * dm / final_px)
        if hi_m:
            m = min(m, hi_m)
        if lo_m:
            m = max(m, lo_m)
        return m

    def go(stage_xy, mag=None):
        nonlocal actions, frames
        kv = dict(stageX=_clip_stage(scope, 'stageX', stage_xy[0]), stageY=_clip_stage(scope, 'stageY', stage_xy[1]))
        if mag is not None and abs(mag - scope.cur.get('mag', -1)) > 1e-6 * mag:
            kv['mag'] = float(mag)
        if pending:
            kv.update(pending)
            pending.clear()
        scope.set(**kv)
        actions += 1
        im, r = scope.frame()
        frames += 1
        return im, r

    def do_refocus(im, r):
        nonlocal focus_mag
        res = refocus(scope, im, r)
        focus_mag = float(r['mag'])
        return res if res is not None else (im, r)

    def in_range(sxy, margin):
        for k, v in zip(('stageX', 'stageY'), sxy):
            lo, hi = scope.lim(k)
            if (lo is not None and v < lo - margin) or (hi is not None and v > hi + margin):
                return False
        return True

    pending = dict(first_set or {})
    focus_mag = m_now
    step = 0
    while True:
        # --- choose the next magnification
        m_fin = mag_final(diam)
        if plan is not None:
            m_next = plan[0] if plan else m_now
        else:
            m_next = min(m_now * ratio, m_fin) if m_fin > m_now * 1.12 else m_now
        if stop_px and diam / (K / (m_now * 1024)) >= stop_px and step > 0:
            m_next = m_now
        if m_next <= m_now * 1.001:                                  # at the final magnification: centre only
            pix_now = K / (m_now * 1024)
            off_px = np.linalg.norm(off) / pix_now
            # centred enough: a few px, or well inside the 2 um answer tolerance (stage repeatability limits it)
            if (blob is not None and off_px <= max(tol_px, tol_m / pix_now)) or centring >= max_centre:
                break
            centring += 1
        # --- stage move that centres the target, together with the mag change
        dS = np.linalg.solve(Jn, -off)
        s_tgt = s_ref + dS
        field = K / m_now
        if not in_range(s_tgt, 0.1 * field):
            # a target beyond the stage range is a symptom of a wrong mapping (run 234652: candidates at +1047 um
            # with a +-600 um stage): prefer a variant that puts it inside the range
            ok_alts = [(n_, J_) for n_, J_ in alts if in_range(s_ref + np.linalg.solve(J_, -off), 0.0)]
            log(f'  ladder {step}: target ({s_tgt[0] * 1e6:+.0f}, {s_tgt[1] * 1e6:+.0f}) um is outside the stage '
                f'range with the current mapping' + (f'; trying variant {ok_alts[0][0]}' if ok_alts and not pairs else ''))
            trace.append(dict(step=step, note='target outside stage range', target=s_tgt.tolist()))
            if ok_alts and not pairs:
                Jn, J0 = ok_alts[0][1].copy(), ok_alts[0][1].copy()
                alts = [a for a in alts if a[0] != ok_alts[0][0]]
                dS = np.linalg.solve(Jn, -off)
                s_tgt = s_ref + dS
        pred_err = math.sqrt(sig ** 2 + (map_err * np.linalg.norm(off)) ** 2 + stage_err ** 2)
        img2, ro2 = go(s_tgt, m_next if m_next > m_now * 1.001 else None)
        pix = ro2['pixel']
        s_act = _stage(ro2)
        dS_act = s_act - s_ref
        resid = off + Jn @ dS_act                                    # predicted offset after the move (~0)
        pred_uv = (cxf + resid[0] / pix, cyf + resid[1] / pix)
        search = float(np.clip(3.0 * pred_err / pix + diam / pix, 30.0, 0.48 * min(h, w)))
        b = measure(img2, ro2, pred_uv, search, diam, pol)
        note = ''
        if b is None:                                                # wider search on the same frame
            b = measure(img2, ro2, pred_uv, 0.6 * min(h, w), diam, pol)
            note = 'found with the widened search' if b is not None else ''
        if b is None and refocus is not None and ro2['mag'] > 1.2 * focus_mag:
            img2, ro2 = do_refocus(img2, ro2)
            b = measure(img2, ro2, pred_uv, 0.6 * min(h, w), diam, pol)
            note = 'found after a refocus' if b is not None else 'refocus did not help'
        elif b is not None and refocus is not None and ro2['mag'] >= refocus_ratio * focus_mag:
            img2, ro2 = do_refocus(img2, ro2)
            b2 = measure(img2, ro2, (b['u'], b['v']), max(30.0, 0.5 * b['diam_px'] + 20), diam, pol)
            if b2 is not None:
                b = b2
            note += ' refocused'
        e = dict(step=step, mag=float(ro2['mag']), hfw=float(ro2['hfw']), pixel=pix,
                 stage=s_act.tolist(), predicted_uv=[float(pred_uv[0]), float(pred_uv[1])], search_px=search,
                 pred_err_um=pred_err * 1e6, found=b is not None)
        if b is not None:
            o_new = np.array([b['dx'], b['dy']]) * pix
            e.update(detected_uv=[b['u'], b['v']], offset_px=float(math.hypot(b['dx'], b['dy'])),
                     miss_px=float(math.hypot(b['u'] - pred_uv[0], b['v'] - pred_uv[1])),
                     diam_px=float(b['diam_px']), diam_um=float(b['diam_m'] * 1e6))
            d_off = o_new - off
            moved = np.linalg.norm(dS_act)
            # offset did not shrink although the move was large: the mapping is wrong -> pick a better variant
            # (only for moves much larger than the stage repeatability; small moves are noise-dominated)
            res_cur = np.linalg.norm(Jn @ dS_act - d_off)
            if moved > 20 * stage_err and np.linalg.norm(o_new) > 0.6 * np.linalg.norm(off) and \
                    np.linalg.norm(off) / pix > 3 * tol_px and res_cur > 0.3 * np.linalg.norm(off) + 3 * stage_err:
                cands = [(n_, J_) for n_, J_ in alts] + [('current', Jn)]
                best = min(cands, key=lambda c: np.linalg.norm(c[1] @ dS_act - d_off))
                if best[0] != 'current' and np.linalg.norm(best[1] @ dS_act - d_off) < 0.5 * res_cur:
                    note += f' offset grew {np.linalg.norm(off) / pix:.0f}->{np.linalg.norm(o_new) / pix:.0f} px:' \
                            f' switching mapping to {best[0]}'
                    Jn, J0 = best[1].copy(), best[1].copy()
                    pairs, e0 = [], 0.12
                    alts = [a for a in alts if a[0] != best[0]]
            sig_new = max(0.7, 0.05 * b['diam_px']) * pix
            pairs.append((dS_act, d_off, math.sqrt(sig ** 2 + sig_new ** 2 + stage_err ** 2
                                                  + (0.02 * np.linalg.norm(dS_act)) ** 2)))
            Jn = _update_J(Jn, pairs, J0, e0)
            if len(pairs) >= 2:
                map_err = min(map_err, 0.04)
            elif np.linalg.norm(o_new) < 0.3 * max(np.linalg.norm(off), 1e-12):
                map_err = min(map_err, 0.08)
            img, ro, blob, off, s_ref = img2, ro2, b, o_new, s_act
            diam, pol = b['diam_m'], b['polarity']
            sig = max(0.7, 0.05 * b['diam_px']) * pix
            if plan and m_next > m_now * 1.001:
                plan = plan[1:]
            m_now = float(ro2['mag'])
            ratio = max_ratio if b_prev_ok else ratio
            b_prev_ok = True
            e['note'] = note.strip()
            trace.append(e)
            log(f"  ladder {step}: {e['mag']:.0f}x field {e['hfw'] * 1e6:.0f} um, predicted "
                f"({pred_uv[0]:.0f},{pred_uv[1]:.0f}) detected ({b['u']:.0f},{b['v']:.0f}) miss {e['miss_px']:.0f} px "
                f"(search {search:.0f}), offset {e['offset_px']:.1f} px, d {b['diam_m'] * 1e6:.2f} um = "
                f"{b['diam_px']:.0f} px {note}")
            step += 1
            if step > 25:
                break
            continue
        # --- lost: log exactly where, then recover
        e['note'] = 'LOST'
        trace.append(e)
        log(f"  ladder {step}: LOST at {e['mag']:.0f}x (field {e['hfw'] * 1e6:.0f} um), predicted "
            f"({pred_uv[0]:.0f},{pred_uv[1]:.0f}), search {search:.0f} px, expected error {pred_err * 1e6:.1f} um")
        if lost_at is None:
            lost_at = dict(step=step, mag=e['mag'], hfw=e['hfw'], from_mag=m_now)
        rec = None
        # (a) another mapping variant (only while the mapping has not been confirmed by a detection here)
        if alts and not pairs and not verified:
            for n_, J_ in alts[:3]:
                s_try = s_ref + np.linalg.solve(J_, -off)
                img3, ro3 = go(s_try)
                b3 = measure(img3, ro3, (cxf, cyf), 0.6 * min(h, w), diam, pol)
                log(f'    recovery: mapping {n_} -> ' + ('found' if b3 is not None else 'not found'))
                if b3 is not None:
                    rec = (img3, ro3, b3, s_try, J_)
                    Jn, J0 = J_.copy(), J_.copy()
                    alts = [a for a in alts if a[0] != n_]
                    break
        # (b) step back to the previous magnification at the moved stage position, wide search
        if rec is None:
            back = m_now if m_next > m_now * 1.001 else m_now / max_ratio
            img3, ro3 = go(s_act, back)
            b3 = measure(img3, ro3, (cxf, cyf), 0.6 * min(h, w), diam, pol)
            log(f'    recovery: back to {ro3["mag"]:.0f}x -> ' + ('found' if b3 is not None else 'not found'))
            if b3 is not None:
                rec = (img3, ro3, b3, _stage(ro3), Jn)
                ratio = max(1.4, math.sqrt(ratio))                     # smaller steps from here on
                b_prev_ok = False
        if rec is None:
            log(f'  ladder: target lost for good at step {step} ({e["mag"]:.0f}x)')
            break
        img, ro, blob, s_ref = rec[0], rec[1], rec[2], _stage(rec[1])
        pix = ro['pixel']
        new_off = np.array([blob['dx'], blob['dy']]) * pix
        if rec[4] is Jn:                                             # the lost move still measured the mapping
            sig_new = max(0.7, 0.05 * blob['diam_px']) * pix
            pairs.append((s_ref - (s_act - dS_act), new_off - off, math.sqrt(sig ** 2 + sig_new ** 2 + stage_err ** 2)))
            Jn = _update_J(Jn, pairs, J0, e0)
        off, diam, pol = new_off, blob['diam_m'], blob['polarity']
        sig = max(0.7, 0.05 * blob['diam_px']) * pix
        m_now = float(ro['mag'])
        trace.append(dict(step=step, mag=m_now, hfw=float(ro['hfw']), found=True, recovered=True,
                          detected_uv=[blob['u'], blob['v']], offset_px=float(math.hypot(blob['dx'], blob['dy']))))
        step += 1
        if step > 25:
            break
    final = dict(final=True, actions=actions, frames=frames, lost_at=lost_at, found=blob is not None,
                 mag=float(ro['mag']) if ro is not None else None, Jn=Jn.tolist(),
                 diam_px=float(blob['diam_px']) if blob else None,
                 offset_px=float(math.hypot(blob['dx'], blob['dy'])) if blob else None)
    trace.append(final)
    return img, ro, blob, Jn, trace


def _update_J(Jn, pairs, J0, prior_err=0.1):
    """Bayesian (ridge) update from observed moves: J = argmin sum |J dS_i - dO_i|^2 / sig_i^2 + |J - J0|^2 / e^2.

    ``pairs`` = [(dS [m], dO [m] image-plane offset change, sig_i [m] noise of dO)], ``prior_err`` = e, the
    relative error of J0. Tiny moves (dominated by centroid noise) therefore barely change J. Rejected (keeps
    ``Jn``) when the result flips the determinant sign or has implausible singular values."""
    A = np.eye(2) / prior_err ** 2
    B = J0 / prior_err ** 2
    for dS, dO, sg in pairs:
        dS, dO = np.asarray(dS, float).reshape(2, 1), np.asarray(dO, float).reshape(2, 1)
        A = A + dS @ dS.T / sg ** 2
        B = B + dO @ dS.T / sg ** 2
    Jnew = B @ np.linalg.inv(A)
    sv = np.linalg.svd(Jnew, compute_uv=False)
    if np.sign(np.linalg.det(Jnew)) != np.sign(np.linalg.det(J0)) or sv[1] < 0.5 or sv[0] > 1.6:
        return Jn
    return Jnew


def ladder_cost(m_start, m_final, max_ratio=2.5, centring=1):
    """Rough cost: one ``set`` (action) per step + final centring moves; waits are free."""
    return len(plan_mags(m_start, m_final, max_ratio)) + centring
