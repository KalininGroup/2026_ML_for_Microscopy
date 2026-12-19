"""Zoom-ladder scan settings, fresh frames, a v2 particle measure and the final focus-then-lock step.

Drop-in helpers for hunt_particle_find.py (Scope interface: set(**kv), frame(extra) -> (img, ro), frame_time(), lim(k),
has(k), cur, ft, s). Offline-tested in proposals/test_zoom_final.py; nothing here talks to a server by itself.

Why (practice run 20261217-101456):
* every ladder frame at >= 250x with the fast scan (1 us, 1024x768) was noise to the v1 detector: a 40 px particle
  is spread over ~1250 pixels of SNR < 1 each, and a 3x3 blur with a white-noise sigma cannot see it. Detecting on
  a coarser native grid (res 256x192 -> particle ~10 native px) with a longer dwell puts the same or more electrons
  into far fewer, much less noisy pixels, at the same frame time (the frame time per particle dose depends only on
  the field / particle area ratio, not on the resolution).
* frame 010 had a stale band at the bottom: the wait started before the stage arrived / the new raster began.
* the focus change shifts the image (aperture off-axis): the answer must come from a frame taken after the LAST
  focus change, re-centred.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from scan_detect import detect_on_res, res_step  # noqa: E402

RES_OPTIONS = ('1024x768', '512x384', '256x192', '128x96')
I_REF = 0.68e-12          # probe current of the practice run [A]
DOSE_REF = 1500e-6        # [s] summed dwell over the particle's native pixels at I_REF (survey had ~700 us, snr ~15)


# ---- a. scan settings per ladder step -------------------------------------------------------------------------

def _res_options(scope):
    c = getattr(scope, 'ctrl', {}).get('res') if hasattr(scope, 'ctrl') else None
    opts = (c or {}).get('options') or (RES_OPTIONS if scope.has('res') else ('1024x768',))
    return [o for o in opts if res_step(o) in (1, 2, 4, 8)]


def zoom_scan_settings(scope, mag, diam_px_expected, probe_current=None, *, dose_ref=DOSE_REF, d_native=(9.0, 40.0),
                       t_cap=2.5, overhead=0.584, dwell_min=0.5e-6, max_step=4):
    """Scan controls for one zoom-ladder frame.

    Args:
        mag: magnification of the frame (only logged; the size in px already encodes it).
        diam_px_expected: expected particle diameter in 1024 x 768 image pixels at that mag.
        probe_current: measured probe current [A] (readouts), or None (assume the practice run's 0.68 pA).
        dose_ref: summed dwell over the particle's native pixels at I_REF (integrated SNR ~ sqrt(dose)).
        d_native: (min, preferred max) particle diameter in native pixels: >= 9 for a centroid / size, the coarsest
            grid that keeps it >= 9 is used (matched to detect_blobs_v2's filter scales 1..4).
        t_cap: frame time cap [s].

    Returns:
        dict: {'dwell', 'res'} (res only if the control exists) plus '_step', '_t_frame', '_dose', '_d_native'
        (keys starting with '_' are ignored by Scope.set).
    """
    d = max(float(diam_px_expected), 1.0)
    opts = _res_options(scope)
    steps = sorted({res_step(o) for o in opts}) or [1]
    st = 1
    for s_ in steps:
        if d / s_ >= d_native[0] and s_ <= max_step:
            st = max(st, s_)
    dn = d / st
    area = math.pi / 4 * dn * dn
    scale = 1.0
    if probe_current and probe_current > 0:
        scale = float(np.clip(I_REF / probe_current, 0.05, 1.0))   # more current: fewer seconds for the same dose
    dlo, dhi = scope.lim('dwell')
    dlo = dlo or 1e-7
    dhi = dhi or 1e-4
    if dwell_min:
        dlo = max(dlo, dwell_min)
    dwell = dose_ref * scale / area
    n = (1024 // st) * (768 // st)
    t_frame = overhead / st + n * dwell
    if t_frame > t_cap:
        dwell = (t_cap - overhead / st) / n
    dwell = float(min(max(dwell, dlo), dhi))
    out = {'dwell': dwell}
    if scope.has('res'):
        out['res'] = next((o for o in opts if res_step(o) == st), '1024x768')
    out.update(_step=st, _t_frame=overhead / st + n * dwell, _dose=area * dwell / scale, _d_native=dn, _mag=mag)
    return out


# ---- b. fresh frame ----------------------------------------------------------------------------------------------

def _readouts(scope):
    s = getattr(scope, 's', None)
    return s.readouts() if s is not None and hasattr(s, 'readouts') else None


def _scan_count(ro):
    sc = (ro or {}).get('scan') or {}
    f = sc.get('frame')
    return (int(f) if f is not None else None), sc.get('progress')


def _stage_arrived(scope, ro, tol=0.5e-6):
    st = (ro or {}).get('stage') or {}
    for k, kk in (('stageX', 'x'), ('stageY', 'y')):
        if k in scope.cur and kk in st and abs(float(st[kk]) - float(scope.cur[k])) > tol:
            return False
    return True


def fresh_frame(scope, extra_frames=0.3, *, settle=0.25, poll=0.25, max_wait=30.0, stats=None):
    """One frame whose every row was scanned after the last change of dwell/res/mag/stage.

    1. re-reads frameTime from the read-outs (never a cached value: a stale value gave the band of frame 010),
    2. waits until the stage read-out equals the commanded position (stage travel delays the new raster),
    3. waits (1 + extra_frames) frames + settle, then until the scan frame counter has advanced by >= 2 since
       the stage arrived (the frame in progress at the change + one complete frame), when the read-outs have one.
    Waits are free (not actions). Returns (img, ro) like Scope.frame (recorded by scope.rec if set).
    """
    waited = 0.0
    ro0 = _readouts(scope)
    if ro0 is not None and 'frameTime' in ro0:
        ft = float(ro0['frameTime'])
        if hasattr(scope, 'ft') and hasattr(scope, '_ft_key'):
            scope.ft[scope._ft_key()] = ft
    else:
        ft = scope.frame_time()
    s = getattr(scope, 's', None)
    # stage travel
    while ro0 is not None and not _stage_arrived(scope, ro0) and waited < max_wait:
        ro0 = s.wait(poll)['readouts']
        waited += poll
    f0, _ = _scan_count(ro0)
    img, ro = scope.frame(extra=extra_frames * ft + settle)
    waited += ft * (1 + extra_frames) + settle
    f1, _ = _scan_count(ro)
    n_poll = 0
    while f0 is not None and f1 is not None and f1 - f0 < 2 and waited < max_wait:
        ro = s.wait(max(poll, 0.25 * ft))['readouts']
        waited += max(poll, 0.25 * ft)
        f1, _ = _scan_count(ro)
        n_poll += 1
    if n_poll:
        img = np.asarray(s.image())
        if getattr(scope, 'rec', None) is not None:
            scope.rec.frame(img, ro)
        scope.last_ro = ro
    if stats is not None:
        stats.setdefault('frames', 0)
        stats['frames'] += 1
        stats.setdefault('t_frames', []).append(ft)
        stats.setdefault('waited', 0.0)
        stats['waited'] += waited
    return img, ro


class ZoomScope:
    """Scope proxy for zoom_ladder: every ``set`` that changes mag also sets the per-step scan settings
    (same action), and ``frame`` is a fresh frame. Everything else is forwarded to the wrapped Scope."""

    def __init__(self, scope, diam_m, K, probe_current=None, extra_frames=0.3, log=None, **kw):
        self._sc, self.diam_m, self.K = scope, float(diam_m), float(K)
        self.probe_current, self.extra_frames, self.kw = probe_current, extra_frames, kw
        self.stats = {}
        self._log = log

    def __getattr__(self, k):
        return getattr(self._sc, k)

    def settings_for(self, mag):
        pix = self.K / (mag * 1024)
        return zoom_scan_settings(self._sc, mag, self.diam_m / pix, self.probe_current, **self.kw)

    def set(self, **kv):
        if 'mag' in kv:
            st = self.settings_for(float(kv['mag']))
            for k, v in st.items():
                if not k.startswith('_') and (k not in self._sc.cur or self._sc.cur.get(k) != v):
                    kv.setdefault(k, v)
            if self._log:
                self._log(f"    zoom scan {kv['mag']:.0f}x: res {st.get('res', '-')}, dwell {st['dwell'] * 1e6:.2f} us, "
                          f"particle {st['_d_native']:.0f} native px, ~{st['_t_frame']:.2f} s/frame")
        self.stats['sets'] = self.stats.get('sets', 0) + 1
        return self._sc.set(**kv)

    def frame(self, extra=0.0):
        return fresh_frame(self._sc, self.extra_frames + extra / max(self._sc.frame_time(), 1e-3), stats=self.stats)


# ---- c. measure on the native grid ---------------------------------------------------------------------------------

def _gauss_smooth(a, sigma):
    """Separable Gaussian blur (no scipy), reflect padding."""
    if sigma <= 0.3:
        return a
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, r, mode='reflect')
    p = np.apply_along_axis(lambda x: np.convolve(x, k, 'valid'), 1, p)
    return np.apply_along_axis(lambda x: np.convolve(x, k, 'valid'), 0, p)


def _component(mask, sy, sx):
    """Connected (4-neighbour) component of ``mask`` containing (sy, sx), by iterative dilation."""
    comp = np.zeros_like(mask)
    if not mask[sy, sx]:
        return comp
    comp[sy, sx] = True
    for _ in range(4 * sum(mask.shape)):
        g = comp.copy()
        g[1:] |= comp[:-1]
        g[:-1] |= comp[1:]
        g[:, 1:] |= comp[:, :-1]
        g[:, :-1] |= comp[:, 1:]
        g &= mask
        if g.sum() == comp.sum():
            break
        comp = g
    return comp


def _destripe(sub, cu, e, sr):
    """Remove full-width row artefacts (charging streaks, line noise): subtract each row's median computed on the
    columns away from the particle (|x - cu| > 0.75 e + search, else > 0.75 e). Keeps the global level."""
    W = sub.shape[1]
    x = np.arange(W)
    for half in (0.75 * e + sr, 0.75 * e + 0.5 * sr, 0.75 * e):
        cols = np.abs(x - cu) > half
        if cols.sum() >= 16:
            rm = np.median(sub[:, cols], axis=1)
            return sub - (rm - np.median(rm))[:, None]
    return sub


def measure_local(img, pix, uv, search_px, exp_px, polarity='bright', st=1, *, peak_min=4.0,
                  size_lock=(0.36, 2.5)):
    """Particle near ``uv`` with a LOCAL baseline (port of previous_work loose_particle_v5_3 refine, which worked
    live). Native grid (img[::st, ::st]); baseline = median of an annulus outside the expected particle, noise =
    1.4826 MAD of that annulus, so a dark contamination rectangle / substrate edge around the particle does not
    bias it. Returns a measure_v2-style dict in 1024-grid coordinates, or None."""
    sub = np.asarray(img, dtype=np.float32)[::st, ::st]
    # large particle (e.g. 6000x, ~200+ px): block-average so it is ~30 native px (speed, noise); S = total step
    k = max(1, int(round(exp_px / st / 30)))
    if k > 1:
        hh, ww = (sub.shape[0] // k) * k, (sub.shape[1] // k) * k
        sub = sub[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(axis=(1, 3))
    st = st * k
    H, W = sub.shape
    e = exp_px / st                                  # expected diameter, native px
    cu, cv = (uv[0] - (st - 1) / 2) / st, (uv[1] - (st - 1) / 2) / st
    sr = search_px / st
    sub = _destripe(sub, cu, e, sr)
    hw = int(min(max(H, W), 2.4 * e + 15 + sr))
    x0, x1 = max(0, int(cu - hw)), min(W, int(cu + hw) + 1)
    y0, y1 = max(0, int(cv - hw)), min(H, int(cv + hw) + 1)
    roi = sub[y0:y1, x0:x1]
    if roi.size < 64:
        return None
    sgn = -1.0 if polarity == 'dark' else 1.0
    # hot-pixel rejection: clip single pixels far above a 3x3 median-ish (use p99.5 of the ROI)
    roi = np.minimum(roi, np.percentile(roi, 99.5)) if sgn > 0 else np.maximum(roi, np.percentile(roi, 0.5))
    sm = _gauss_smooth(roi, max(1.0, 0.14 * e)) * sgn
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dd = np.hypot(xx - cu, yy - cv)
    allowed = dd <= sr
    if not allowed.any():
        return None
    # seed = best of a few candidate maxima inside the search radius (brightest first)
    order = np.argsort(np.where(allowed, sm, -np.inf), axis=None)[::-1]
    tried, best = [], None
    for idx in order[:4000]:
        sy, sx = divmod(int(idx), sm.shape[1])
        if not allowed[sy, sx]:
            break
        if any(math.hypot(sy - a, sx - b) < 0.5 * e for a, b in tried):
            continue
        tried.append((sy, sx))
        r = _local_at(roi * sgn, sm, sy, sx, e, peak_min, size_lock)
        if r is not None and (best is None or r['cost'] + 0.5 * math.hypot(sy + y0 - cv, sx + x0 - cu) / max(sr, 1)
                              < best['cost'] + 0.5 * math.hypot(best['sy'] + y0 - cv, best['sx'] + x0 - cu) / max(sr, 1)):
            best = r
        if len(tried) >= 5:
            break
    if best is None:
        return None
    u = (best['cx'] + x0) * st + (st - 1) / 2
    v = (best['cy'] + y0) * st + (st - 1) / 2
    if math.hypot(u - uv[0], v - uv[1]) > search_px:
        return None
    h, w = np.asarray(img).shape
    d = best['diam'] * st
    return dict(u=u, v=v, dx=u - (w - 1) / 2, dy=v - (h - 1) / 2, diam_px=d, diam_m=d * pix, polarity=polarity or
                'bright', score=best['peak'], snr_int=best['peak'] * math.sqrt(max(best['area'], 1)), border=False,
                fill=best['fill'], aspect=best['aspect'], peak_z=best['peak'], ann_frac=best['ann_frac'],
                edge_px=float('nan'), sharp=float('nan'), detector='local')


def _local_at(raw, sm, sy, sx, e, peak_min, size_lock):
    """Test a seed (sy, sx) in the smoothed ROI ``sm`` (polarity already applied)."""
    hw = int(2.4 * e + 15)
    ya, yb = max(0, sy - hw), min(sm.shape[0], sy + hw + 1)
    xa, xb = max(0, sx - hw), min(sm.shape[1], sx + hw + 1)
    a = sm[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    rr = np.hypot(xx - sx, yy - sy)
    ann = (rr > 0.85 * e) & (rr < 1.6 * e + 3)        # annulus just outside the expected particle
    if e > 0.25 * min(sm.shape):                       # big (often blurred) particle: the glow tail fills the
        far = rr > 1.15 * e + 2                        # annulus -> background from the rest of the frame
        if far.sum() >= 20:
            ann = far
    if ann.sum() < 20:                                 # particle fills the frame: use everything outside it
        ann = rr > 0.85 * e
        if ann.sum() < 20:
            return None
    base = np.median(a[ann])
    noise = 1.4826 * np.median(np.abs(a[ann] - base)) + 1e-9
    z = (a - base) / noise
    near = rr <= max(2.0, 0.25 * e)
    peak = float(np.percentile(z[near], 98.5)) if near.any() else 0.0
    if peak < peak_min:
        return None
    mask = z > max(2.5, 0.47 * peak)
    comp = _component(mask, sy - ya, sx - xa)
    n = int(comp.sum())
    if n < 4:
        return None
    cy_, cx_ = np.nonzero(comp)
    bh, bw = np.ptp(cy_) + 1, np.ptp(cx_) + 1
    aspect = max(bh, bw) / max(1, min(bh, bw))
    fill = n / float(bh * bw)
    diam = 2 * math.sqrt(n / math.pi)
    cyc, cxc = cy_.mean() + ya, cx_.mean() + xa
    lo = max(size_lock[0], 0.55) if e > 0.25 * min(sm.shape) else size_lock[0]   # big blurred: no noise bits
    if aspect > 2.1 or fill < 0.44 or not (lo <= diam / e <= size_lock[1]):
        return None
    if math.hypot(cyc - sy, cxc - sx) > max(4.0, 0.65 * e):
        return None
    if np.median(z[comp]) < 0.5 * peak:
        return None
    r2 = np.hypot(xx - cxc, yy - cyc)
    ring = (r2 >= 0.78 * diam) & (r2 <= 1.15 * diam + 2) & ~comp     # ring 0.78-1.15 diam from the centre
    ann_frac = float((z[ring] > 0.45 * peak).mean()) if ring.any() else 0.0
    if ann_frac > 0.22:
        return None
    cost = abs(math.log(diam / e)) * 0.7 - 0.1 * math.log1p(peak)
    return dict(cx=cxc, cy=cyc, sx=sx, sy=sy, diam=diam, area=n, peak=peak, fill=fill, aspect=aspect,
                ann_frac=ann_frac, cost=cost)


def measure_v2(img, ro, uv, search_px, diam_m=None, polarity=None, res_step_=1, *, snr_min=8.0, k_seed=5.0,
               size_lock=(0.35, 3.0), refine=True, peak_min=4.0):
    """Particle nearest ``uv`` within ``search_px`` [1024-grid px], detected on the native scan grid.

    Compatible with zoom_ladder's measure (keys u, v, dx, dy, diam_px, diam_m, polarity, score, border) and, when
    the frame is native 1024 and the particle >= 15 px, with final_checks (edge_px, sharp via H.refine_blob).
    """
    pix = ro['pixel']
    h, w = img.shape
    st = max(1, int(res_step_))
    exp_px = diam_m / pix if diam_m else None
    kw = {}
    if exp_px:
        dn = exp_px / st
        kw['min_diam_px'] = max(2.5, size_lock[0] * dn)
        kw['max_diam_px'] = max(6.0, size_lock[1] * dn)
        kw['block'] = int(np.clip(3.5 * dn, 32, max(32, min(h, w) // st)))
        kw['scales'] = tuple(r for r in (1, 2, 4, 8) if r <= max(1.0, 0.45 * dn)) or (1,)
    pols = (polarity,) if polarity else ('bright', 'dark')
    if exp_px:
        # primary (run 20261217-105425): local annulus baseline; the global/block detector lost a clear centred
        # particle sitting in a dark contamination rectangle (diameter shrunk below the size lock)
        loc = [b for b in (measure_local(img, pix, uv, search_px, exp_px, p, st, peak_min=peak_min) for p in pols) if b is not None]
        if loc:
            return max(loc, key=lambda b: b['peak_z'] - 5 * math.hypot(b['dx'] - (uv[0] - (w - 1) / 2),
                                                                     b['dy'] - (uv[1] - (h - 1) / 2)) / search_px)
    try:
        cands = detect_on_res(img, pix, st, k_seed=k_seed, polarities=pols, **kw)
    except Exception:
        return None
    eu, ev = uv
    good = []
    for c in cands:
        dist = math.hypot(c['u'] - eu, c['v'] - ev)
        if dist > search_px or c.get('snr_int', 0) < snr_min:
            continue
        if exp_px and not (size_lock[0] < c['diam_px'] / exp_px < size_lock[1]):
            continue
        cost = dist / search_px + (0.7 * abs(math.log(c['diam_px'] / exp_px)) if exp_px else 0) \
            - 0.1 * math.log1p(c['snr_int'])
        good.append((cost, c))
    if not good:
        return None
    c = min(good, key=lambda t: t[0])[1]
    cxf, cyf = (w - 1) / 2, (h - 1) / 2
    b = dict(u=c['u'], v=c['v'], dx=c['u'] - cxf, dy=c['v'] - cyf, diam_px=c['diam_px'], diam_m=c['diam_px'] * pix,
             polarity=c['polarity'], score=c['score'], snr_int=c['snr_int'], border=c['border'], fill=c['fill'],
             aspect=c['aspect'], peak_z=c['peak_z'], ann_frac=float('nan'), edge_px=float('nan'), sharp=float('nan'), detector='v2')
    if refine and st == 1 and c['diam_px'] >= 15:
        try:
            import hunt_particle_find as H
            r = H.refine_blob(img, dict(c), pix, int(np.clip(3 * c['diam_px'], 32, 1024)))
        except Exception:
            r = None
        if r is not None and math.hypot(r['u'] - c['u'], r['v'] - c['v']) < 0.25 * c['diam_px'] \
                and 0.6 < r['diam_px'] / c['diam_px'] < 1.6:
            b.update({k: r[k] for k in ('u', 'v', 'dx', 'dy', 'edge_px', 'sharp') if k in r})
    return b


def make_measure(scope, size_lock=(0.35, 3.0), annotate=None, **kw):
    """zoom_ladder measure callback that reads the res step from ``scope.cur['res']``. ``annotate``: optional
    f(img, uv, search_px, blob) (e.g. the recorder marks of Solver.measure_locked)."""
    def m(img, ro, uv, search_px, diam_m=None, polarity=None):
        st = res_step(scope.cur.get('res', '1024x768')) if scope.has('res') else 1
        b = measure_v2(img, ro, uv, search_px, diam_m, polarity, st, size_lock=size_lock, **kw)
        if annotate is not None:
            annotate(img, uv, search_px, b)
        return b
    return m


# ---- d. final focus, then lock --------------------------------------------------------------------------------

def _stage_xy(ro, scope=None):
    st = (ro or {}).get('stage') or {}
    if 'x' in st and 'y' in st:
        return float(st['x']), float(st['y'])
    cur = getattr(scope, 'cur', {}) or {}
    return float(cur.get('stageX', 0.0)), float(cur.get('stageY', 0.0))


def _answer_of(ro, b, Jn, scope=None):
    """Stage position that centres blob ``b`` seen in the frame with read-outs ``ro`` (no move needed)."""
    x, y = _stage_xy(ro, scope)
    dS = -float(ro['pixel']) * np.linalg.solve(Jn, np.array([b['dx'], b['dy']], float))
    return (x + float(dS[0]), y + float(dS[1]))


def _fully_in_view(b, shape, margin=1.0):
    h, w = shape
    r = 0.5 * float(b.get('diam_px', 0.0))
    return (b['u'] - r >= margin and b['u'] + r <= w - 1 - margin
            and b['v'] - r >= margin and b['v'] + r <= h - 1 - margin)


def _find(measure, img, ro, uv, narrow, diam, pol):
    h, w = img.shape
    b = measure(img, ro, tuple(uv), narrow, diam, pol)
    if b is None:
        b = measure(img, ro, tuple(uv), 0.45 * min(h, w), diam, pol)
    return b


def _two_frames(scope, measure, Jn, uv, narrow, diam, pol, wide_first=False, log=print):
    """Fresh frame + measure, then one more free fresh frame; returns (img, ro, b, [answers]) of the last frame in
    which the particle was found (b None if not found in the first)."""
    img, ro = fresh_frame(scope)
    h, w = img.shape
    b = measure(img, ro, tuple(uv), 0.45 * min(h, w), diam, pol) if wide_first else \
        _find(measure, img, ro, uv, narrow, diam, pol)
    if b is None:
        return img, ro, None, []
    answers = [_answer_of(ro, b, Jn, scope)]
    try:
        img2, ro2 = fresh_frame(scope)
        b2 = _find(measure, img2, ro2, (b['u'], b['v']), narrow, diam, pol)
    except Exception as e:                          # noqa: BLE001
        b2 = None
        log(f'  final lock: second frame failed ({e})')
    if b2 is not None:
        a2 = _answer_of(ro2, b2, Jn, scope)
        if math.hypot(a2[0] - answers[0][0], a2[1] - answers[0][1]) < max(0.5 * diam, 20 * ro['pixel']):
            answers.append(a2)
            img, ro, b = img2, ro2, b2
    return img, ro, b, answers


def _mean_spread(answers):
    A = np.array(answers, float)
    return (float(A[:, 0].mean()), float(A[:, 1].mean())), \
        (float(np.hypot(*(A.max(0) - A.min(0)))) if len(A) > 1 else None)


def final_lock(scope, blob, Jn, focus_fn, measure, log=print, *, tol_px=1.5, max_iter=3, scan_kw=None,
               shift_model=None):
    """Final fine focus, then the answer computed directly from frames taken AFTER it, then ONE move to it.

    1. fresh frames after the focus (+ scan_kw): answer_no_move = stage + dS, dS = -pixel * solve(Jn, [dx, dy])
       (averaged over 2 consecutive free fresh frames when found in both).
    2. one stage move to answer_no_move (the target must be in view and sharp AT SUBMIT, example 04 moves there),
       fresh frames, wide re-measure; the answer is recomputed there (averaged with the pre-move one when they
       agree within 1.5 um, else the post-move one if its offset is < 5 px).
    3. if the particle is NOT found after the move (live: charging sample, 'lost after centring move 1'): move BACK
       to the pre-move stage, re-measure and return the pre-move result, note='at pre-move position',
       answer=answer_no_move. blob is never None when a valid pre-move measurement exists.

    Args/Returns as before: (img, ro, blob, info); info: answer, answer_no_move, answer_post_move, answer_spread_m,
    moved, note, in_view, focus_shift_px, shift_px_per_mm, offsets, iterations, actions, ok.
    tol_px, max_iter: kept for compatibility (at most one centring move is made).
    """
    Jn = np.asarray(Jn, float)
    diam, pol = blob['diam_m'], blob.get('polarity')
    uv0 = np.array([blob['u'], blob['v']], float)
    f_before = float(scope.cur.get('focus', 0.0))
    actions = 0
    n0 = getattr(getattr(scope, 's', None), 'actions', None)
    if focus_fn is not None:
        focus_fn(scope)
    f_after = float(scope.cur.get('focus', f_before))
    df_mm = (f_after - f_before) * 1e3
    if scan_kw:
        scope.set(**scan_kw)
        actions += 1
    pred = uv0.copy()
    if shift_model is not None and abs(df_mm) > 1e-3:
        pred = pred + np.asarray(shift_model, float) * df_mm
    narrow = max(40.0, 0.6 * float(blob.get('diam_px', 40.0)) + 20)
    img, ro, b, ans_pre_list = _two_frames(scope, measure, Jn, pred, narrow, diam, pol, log=log)
    base = dict(focus_before=f_before, focus_after=f_after)
    if b is None:
        log('  final lock: particle not found after the focus change')
        return img, ro, None, dict(ok=False, note='lost after focus', actions=actions, **base)
    h, w = img.shape
    shift = np.array([b['u'], b['v']]) - uv0
    per_mm = (shift / df_mm).tolist() if abs(df_mm) > 1e-3 else None
    log(f"  final lock: focus {f_before * 1e3:.4f} -> {f_after * 1e3:.4f} mm moved the image by "
        f"({shift[0]:+.1f}, {shift[1]:+.1f}) px" + (f" = ({per_mm[0]:+.1f}, {per_mm[1]:+.1f}) px/mm" if per_mm else ''))
    ans0, spread0 = _mean_spread(ans_pre_list)
    offs = [math.hypot(b['dx'], b['dy'])]
    pre = (img, ro, b)
    sx0, sy0 = _stage_xy(ro, scope)
    log(f"  final lock: answer_no_move ({ans0[0] * 1e6:.3f}, {ans0[1] * 1e6:.3f}) um, offset {offs[0]:.1f} px")

    # one move to the answer, then re-measure (wide) there
    scope.set(stageX=ans0[0], stageY=ans0[1])
    actions += 1
    cxy = ((w - 1) / 2, (h - 1) / 2)
    img2, ro2, b2, ans_post_list = _two_frames(scope, measure, Jn, cxy, narrow, diam, pol, wide_first=True, log=log)
    ok_post = b2 is not None and _fully_in_view(b2, img2.shape)
    ans_post = spread = None
    if ok_post:
        ans_post, spread_post = _mean_spread(ans_post_list)
        off2 = math.hypot(b2['dx'], b2['dy'])
        d = math.hypot(ans_post[0] - ans0[0], ans_post[1] - ans0[1])
        if d <= 1.5e-6:
            ans, note = _mean_spread(ans_pre_list + ans_post_list)[0], 'moved, averaged'
            spread = _mean_spread(ans_pre_list + ans_post_list)[1]
        elif off2 < 5.0:
            ans, note, spread = ans_post, 'moved, post-move answer', spread_post
        else:
            ok_post = False
            log(f'  final lock: post-move answer disagrees by {d * 1e6:.2f} um with offset {off2:.1f} px')
    if ok_post:
        img, ro, b = img2, ro2, b2
        offs.append(math.hypot(b['dx'], b['dy']))
        moved = True
        log(f"  final lock: moved to the answer, offset {offs[0]:.1f} -> {offs[-1]:.1f} px ({note})")
    else:
        log('  final lock: particle not found (in view) after the move -> moving back to the pre-move stage')
        scope.set(stageX=sx0, stageY=sy0)
        actions += 1
        img3, ro3, b3, _ = _two_frames(scope, measure, Jn, (pre[2]['u'], pre[2]['v']), narrow, diam, pol, log=log)
        if b3 is not None:
            img, ro, b = img3, ro3, b3
            offs.append(math.hypot(b['dx'], b['dy']))
        else:
            img, ro, b = pre
        ans, spread, moved, note = ans0, spread0, False, 'at pre-move position'
    in_view = _fully_in_view(b, img.shape)
    log(f"  final lock: answer ({ans[0] * 1e6:.3f}, {ans[1] * 1e6:.3f}) um"
        + (f", spread {spread * 1e9:.0f} nm" if spread is not None else '') + f", {note}, in view {in_view}")
    total = (scope.s.actions - n0) if n0 is not None and hasattr(getattr(scope, 's', None), 'actions') else None
    info = dict(total_actions_incl_focus=total, ok=bool(in_view), answer=ans, answer_no_move=ans0,
                answer_post_move=ans_post, answer_spread_m=spread, moved=moved, note=note, in_view=bool(in_view),
                focus_shift_px=shift.tolist(), shift_px_per_mm=per_mm, offsets=offs, iterations=1,
                actions=actions, **base)
    return img, ro, b, info
