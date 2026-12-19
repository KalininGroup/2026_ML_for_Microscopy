#!/usr/bin/env python
# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver: SEM Defect Hunt, "Particle diameter" (``try-hunt-particle-size``).

Measures the diameter of the large loose particle [m]. Tolerance: 4 % relative (brief, hunt_runs/briefs.json);
answer ``s.submit(value=<diameter in metres>)``.

Refactor of Previous_work/particle_diameter_v4.py on top of hunt_particle_find.py (same specimen, same particle):
  1. Locate (reused unchanged from hunt_particle_find.Solver): geometry reset (tilt/rot/srot 0, so a sphere images
     as a circle), column alignment, slow survey, measured stage mapping, candidate ranking, zoom ladder to ~40 px.
  2. Measurement zoom: one more ladder step to ``--target-px`` (default 100 px across, window 60-150 px) so the
     edge blur is small relative to the diameter.
  3. Final focus AT the measurement magnification (hunt_particle_find.final_focus: fine_focus, else capped
     focus bracket -> stigX / stigY sweep with +-1.2 reach -> focus check; frames >= 0.45 s; no column prior).
  4. 2-3 slow sharp frames (built-in photo, ~3.5 s; fallback: averaged >= 0.45 s live frames). On each frame,
     v4's rim method made blur-aware: rays from the centre -> half-level crossing per ray -> robust circle fit
     (centre) -> erf step fit of the median radial profile (midpoint = edge, sigma = blur) -> + sigma^2/(2R)
     curvature correction (v4's ``r*(1 + .5*width^2)``). Diameter = 2 R * (hfw / image width).
  5. Gates (all must pass before --submit-practice sends anything): >= 2 frames measured, spread <= 3 %, focus
     status good, blur sigma <= 12 % of R, circle/erf estimates agree <= 3 %, size consistent with the locate
     blob, not charging, no competing candidate, no touch alarm.

Default: measure and report, NO answer. ``--submit-practice``: one practice answer when every gate passes.
Never contacts the scored challenge: the id is a module constant; the session is verified with the server
before any write and again right before the answer. Reads SEMTWIN_URL / SEMTWIN_KEY (the key is never printed).

Spyder::

    %run hunt_particle_size.py --inspect             # read-only: status, budget, brief
    %run hunt_particle_size.py                       # practice run: measure, no answer
    %run hunt_particle_size.py --submit-practice     # practice run + one answer if every gate passes

Offline: ``python hunt_particle_size.py --replay <folder with size_frame_*.npy + size_frames.json>``.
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

import hunt_particle_find as HPF

# ---- safety: the only challenge this file can touch ---------------------------------------------------------------
PRACTICE_ID = 'try-hunt-particle-size'
FORBIDDEN_IDS = frozenset({'hunt-particle-size', 'hunt-particle-find'})     # scored tasks: never started/written
assert PRACTICE_ID not in FORBIDDEN_IDS

TOLERANCE_REL = 0.04          # brief: maximum relative error 4 %
TARGET_PX = 100.0             # particle size at the measurement [px of the 1024-wide image]
TARGET_PX_RANGE = (60.0, 150.0)
N_FRAMES = 3                  # measurement frames (2 when the first two agree within AGREE_EARLY)
AGREE_EARLY = 0.01
MAX_SPREAD = 0.03             # frames must agree within 3 % (ptp / median)
MAX_SIGMA_REL = 0.12          # blur sigma <= 12 % of the radius (else focus is bad)
MAX_METHOD_DIFF = 0.03        # erf midpoint vs half-level circle
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hunt_runs', 'particle_size')


# ---- measurement (pure functions, offline-testable) ---------------------------------------------------------------

def _erfc(x):
    from scipy.special import erfc
    return erfc(x)


def _circle_fit(x, y, w=None):
    """Algebraic (Kasa) circle fit; returns cx, cy, r."""
    w = np.ones_like(x) if w is None else w
    A = np.column_stack([x, y, np.ones_like(x)]) * w[:, None]
    b = -(x * x + y * y) * w
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -D / 2, -E / 2
    return float(cx), float(cy), float(math.sqrt(max(cx * cx + cy * cy - F, 1e-12)))


def fit_disc(img, uv, d_px, polarity='bright', n_rays=180, smooth=0.7, iters=3):
    """Blur-aware diameter of a round particle near ``uv`` with rough diameter ``d_px`` [px].

    Rays from the centre; per ray the first downward crossing (from 0.6 R outward) of the half level between the
    interior (0.4-0.7 R) and the background (1.4-1.8 R) -> robust circle fit (centre, radius); repeated ``iters``
    times. Then an erf step (+ linear interior slope) is fitted to the median radial profile of the valid rays:
    the midpoint is the edge, sigma the blur; R += sigma^2 / (2 R) (curvature of a blurred disc, v4's correction).

    Returns dict(diam_px, diam_circle_px, sigma_px, u, v, ellipticity, valid_frac, resid_px, contrast, fit_rms);
    raises ValueError when the rim is clipped, has no contrast or the fits fail.
    """
    from scipy import ndimage as ndi
    from scipy.optimize import least_squares
    a = np.asarray(img, np.float64)
    if polarity == 'dark':
        a = -a
    if smooth:
        a = ndi.gaussian_filter(a, smooth)
    h, w = a.shape
    cx, cy = float(uv[0]), float(uv[1])
    R = 0.5 * float(d_px)
    if not R >= 4:
        raise ValueError('particle too small to measure')
    th = np.arange(n_rays) * (2 * math.pi / n_rays)
    ct, st = np.cos(th), np.sin(th)
    valid = None
    for _ in range(iters):
        if min(cx, cy, w - 1 - cx, h - 1 - cy) < 1.8 * R:
            raise ValueError('rim + background ring clipped by the frame')
        rr = np.arange(0.35 * R, 1.8 * R, 0.25)
        P = ndi.map_coordinates(a, [cy + st[:, None] * rr, cx + ct[:, None] * rr], order=1, mode='nearest')
        Ps = ndi.gaussian_filter1d(P, 1.5, axis=0, mode='wrap')
        inner = np.median(Ps[:, (rr >= 0.4 * R) & (rr <= 0.7 * R)], axis=1)
        outer = np.median(Ps[:, rr >= 1.4 * R], axis=1)
        contrast = inner - outer
        cmed = float(np.median(contrast))
        if not cmed > 0:
            raise ValueError('no particle contrast')
        half = 0.5 * (inner + outer)
        above = Ps >= half[:, None]
        win = (rr >= 0.6 * R) & (rr <= 1.45 * R)
        down = above[:, :-1] & ~above[:, 1:] & win[None, :-1]
        has = down.any(axis=1)
        j = np.argmax(down, axis=1)
        i = np.arange(n_rays)
        p0, p1 = Ps[i, j], Ps[i, np.minimum(j + 1, len(rr) - 1)]
        frac = np.clip((p0 - half) / np.maximum(p0 - p1, 1e-12), 0, 1)
        rc = rr[j] + frac * 0.25
        ok = has & (contrast > 0.3 * cmed)
        if ok.sum() < 0.5 * n_rays:
            raise ValueError(f'too few rim crossings ({int(ok.sum())}/{n_rays})')
        x, y = cx + ct * rc, cy + st * rc
        for _k in range(3):                                    # robust refit: drop crossings on neighbours / noise
            fx, fy, fr = _circle_fit(x[ok], y[ok])
            res = np.hypot(x - fx, y - fy) - fr
            mad = 1.4826 * float(np.median(np.abs(res[ok] - np.median(res[ok]))))
            ok_new = has & (contrast > 0.3 * cmed) & (np.abs(res) <= max(3.0 * mad, 0.75))
            if ok_new.sum() < 0.5 * n_rays or np.array_equal(ok_new, ok):
                break
            ok = ok_new
        if not (0.6 * R < fr < 1.5 * R):
            raise ValueError('circle fit far from the expected size')
        cx, cy, R = fx, fy, fr
        valid = ok
    # azimuthal distribution of the crossings: ellipticity from r(theta) = R + a cos 2t + b sin 2t
    M =np.column_stack([np.ones(valid.sum()), np.cos(2 * th[valid]), np.sin(2 * th[valid])])
    coef, *_ = np.linalg.lstsq(M, np.hypot(x[valid] - cx, y[valid] - cy), rcond=None)
    ellip = float(2 * math.hypot(coef[1], coef[2]) / max(coef[0], 1e-9))
    # erf fit of the median radial profile (valid rays only), first wide then local around the edge
    dr = 0.25
    rr = np.arange(0.45 * R, 1.75 * R, dr)
    P = ndi.map_coordinates(a, [cy + st[valid, None] * rr, cx + ct[valid, None] * rr], order=1, mode='nearest')
    prof = np.median(P, axis=0)
    bg0 = float(np.median(prof[rr >= 1.4 * R]))
    L0 = float(np.median(prof[(rr >= 0.5 * R) & (rr <= 0.75 * R)])) - bg0
    scale = max(abs(L0), 1e-9)

    def model(p, r):
        e, s, bg, L, sl = p
        return bg + (L + sl * (r - e)) * 0.5 * _erfc((r - e) / (math.sqrt(2) * s))

    def fit(lo, hi, p0):
        m = (rr >= lo) & (rr <= hi)
        rs, ps = rr[m], prof[m] / scale
        q0 = [p0[0], p0[1], p0[2] / scale, p0[3] / scale, p0[4] / scale]
        lb = [0.6 * R, 0.3, -np.inf, 0.05, -np.inf]
        ub = [1.4 * R, 0.4 * R, np.inf, np.inf, np.inf]
        q0 = list(np.clip(q0, np.array(lb) + 1e-9, np.array(ub) - 1e-9))
        r_ = least_squares(lambda q: model(q, rs) - ps, q0, bounds=(lb, ub), loss='soft_l1', f_scale=0.05)
        q = r_.x
        rms = float(np.sqrt(np.mean((model(q, rs) - ps) ** 2)))
        return [q[0], q[1], q[2] * scale, q[3] * scale, q[4] * scale], rms

    p, rms = fit(0.45 * R, 1.75 * R, [R, max(1.0, 0.03 * R), bg0, L0, 0.0])
    e, s = p[0], p[1]
    win_in, win_out = max(5 * s, 0.2 * R), max(6 * s, 0.3 * R)
    p2, rms2 = fit(max(0.45 * R, e - win_in), min(1.75 * R, e + win_out), p)
    if abs(p2[0] - e) < 0.05 * R and p2[1] > 0:
        p, rms = p2, rms2
    e, s = float(p[0]), float(p[1])
    if not p[3] > 0:
        raise ValueError('erf fit: no step')
    e_corr = e + s * s / (2 * e)
    return dict(diam_px=2 * e_corr, diam_erf_raw_px=2 * e, diam_circle_px=2 * R, sigma_px=s, u=cx, v=cy,
                ellipticity=ellip, valid_frac=float(valid.mean()), resid_px=float(mad),
                contrast=float(p[3]), fit_rms=rms)


def frame_pixel(img, ro):
    """Pixel size [m] of THIS image: hfw / image width (independent of the scan resolution); cross-checked with
    ro['pixel'] when the widths match."""
    w = np.shape(img)[1]
    hfw = ro.get('hfw')
    if hfw:
        return float(hfw) / w
    return float(ro['pixel'])


def measure_frames(frames, uv, d_px_hint, polarity):
    """Fit each (img, ro) frame; returns (results, summary). The hint is in pixels of the first frame."""
    out = []
    w0 = np.shape(frames[0][0])[1]
    for img, ro in frames:
        k = np.shape(img)[1] / w0
        try:
            f = fit_disc(img, (uv[0] * k, uv[1] * k), d_px_hint * k, polarity)
        except ValueError as ex:
            out.append(dict(error=str(ex)))
            continue
        pix = frame_pixel(img, ro)
        f.update(pixel_m=pix, diam_m=f['diam_px'] * pix, diam_circle_m=f['diam_circle_px'] * pix,
                 sigma_rel=f['sigma_px'] / (0.5 * f['diam_px']),
                 charging=bool(ro.get('charging')))
        out.append(f)
        uv, d_px_hint = (f['u'] / k, f['v'] / k), f['diam_px'] / k
    good = [f for f in out if 'diam_m' in f and not f['charging']]
    if not good:
        return out, dict(n=0)
    d = np.array([f['diam_m'] for f in good])
    dc = np.array([f['diam_circle_m'] for f in good])
    med = float(np.median(d))
    return out, dict(n=len(good), diam_m=float(np.mean(d)), median_m=med,
                     spread=float(np.ptp(d) / med) if len(d) > 1 else None,
                     circle_m=float(np.median(dc)), method_diff=float(abs(np.median(dc) / med - 1)),
                     sigma_rel=float(np.median([f['sigma_rel'] for f in good])),
                     sigma_px=float(np.median([f['sigma_px'] for f in good])),
                     ellipticity=float(np.median([f['ellipticity'] for f in good])),
                     diam_px=float(np.median([f['diam_px'] for f in good])))


def focus_good(fpass):
    m, st = (fpass or {}).get('method'), (fpass or {}).get('status')
    return (m == 'fine_focus' and st == 'ok') or (m == 'brackets' and st in ('fit', 'argmax'))


def gates(meas, fpass, blob_diam_m, charging, competing, alarm):
    g = {
        'frames>=2': meas.get('n', 0) >= 2,
        'spread<=3%': meas.get('spread') is not None and meas['spread'] <= MAX_SPREAD,
        'focus_status_good': focus_good(fpass),
        'blur_sigma<=12%R': meas.get('sigma_rel') is not None and meas['sigma_rel'] <= MAX_SIGMA_REL,
        'erf_vs_circle<=3%': meas.get('method_diff') is not None and meas['method_diff'] <= MAX_METHOD_DIFF,
        'size_in_window': meas.get('diam_px') is not None and 0.5 * TARGET_PX_RANGE[0] <= meas['diam_px'] <= 400,
        'consistent_with_locate_blob': bool(meas.get('diam_m')) and bool(blob_diam_m)
        and 0.75 < meas['diam_m'] / blob_diam_m < 1.33,
        'not_charging': not charging,
        'no_competing': not competing,
        'no_alarm': not alarm,
    }
    return g


# ---- session safety ------------------------------------------------------------------------------------------------

class SizePracticeSession(HPF.PracticeOnlySession):
    """hunt_particle_find's write-guard, bound to PRACTICE_ID of THIS module; answers are value-only."""

    def verify(self):
        own = HPF._cid(self._s.challenge)
        listed, found = None, False
        for e in self._c.sessions():
            if e.id == self._s.id:
                found, listed = True, HPF._cid(e.challenge)
        bad = {own, listed} & FORBIDDEN_IDS
        if bad:
            raise HPF.SafetyError(f'session {self._s.id} belongs to a scored challenge {bad}: refusing to touch it')
        if self.mode == 'practice':
            ok = found and own == PRACTICE_ID and listed == PRACTICE_ID
        else:
            ok = found and own is None and listed is None
        if not ok:
            raise HPF.SafetyError(f'session {self._s.id} could not be verified as {self.mode} '
                                  f'(session says {own!r}, server lists {listed!r}, found={found})')
        self._verified = True
        return True

    def submit(self, **answer):
        if set(answer) != {'value'} or not (isinstance(answer['value'], float) and math.isfinite(answer['value'])
                                            and answer['value'] > 0):
            raise HPF.SafetyError(f'only one positive finite value [m] is accepted, got {answer!r}')
        return super().submit(**answer)


# ---- solver ----------------------------------------------------------------------------------------------------------

class SizeSolver(HPF.Solver):
    """hunt_particle_find.Solver with a measurement finish instead of the locate answer."""

    def __init__(self, *a, target_px=TARGET_PX, n_frames=N_FRAMES, use_photo=True, **k):
        super().__init__(*a, **k)
        self.target_px = float(np.clip(target_px, *TARGET_PX_RANGE))
        self.n_frames = int(np.clip(n_frames, 2, 3))
        self.use_photo = use_photo
        self.summary['practice_id'] = PRACTICE_ID if self.mode == 'practice' else None
        self.summary['task'] = 'particle diameter'

    # -- measurement zoom + focus at the measurement magnification
    def finish(self, sc, img, ro, b, Jn):
        pol = b['polarity']
        self._final_stage = False
        self._cand_diam, self._cand_pol = b['diam_m'], pol
        self.rec.phase = 'measure-zoom'
        if b['diam_px'] < 0.85 * self.target_px or b['diam_px'] > 1.5 * self.target_px:
            img, ro, b2, Jn, trace = self.ladder(sc, (img, ro), b, Jn, final_px=self.target_px)
            self.summary['measure_zoom'] = [{k: v for k, v in e.items() if k != 'Jn'} for e in trace]
            if b2 is None or trace[-1].get('lost_at') is not None:
                raise HPF.Stop(f"particle lost in the measurement zoom (lost at {trace[-1].get('lost_at')})")
            b, Jn = b2, np.asarray(Jn, float)
        self.log(f"  measurement magnification {ro['mag']:.0f}x: particle {b['diam_px']:.0f} px "
                 f"({b['diam_m'] * 1e6:.2f} um)")
        self.phase('measure zoom', guard=False)
        self._final_stage = True
        self._cand_diam = b['diam_m']
        img, ro, bb = self._find_now(sc, b)
        bb = bb or b
        self.rec.phase = 'final-focus'
        fpass = self.final_focus(sc, bb, ro)
        self.phase('fine focus', guard=False)
        img, ro, bb2 = self._find_now(sc, bb)
        bb = bb2 or bb
        # keep the rim + background ring (1.8 R) inside the frame
        h, w = img.shape
        r = 0.5 * bb['diam_px']
        if min(bb['u'], bb['v'], w - 1 - bb['u'], h - 1 - bb['v']) < 2.0 * r + 4:
            img, ro, bb, _ = self.centre(sc, img, ro, bb, Jn, tol_px=3.0, max_iter=2)
        self.phase('measure', guard=True)
        return self.measure_and_answer(sc, img, ro, bb, Jn, fpass)

    def _resume_live(self, sc):
        for name in ('resume', 'live', 'unfreeze', 'run'):
            if name in (sc.actions or ()):
                try:
                    self.sess.act(name)
                except Exception as e:                  # noqa: BLE001
                    self.log(f'  resume {name!r} failed: {e}')
                break
        sc.dirty = sc.slow_dirty = True
        sc.need_settle = True

    def slow_frame(self, sc):
        """One slow sharp frame: photo (~3.5 s) when offered and it did not charge, else 2 averaged live frames
        (>= 0.45 s each, final_scan settings). Returns (img, ro, how)."""
        if self.use_photo and not getattr(self, '_photo_charged', False):
            ph = self.photo(sc)
            self._resume_live(sc)
            if ph is not None:
                img, ro = np.asarray(ph[0], np.float64), ph[1]
                if not ro.get('charging'):
                    return img, ro, 'photo'
                self._photo_charged = True
                self.warn('photo charged the sample: live frames from now on')
        f1, ro1 = sc.frame()
        f2, ro2 = sc.frame()
        return 0.5 * (np.asarray(f1, np.float64) + np.asarray(f2, np.float64)), ro2, 'live x2'

    def measure_and_answer(self, sc, img, ro, bb, Jn, fpass):
        frames, hows = [], []
        uv, dpx = (bb['u'], bb['v']), float(bb['diam_px'])
        meas, res = {}, []
        for k in range(self.n_frames):
            im, r_, how = self.slow_frame(sc)
            frames.append((im, r_))
            hows.append(how)
            k0 = np.shape(frames[0][0])[1] / np.shape(img)[1]   # photo may differ in resolution from the live frame
            res, meas = measure_frames(frames, (uv[0] * k0, uv[1] * k0), dpx * k0, bb['polarity'])
            last = res[-1]
            self.log(f"  frame {k + 1} ({how}): " + (f"d {last['diam_m'] * 1e6:.3f} um = {last['diam_px']:.1f} px, "
                                                    f"sigma {last['sigma_px']:.2f} px, circle "
                                                    f"{last['diam_circle_m'] * 1e6:.3f} um, ellipticity "
                                                    f"{last['ellipticity']:.3f}" if 'diam_m' in last
                                                    else f"no fit ({last.get('error')})"))
            if k == 1 and meas.get('n') == 2 and meas['spread'] <= AGREE_EARLY:
                break
            if sc.alarm:
                break
        charging = any(r_.get('charging') for _, r_ in frames) or bool(getattr(sc, 'charging', False))
        g = gates(meas, fpass, self._cand_diam, charging, self.summary.get('competing'), sc.alarm)
        self.summary['measurement'] = dict(frames=[{k: v for k, v in f.items()} for f in res], how=hows,
                                           result=meas, mag=ro.get('mag'), focus=sc.cur.get('focus'),
                                           stig=[sc.cur.get('stigX'), sc.cur.get('stigY')],
                                           tilt=(frames[-1][1].get('stage') or {}).get('tilt'))
        self.summary['checks'] = g
        self.final_img, self.final_blob = frames[-1][0], dict(bb, **({'u': res[-1]['u'], 'v': res[-1]['v'],
                                                                     'diam_px': res[-1]['diam_px']}
                                                                    if 'diam_px' in res[-1] else {}))
        self.size_frames = frames
        x, y = HPF.stage_of(ro)
        self.summary['final'] = dict(stage=[x, y], answer=[x, y], mag=ro['mag'], pixel=ro['pixel'],
                                     diam_m=bb['diam_m'], diam_px=bb['diam_px'], polarity=bb['polarity'],
                                     focus=sc.cur.get('focus'), Jn=np.asarray(Jn).tolist(), residual_m=0.0,
                                     value_m=meas.get('diam_m'))
        if meas.get('n'):
            sp = '-' if meas.get('spread') is None else f"{meas['spread'] * 100:.2f} %"
            self.log(f"DIAMETER {meas['diam_m'] * 1e6:.3f} um ({meas['diam_m']:.6e} m) from {meas['n']} frame(s), "
                     f"spread {sp}, blur sigma {meas['sigma_px']:.2f} px ({meas['sigma_rel'] * 100:.1f} % of R), "
                     f"circle {meas['circle_m'] * 1e6:.3f} um, {meas['diam_px']:.0f} px")
        for k, v in g.items():
            self.log(f"  check {k:28s} {'ok' if v else 'FAILED'}")
        self.phase('final check', guard=False)
        if self.do_submit:
            if not all(g.values()):
                self.warn('a gate failed: the practice answer is NOT sent')
            else:
                run = self.run_state()
                used = run.get('actions_used')
                self.summary['actions_before_answer'] = used if used is not None else self.sess.writes
                if HPF.PRACTICE_BUDGET['actions'] - self.summary['actions_before_answer'] < 1:
                    raise HPF.Stop('no action left for the answer')
                r = self.sess.submit(value=float(meas['diam_m']))
                self.summary['submitted'] = True
                self.summary['verdict'] = r
                self.log(f'PRACTICE answer value={meas["diam_m"]:.6e} m sent -> {r}')
        return self.summary


# ---- outputs -------------------------------------------------------------------------------------------------------

def save_size_outputs(solver, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    s = solver.summary
    paths = {}
    frames = getattr(solver, 'size_frames', None) or []
    meta = []
    for i, (im, ro) in enumerate(frames):
        p = os.path.join(out_dir, f'{tag}_size_frame_{i}.npy')
        np.save(p, np.asarray(im, np.float32))
        meta.append(dict(file=os.path.basename(p), hfw=ro.get('hfw'), pixel=ro.get('pixel'), mag=ro.get('mag'),
                         charging=ro.get('charging')))
    if frames:
        m = s.get('measurement') or {}
        fr = [f for f in m.get('frames', []) if 'u' in f]
        hint = dict(u=fr[0]['u'], v=fr[0]['v'], diam_px=fr[0]['diam_px']) if fr else \
            dict(u=solver.final_blob['u'], v=solver.final_blob['v'], diam_px=solver.final_blob['diam_px'])
        p = os.path.join(out_dir, f'{tag}_size_frames.json')
        with open(p, 'w') as fh:
            json.dump(dict(frames=meta, hint=hint, polarity=solver.final_blob.get('polarity', 'bright')), fh,
                      indent=1, default=HPF._json_default)
        paths['frames_json'] = p
    try:
        if frames:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.patches import Circle
            im = np.asarray(frames[-1][0], float)
            lo, hi = np.percentile(im, [0.5, 99.8])
            fig = Figure(figsize=(10.24, 8.3), dpi=100)
            FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0.07, 1, 0.93])
            ax.imshow(im, cmap='gray', vmin=lo, vmax=hi)
            m = (s.get('measurement') or {})
            res = m.get('result') or {}
            for f in m.get('frames', []):
                if 'u' in f:
                    ax.add_patch(Circle((f['u'], f['v']), f['diam_px'] / 2, fill=False, color='c', lw=0.8))
            ax.set_axis_off()
            ok = all((s.get('checks') or {}).values())
            sp = res.get('spread')
            fig.text(0.01, 0.02, (f"d = {res['diam_m'] * 1e6:.3f} um ({res['diam_px']:.0f} px) | spread "
                                  f"{'-' if sp is None else f'{sp * 100:.2f} %'} | sigma {res['sigma_px']:.2f} px | "
                                  if res.get('n') else 'no measurement | ')
                     + f"gates {'all ok' if ok else 'FAILED'}", fontsize=10)
            p = os.path.join(out_dir, f'{tag}_size.png')
            fig.savefig(p)
            paths['size_png'] = p
    except Exception as e:                           # noqa: BLE001
        solver.log(f'  (could not save the image: {e})')
    s['outputs'] = paths
    p = os.path.join(out_dir, f'{tag}_summary.json')
    with open(p, 'w') as fh:
        json.dump(s, fh, indent=1, default=HPF._json_default)
    paths['summary_json'] = p
    return paths


# ---- entry points ----------------------------------------------------------------------------------------------------

def practice_entry(client):
    for ch in client.challenges():
        if ch.get('id') == PRACTICE_ID:
            return ch
    return None


def start_practice(client):
    s = client.start(PRACTICE_ID)
    if HPF._cid(s.challenge) != PRACTICE_ID:
        raise HPF.SafetyError(f'server returned a session for {HPF._cid(s.challenge)!r}, not {PRACTICE_ID!r}')
    return s


def solve(client, submit=False, out_dir=DEFAULT_OUT, max_survey_frames=16, resume=True, log=print,
          target_px=TARGET_PX, n_frames=N_FRAMES, use_photo=True, snapshots='off'):
    """Practice run: locate (hunt_particle_find), measure, optionally answer. Returns the summary or None."""
    HPF._purge_helper_modules()
    tag = _dt.datetime.now().strftime('%Y%m%d-%H%M%S') + '_size'
    lines = []
    outer = log

    def log(msg='', *a, **k):
        outer(msg)
        lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
    entry = practice_entry(client)
    if entry is None:
        log(f'{PRACTICE_ID} is not in your challenge list: stopping')
        return None
    status, open_sid = entry.get('status'), entry.get('session')
    log(f"{PRACTICE_ID}: status {status!r}, attempts left {entry.get('attempts_left')}, budget {entry.get('budget')}, "
        f"open session {'yes' if open_sid else 'no'}")
    if not open_sid and status not in HPF.FRESH_STATUSES:
        log(f'practice status is {status!r}: not starting. Run --inspect.')
        return None
    if entry.get('attempts_left') == 0:
        log('no practice answers left: stopping')
        return None
    raw = start_practice(client)
    sess = SizePracticeSession(client, raw, 'practice', allow_submit=submit)
    sess.verify()
    saved = HPF.load_resume(out_dir) if resume else {}
    solver = SizeSolver(sess, client, 'practice', submit=submit, max_survey_frames=max_survey_frames,
                        out_dir=out_dir, log=log, resume=saved, target_px=target_px, n_frames=n_frames,
                        use_photo=use_photo)
    solver.rec = HPF.Recorder(out_dir, snapshots, log)
    solver.run()
    s = solver.summary
    s['tag'] = tag
    if s.get('final'):
        HPF.save_resume(out_dir, dict(session=sess.id, stage=s['final']['stage'], mag=s['final']['mag'],
                                      focus=s['final']['focus'], diam_m=s['final']['diam_m'],
                                      polarity=s['final']['polarity'], Jn=s['final']['Jn'],
                                      competing=s.get('competing', [])))
    paths = save_size_outputs(solver, out_dir, tag)
    lp = os.path.join(out_dir, f'{tag}_log.txt')
    paths['log_txt'] = lp
    log('=' * 78)
    log(f"{'STOPPED: ' + s['stopped'] if s.get('stopped') else 'pipeline completed'}")
    res = (s.get('measurement') or {}).get('result') or {}
    if res.get('n'):
        log(f"diameter {res['diam_m']:.6e} m ({res['diam_m'] * 1e6:.3f} um); gates "
            f"{'all passed' if all(s['checks'].values()) else [k for k, v in s['checks'].items() if not v]}")
    v = s.get('verdict')
    log(f"verdict: {v if v else 'not submitted'}")
    log(f"client writes {s.get('writes')}, frames {s.get('frames')}, local wall {HPF._f(s.get('wall_s'))} s")
    for k, p in paths.items():
        log(f'  {k}: {p}')
    with open(lp, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    return s


def replay(folder, log=print):
    """Offline: re-measure saved frames (<tag>_size_frames.json + .npy) of a run."""
    import glob
    js = sorted(glob.glob(os.path.join(folder, '*_size_frames.json')))
    if not js:
        raise SystemExit(f'no *_size_frames.json in {folder}')
    with open(js[-1]) as fh:
        d = json.load(fh)
    frames = [(np.load(os.path.join(folder, m['file'])), m) for m in d['frames']]
    h = d['hint']
    res, meas = measure_frames(frames, (h['u'], h['v']), h['diam_px'], d.get('polarity', 'bright'))
    for r in res:
        log(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}))
    log(json.dumps(meas, indent=1))
    return meas


def inspect(client, log=print):
    e = practice_entry(client)
    if e is None:
        log(f'{PRACTICE_ID} not in the track')
        return None
    info = client.challenge(PRACTICE_ID)
    for k in ('id', 'title', 'status', 'attempts_left', 'session', 'budget', 'brief', 'answer_format', 'locked'):
        log(f'{k}: {json.dumps(info.get(k, e.get(k)), default=str)}')
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description='PRACTICE-ONLY particle diameter for ' + PRACTICE_ID)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send one practice answer if every gate passes')
    g.add_argument('--inspect', action='store_true', help='read-only: practice status and brief')
    g.add_argument('--replay', metavar='FOLDER', help='offline: re-measure saved size frames')
    ap.add_argument('--target-px', type=float, default=TARGET_PX, help='particle size at the measurement (60-150)')
    ap.add_argument('--frames', type=int, default=N_FRAMES, choices=(2, 3))
    ap.add_argument('--no-photo', action='store_true', help='averaged live frames instead of the photo action')
    ap.add_argument('--max-survey-frames', type=int, default=16)
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    ap.add_argument('--no-resume', action='store_true')
    a = ap.parse_args(argv)
    if a.replay:
        replay(a.replay)
        return 0
    url, key = os.environ.get('SEMTWIN_URL'), os.environ.get('SEMTWIN_KEY')
    if not url or not key:
        print('SEMTWIN_URL and SEMTWIN_KEY must be set in this environment (the key is never printed).')
        return 2
    from semtwin import TwinError
    c = HPF._patient_client(url, key)
    try:
        if a.inspect:
            inspect(c)
            return 0
        s = solve(c, submit=a.submit_practice, out_dir=a.out_dir, max_survey_frames=a.max_survey_frames,
                  resume=not a.no_resume, target_px=a.target_px, n_frames=a.frames, use_photo=not a.no_photo)
        if s is None:
            return 1
        return 0 if ((s.get('measurement') or {}).get('result') or {}).get('n') and not s.get('stopped') else 1
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 2
    except HPF.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    finally:
        c.close()


if __name__ == '__main__':
    rc = main()
    if not HPF._in_ipython():
        sys.exit(rc)
