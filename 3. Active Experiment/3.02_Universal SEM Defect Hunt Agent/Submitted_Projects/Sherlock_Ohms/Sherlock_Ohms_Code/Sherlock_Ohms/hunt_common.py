# SPDX-License-Identifier: CECILL-B
"""Shared toolkit for the PRACTICE-ONLY "SEM Defect Hunt" solvers (pad crack, track crack, track short, gap
particle, cone angle, ...). Task-agnostic: each task script hard-codes ONE practice id ``try-hunt-<name>``, supplies
its own detector / measurement functions and uses the pieces below for everything else.

Nothing here talks to a server on import. Every instrument call goes through a ``SafeSession`` that refuses to
write to anything but the practice challenge it was opened for (or an unscored sandbox), and refuses answers unless
the caller explicitly allows them. The key is never read here except through ``client_from_env`` (environment only,
never printed or logged).

Lessons from the particle task (hunt_particle_find.py, live practice runs 2026-12-16/17)
------------------------------------------------------------------------------------------
WORKED (reused here, mostly by importing the original code):
  * Geometry reset first: tilt / rot / srot / beam shift -> 0, full frame, focus = stage working distance
    (``setup_column``). Pixel -> stage is then a near-identity mapping and the focus is uniform over the field.
  * Column alignment from the panel meters only: gun tilt/shift -> max gunTransmission, aperture -> zero wobble
    swing (proposals/align_column.align_gun / align_aperture).
  * Spot reduction after the gun alignment (spot -= log2(transmission gain), min 2) to limit the dose: the sample
    charged at ~4e-4 C/m^2 per native pixel; 8e-5 was safe (``dose_per_px`` / ``dwell_for_dose``).
  * Low-mag slow-scan survey (dose decides detection, not resolution) + stage-mapping calibration from two known
    stage moves, verified against geometric priors (proposals/mapping_zoom.calibrate_mapping).
  * Zoom ladder in steps <= 2.5x with RE-DETECTION at every step and a centring move (``goto_and_zoom``).
  * Fresh-frame waiting: scan-frame counter must advance by >= 2 after a write, stale-row check with a cheap
    re-fetch (hunt_particle_find.Scope.frame, used as is).
  * Final lock: one stage move to centre the target, re-measure on fresh frames, average (``final_lock``).
  * Built-in ``photo`` action (slow high-quality frame) right before submitting (``photo``).
  * Practice-only safety wrapper: verify the session's challenge id on the session object AND in the server's
    session list before the first write and again right before every submit; submit only with an explicit flag.
DID NOT WORK (so the tools here are deliberately different):
  * The final high-mag focus by MAXIMISING an edge-ratio metric with a walking search: noisy, wandered in stig and
    focus, and the server's "target not sharp" verdict was not predicted by the metric value.
  * Hard-coded focus priors from one column (``wd - 80 um``) failed on the scored column. NO practice-specific
    priors here: every focus search starts from the current value / stage wd and brackets symmetrically.
  What to do instead (``focus_bracket`` / ``stig_bracket``): coarse focus sweeps at low/moderate mag on a
  high-contrast feature; for the final step a SYMMETRIC through-focus bracket (default +-3 depth-of-field steps),
  every point averaged over several fresh frames, a ROBUST parabola fit (IRLS, Tukey weights) of a gradient /
  high-frequency metric around the peak, the vertex used only when it lies inside the bracket (else the bracket is
  extended / widened); stig tuned with the same symmetric-bracket fit. The full curve and fit are returned so the
  task scripts can log them to the run summary and compare with server verdicts.

API (see each docstring)
  safety     SafetyError, Stop, SafeSession, open_practice, open_sandbox, client_from_env, budget_guard
  scope      Scope(sess, log)  (= hunt_particle_find.Scope: clamping, frame-time cache, fresh-frame rules)
  column     setup_column, check_exposure, dose_per_px, dwell_for_dose
  geometry   image_centre, stage_of, stage_delta, stage_of_pixel, pixel_of_stage, mag_for, field_K
  mapping    calibrate_mapping, survey, plan_grid
  zoom       goto_and_zoom
  focus      gradient_energy, hf_energy, edge_ratio_metric, make_metric, depth_step, fit_parabola, analyse_curve,
             control_bracket, focus_bracket, stig_bracket
  finish     photo, final_lock
  logging    RunLog  (hunt_runs/<task>/log.txt + summary.json + a few PNGs, overwritten each run)
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRACTICE_PREFIX = 'try-'
SAFE_DOSE = 8e-5          # [C/m^2 per native pixel] no charging seen live; charging started at ~4e-4
CHARGE_DOSE = 4e-4
FULL = 65535.0
FRESH_STATUSES = {None, '', 'new', 'open', 'available', 'ready', 'not-started', 'not_started', 'todo', 'unplayed',
                  'idle', 'started', 'running', 'in-progress', 'in_progress', 'playing'}
SHIFT_KEYS = ('beamshiftx', 'beamshifty', 'bsx', 'bsy', 'shiftx', 'shifty', 'imageshiftx', 'imageshifty')


# ---- lazy imports of the proven code ---------------------------------------------------------------------------------

def _H():
    """hunt_particle_find (Scope, focus helpers, navigation, photo); numpy only, no network on import."""
    import hunt_particle_find as H
    return H


def _MZ():
    from proposals import mapping_zoom as MZ
    return MZ


def _SD():
    from proposals import scan_detect as SD
    return SD


def _AC():
    from proposals import align_column as AC
    return AC


def _FE():
    from proposals import focus_edge as FE
    return FE


# ---- safety ------------------------------------------------------------------------------------------------------------

class SafetyError(RuntimeError):
    """An operation could touch something other than the practice challenge (or a sandbox)."""


class Stop(Exception):
    """Ends a pipeline early with a reason (no answer is sent)."""


def _cid(ch):
    if isinstance(ch, dict):
        return ch.get('id')
    return ch


def check_practice_id(practice_id):
    """Raise unless ``practice_id`` is a practice id ('try-...'). Returns the scored id it must never touch."""
    if not isinstance(practice_id, str) or not practice_id.startswith(PRACTICE_PREFIX) \
            or len(practice_id) <= len(PRACTICE_PREFIX):
        raise SafetyError(f'{practice_id!r} is not a practice challenge id (must start with {PRACTICE_PREFIX!r})')
    return practice_id[len(PRACTICE_PREFIX):]


class SafeSession:
    """Wraps a semtwin Session. Instrument writes are allowed only after the session was verified with the server as
    belonging to ``practice_id`` (or, with ``sandbox=True``, as an unscored sandbox). Verification happens on the first
    write and again right before every submit. ``submit`` needs ``allow_submit=True`` and is refused in a sandbox.
    Automatic procedures (act('auto...')) are refused (locked in the scored runs; the solvers must not depend on them).
    """

    def __init__(self, client, session, practice_id, allow_submit=False, sandbox=False, max_submits=None):
        self.forbidden = {check_practice_id(practice_id)}
        self._c, self._s = client, session
        self.practice_id = practice_id
        self.sandbox = bool(sandbox)
        self.allow_submit = bool(allow_submit) and not self.sandbox
        self.max_submits = max_submits
        self._verified = False
        self.writes = 0
        self.submits = []
        self.id = session.id
        self.clock = getattr(session, 'clock', {'mode': 'simulated'})
        self.challenge = getattr(session, 'challenge', None)

    def verify(self):
        own = _cid(getattr(self._s, 'challenge', None))
        listed, found = None, False
        for e in self._c.sessions():
            if e.id == self._s.id:
                found, listed = True, _cid(e.challenge)
        bad = {own, listed} & self.forbidden
        if bad or any(isinstance(x, str) and not x.startswith(PRACTICE_PREFIX) for x in (own, listed)):
            raise SafetyError(f'session {self._s.id} belongs to a scored challenge ({own!r} / {listed!r}): refusing')
        if self.sandbox:
            ok = found and own is None and listed is None
        else:
            ok = found and own == self.practice_id and listed == self.practice_id
        if not ok:
            raise SafetyError(f'session {self._s.id} not verified as {"sandbox" if self.sandbox else self.practice_id} '
                              f'(session says {own!r}, server lists {listed!r}, found={found})')
        self._verified = True
        return True

    def _check(self):
        if not self._verified:
            self.verify()

    # reads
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
        if str(name).lower().startswith('auto'):
            raise SafetyError(f'automatic procedure {name!r} refused (locked in scored runs)')
        self._check()
        self.writes += 1
        return self._s.act(name)

    def wait(self, seconds):
        self._check()
        self.writes += 1
        return self._s.wait(seconds)

    def submit(self, **answer):
        if self.sandbox:
            raise SafetyError('no answers in a sandbox')
        if not self.allow_submit:
            raise SafetyError('answers are refused unless the session was opened with allow_submit=True')
        if self.max_submits is not None and len(self.submits) >= self.max_submits:
            raise SafetyError(f'submit limit of this script reached ({self.max_submits})')
        self.verify()                                   # fresh check right before the answer
        self.writes += 1
        r = self._s.submit(**answer)
        self.submits.append(dict(answer=answer, result=r))
        return r

    def close(self):
        """Close only a sandbox (a practice run stays open on the server)."""
        if self.sandbox:
            try:
                self._s.close()
            except Exception:                           # noqa: BLE001
                pass


def practice_entry(client, practice_id):
    check_practice_id(practice_id)
    for ch in client.challenges():
        if ch.get('id') == practice_id:
            return ch
    return None


def open_practice(client, practice_id, log=print, allow_submit=False, max_submits=1):
    """Start / resume the practice run ``practice_id`` and return a verified SafeSession, or None (reason logged).

    Same checks as hunt_particle_find.solve: the id must be in the track, its status a plain start (or an open session
    to resume), answers left > 0. The server's returned session must carry the same id.
    """
    scored = check_practice_id(practice_id)
    entry = practice_entry(client, practice_id)
    if entry is None:
        log(f'{practice_id} is not in your challenge list: stopping')
        return None
    status, open_sid = entry.get('status'), entry.get('session')
    log(f"{practice_id}: status {status!r}, attempts left {entry.get('attempts_left')}, budget {entry.get('budget')}, "
        f"open session {'yes' if open_sid else 'no'}")
    if not open_sid and status not in FRESH_STATUSES:
        log(f'practice status is {status!r}: not starting (restart not verified). Check the guide, or use a sandbox.')
        return None
    if entry.get('attempts_left') == 0:
        log('no practice answers left: stopping')
        return None
    raw = client.start(practice_id)
    got = _cid(getattr(raw, 'challenge', None))
    if got != practice_id or got == scored:
        raise SafetyError(f'server returned a session for {got!r}, not {practice_id!r}')
    sess = SafeSession(client, raw, practice_id, allow_submit=allow_submit, max_submits=max_submits)
    sess.verify()
    sess.entry = entry
    log(f'practice session {sess.id} verified for {practice_id}' + (' (answers allowed)' if sess.allow_submit else
                                                                     ' (no answers)'))
    return sess


def open_sandbox(client, practice_id, log=print, specimen=None, seed=None):
    """Unscored sandbox for development (no answers). Uses the practice's specimen when the brief names one."""
    check_practice_id(practice_id)
    if specimen is None:
        try:
            info = client.challenge(practice_id)
            specimen = info.get('specimen') if isinstance(info.get('specimen'), str) else None
        except Exception:                               # noqa: BLE001
            specimen = None
    try:
        raw = client.session(specimen=specimen, seed=seed)
    except Exception as e:                              # noqa: BLE001
        log(f'sandbox with specimen {specimen!r} refused ({e}); opening the default sandbox')
        raw = client.session(seed=seed)
    sess = SafeSession(client, raw, practice_id, sandbox=True)
    sess.verify()
    log(f'sandbox {sess.id} (specimen {specimen!r}, seed {seed})')
    return sess


def client_from_env():
    """Patient client (retries 429/503 with Retry-After) from SEMTWIN_URL / SEMTWIN_KEY. The key is never printed."""
    url, key = os.environ.get('SEMTWIN_URL'), os.environ.get('SEMTWIN_KEY')
    if not url or not key:
        raise SystemExit('SEMTWIN_URL and SEMTWIN_KEY must be set in this environment (the key is never printed).')
    return _H()._patient_client(url, key)


def budget_guard(sess, scope, t_wall0, actions=None, time_s=None, reserve_actions=8, reserve_time=30.0):
    """Raise Stop near the budget. Local counts (writes, wall time) are upper bounds; the server state is read only
    when one of them reaches the limit. Also stops on a touch alarm."""
    used_a, used_t = sess.writes, time.time() - t_wall0
    near = (actions and used_a >= actions - reserve_actions) or (time_s and used_t >= time_s - reserve_time)
    if near:
        try:
            run = dict(sess.state().get('run') or {})
            used_a = run.get('actions_used', used_a) if run.get('actions_used') is not None else used_a
            used_t = run.get('time_used', used_t) if run.get('time_used') is not None else used_t
        except Exception:                               # noqa: BLE001
            pass
        if actions and used_a >= actions - reserve_actions:
            raise Stop(f'action budget nearly used ({used_a}/{actions})')
        if time_s and used_t >= time_s - reserve_time:
            raise Stop(f'time budget nearly used ({used_t:.0f}/{time_s:.0f} s)')
    if getattr(scope, 'alarm', False):
        raise Stop('touch alarm raised: stopping all motion')


# ---- scope -------------------------------------------------------------------------------------------------------------

def Scope(sess, log=print):  # noqa: N802  (factory with a class-like name)
    """hunt_particle_find.Scope over any session-like object: schema clamping, frame-time cache and the fresh-frame
    rules (stage arrival, scan counter +2, stale-row re-fetch, settle). Attributes: cur, ctrl, actions, frames, alarm,
    last_ro; methods set / frame / clip / has / lim / frame_time. ``K`` (hfw * mag) is added from the read-outs."""
    sc = _H().Scope(sess, log)
    try:
        ro = sess.readouts()
        sc.K = float(ro['hfw']) * float(ro['mag'])
        sc.last_ro = ro
    except Exception:                                   # noqa: BLE001
        sc.K = None
    return sc


def field_K(scope, ro=None):
    """hfw * mag [m] (constant on the instrument)."""
    K = getattr(scope, 'K', None)
    if K:
        return K
    ro = ro or scope.s.readouts()
    scope.K = float(ro['hfw']) * float(ro['mag'])
    return scope.K


# ---- geometry ------------------------------------------------------------------------------------------------------

def image_centre(shape=(768, 1024)):
    h, w = shape[:2]
    return (w - 1) / 2.0, (h - 1) / 2.0


def stage_of(ro):
    st = ro['stage']
    return float(st['x']), float(st['y'])


def stage_delta(Jn, pixel, offset_px):
    """Stage change [m] that brings content at ``offset_px`` (from the image centre) to the centre.
    Convention: content shift [px] = Jn @ dStage / pixel (documented mapping: Jn = I, dStage = -offset * pixel)."""
    J = np.eye(2) if Jn is None else np.asarray(Jn, float)
    return -float(pixel) * np.linalg.solve(J, np.asarray(offset_px, float))


def stage_of_pixel(ro, uv, Jn=None, shape=(768, 1024)):
    """Stage position (x, y) [m] that centres the content seen at pixel ``uv`` in the frame with read-outs ``ro``.
    This is the locate answer for a target at ``uv``."""
    cx, cy = image_centre(shape)
    x, y = stage_of(ro)
    d = stage_delta(Jn, ro['pixel'], (float(uv[0]) - cx, float(uv[1]) - cy))
    return x + float(d[0]), y + float(d[1])


def pixel_of_stage(ro, sxy, Jn=None, shape=(768, 1024)):
    """Inverse of stage_of_pixel: where content centred by stage position ``sxy`` appears in this frame."""
    cx, cy = image_centre(shape)
    J = np.eye(2) if Jn is None else np.asarray(Jn, float)
    x, y = stage_of(ro)
    off = -J @ (np.asarray(sxy, float) - np.array([x, y])) / float(ro['pixel'])
    return cx + float(off[0]), cy + float(off[1])


def mag_for(K, size_m, size_px, width_px=1024):
    """Magnification at which ``size_m`` spans ``size_px`` image pixels (hfw = K / mag over ``width_px``)."""
    return float(K) * float(size_px) / (float(size_m) * width_px)


# ---- column setup ----------------------------------------------------------------------------------------------------

def dose_per_px(probe_current, dwell, pixel, step=1):
    """Electron dose per native pixel [C/m^2] (pixel = 1024-grid pixel [m]; step = res step)."""
    return float(probe_current) * float(dwell) / (float(pixel) * step) ** 2


def dwell_for_dose(scope, probe_current, pixel, step=1, dose=SAFE_DOSE):
    """Longest dwell [s] (clipped to the schema) that keeps the dose per native pixel <= ``dose``."""
    if not probe_current or probe_current <= 0:
        return scope.clip('dwell', float(scope.cur.get('dwell') or 1e-6))
    return scope.clip('dwell', dose * (float(pixel) * step) ** 2 / float(probe_current))


def setup_column(scope, sess=None, log=print, align=True, limit_spot=True, min_spot=2.0):
    """Geometry reset + gun / aperture alignment from the panel meters + spot reduction (the recipe that worked).

    1. tilt / rot / srot / stageT / stageR / beam shift -> 0, reduced / tvScan off; focus = stage wd (read after).
    2. proposals.align_column.align_gun then align_aperture (failures are logged, never fatal).
    3. spot -= round(log2(transmission gain)), at least ``min_spot``.
    Returns an info dict (geometry, wd, alignment, spot, probe_current); also sets scope.wd / scope.probe_current.
    """
    sess = sess or scope.s
    info = {}
    base = {k: 0.0 for k in ('tilt', 'rot', 'srot', 'stageT', 'stageR') if scope.has(k)
            and abs(float(scope.cur.get(k) or 0.0)) > 1e-9}
    base.update({k: 0.0 for k in scope.ctrl if k.lower() in SHIFT_KEYS and abs(float(scope.cur.get(k) or 0.0)) > 0})
    for k, v in (('reduced', False), ('tvScan', False)):
        if scope.has(k) and scope.cur.get(k) != v:
            base[k] = v
    if base:
        log(f'  geometry reset: {base}')
        scope.set(**base)
        sess.wait(0.4)
    ro = sess.readouts()
    wd = (ro.get('stage') or {}).get('wd')
    if wd and scope.has('focus'):
        base['focus'] = scope.clip('focus', float(wd))
        scope.set(focus=base['focus'])
        ro = sess.wait(0.2)['readouts']
    scope.wd = (ro.get('stage') or {}).get('wd') or wd or ro.get('focus')
    info['geometry'] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in base.items()}
    info['wd'] = scope.wd
    log(f"  stage tilt {(ro.get('stage') or {}).get('tilt')}, rot {(ro.get('stage') or {}).get('rot')}, "
        f"focus {ro.get('focus')}, wd {scope.wd}")
    al = {}
    if align:
        try:
            AC = _AC()
            al['gun'] = AC.align_gun(scope, log=log)
            al['aperture'] = AC.align_aperture(scope, log=log)
            ro = sess.readouts()
            al['after'] = dict(transmission=AC.transmission(ro), wobble_px=AC.panel_px(ro, 'apMeta'),
                               probe_current=ro.get('probeCurrent'))
            log(f"  column after alignment: {al['after']}")
        except Stop:
            raise
        except Exception as e:                          # noqa: BLE001 - alignment improves, it is not required
            al['error'] = f'{type(e).__name__}: {e}'
            log(f'  WARNING: column alignment failed part-way ({al["error"]}); continuing')
    info['alignment'] = al
    scope.probe_current = ro.get('probeCurrent')
    t0 = (al.get('gun') or {}).get('before')
    t1 = (al.get('after') or {}).get('transmission')
    if limit_spot and scope.has('spot') and isinstance(t0, (int, float)) and t1 and t0 > 0 and t1 > 2 * t0:
        sp0 = float(scope.cur.get('spot') or 6)
        sp = scope.clip('spot', max(min_spot, sp0 - round(math.log2(t1 / t0))))
        if sp != sp0:
            scope.set(spot=sp)
            ro = sess.wait(0.2)['readouts']
            scope.probe_current = ro.get('probeCurrent')
            log(f'  spot {sp0:.0f} -> {sp:.0f} (transmission x{t1 / t0:.0f}): probe current {scope.probe_current}')
        info['spot'] = dict(before=sp0, after=sp)
    info['probe_current'] = scope.probe_current
    field_K(scope, ro)
    return info


def check_exposure(scope, img, log=print, tries=3):
    """Contrast / brightness by hand when the frame clips (after the gun alignment the signal can rise ~20x).
    Returns (img, ro, info); re-acquires after each correction."""
    ro = getattr(scope, 'last_ro', None)
    info = {}
    for i in range(tries + 1):
        hi, lo = float((img >= 65000).mean()), float((img <= 300).mean())
        p1, p99 = np.percentile(img, (1, 99))
        info = dict(sat_hi=hi, sat_lo=lo, p1=float(p1), p99=float(p99), adjustments=i)
        fix = {}

        def span(k):
            a, b = scope.lim(k)
            return (b - a) if None not in (a, b) else 1.0
        if hi > 0.02 and scope.has('contrast'):
            fix['contrast'] = float(scope.cur.get('contrast')) - (0.15 if hi > 0.2 else 0.08) * span('contrast')
            if lo > 0.02 and scope.has('brightness'):
                fix['brightness'] = float(scope.cur.get('brightness')) + 0.08 * span('brightness')
        elif lo > 0.10 and scope.has('brightness'):
            fix['brightness'] = float(scope.cur.get('brightness')) + 0.08 * span('brightness')
        elif p99 - p1 < 0.05 * FULL and hi < 0.002 and scope.has('contrast'):
            fix['contrast'] = float(scope.cur.get('contrast')) + 0.08 * span('contrast')
        if not fix or i == tries:
            break
        log(f'  exposure: {hi:.1%} white, {lo:.1%} black, p1..p99 {p1:.0f}..{p99:.0f} -> {fix}')
        scope.set(**fix)
        img, ro = scope.frame()
    return img, ro, info


# ---- mapping and survey ----------------------------------------------------------------------------------------------

def calibrate_mapping(scope, img0, ro0, log=print, frac=0.06):
    """Pixel -> stage mapping Jn from two known stage moves, validated against the geometric priors
    (proposals.mapping_zoom.calibrate_mapping); falls back to phase correlation, then to identity.
    Returns (Jn, info) with info['method'] / info['verified']; image frames are dropped from info."""
    try:
        MZ = _MZ()
        Jn, info = MZ.calibrate_mapping(scope, img0, ro0, MZ.prior_mapping(ro0, scope.cur), log=log, frac=frac)
    except Exception as e:                              # noqa: BLE001
        log(f'  mapping_zoom calibration failed ({type(e).__name__}: {e}); phase correlation instead')
        Jn, info = _H().calibrate_phase(scope, img0, ro0, frac=max(frac, 0.08), log=log)
        info['verified'] = bool(info.get('ok'))
    info = {k: v for k, v in info.items() if k not in ('frames',)}
    info['alternates'] = [(n, np.asarray(J).tolist()) for n, J in info.get('alternates', [])][:4]
    return np.asarray(Jn, float), info


def plan_grid(scope, pixel, Jn=None, max_frames=16):
    """Stage positions covering the stage range at ``pixel`` (hunt_particle_find.plan_grid_v2: 10 % overlap)."""
    return _H().plan_grid_v2(scope, pixel, np.eye(2) if Jn is None else Jn, max_frames)


def survey_scan_kw(scope, n_frames, t_max=24.0, dose_target=3.9):
    """Slow-scan settings for a low-mag survey (dose decides detection): proposals.scan_detect.survey_scan_settings."""
    SD = _SD()
    scan = SD.scan_controls({'controls': list(scope.ctrl.values())})
    s = SD.survey_scan_settings(scan, n_frames=n_frames, t_max=t_max, dose_target=dose_target)
    return {k: v for k, v in s.items() if not k.startswith('_')}


def survey(scope, mag, frames_spec, detector_fn=None, log=print, scan_kw=None, Jn=None, keep_images=True,
           extra_kw=None):
    """Survey frames at ``mag`` over a list of stage positions.

    Args:
        frames_spec: list of (x, y) stage positions, or an int = max frames of a grid over the whole stage range.
        detector_fn: optional f(img, ro) -> list of dicts with at least 'u', 'v' [1024-grid px]; each detection gets
            'sx', 'sy' (stage position that centres it, via ``Jn``) and 'frame' (index).
        scan_kw: scan controls for the survey (default: ``survey_scan_kw``); ``extra_kw``: merged into the first set.
    Returns:
        dict(frames=[dict(stage, img|None, ro, detections)], detections=[...], positions, scan_kw, mag, pixel).
    """
    K = field_K(scope)
    mag = scope.clip('mag', float(mag))
    pixel = K / mag / 1024
    positions = list(frames_spec) if not isinstance(frames_spec, (int, np.integer)) else \
        plan_grid(scope, pixel, Jn, int(frames_spec))
    if scan_kw is None:
        scan_kw = survey_scan_kw(scope, n_frames=len(positions) + 3)
    log(f'survey: {len(positions)} frame(s) at {mag:.0f}x (pixel {pixel * 1e6:.2f} um), scan {scan_kw}')
    out = dict(frames=[], detections=[], positions=[tuple(map(float, p)) for p in positions], scan_kw=scan_kw,
               mag=mag, pixel=pixel)
    for i, (x, y) in enumerate(positions):
        kw = dict(stageX=float(x), stageY=float(y))
        if i == 0:
            kw.update(mag=mag, **({'reduced': False} if scope.has('reduced') else {}), **scan_kw, **(extra_kw or {}))
        scope.set(**kw)
        img, ro = scope.frame()
        dets = []
        if detector_fn is not None:
            dets = list(detector_fn(img, ro) or [])
            for d in dets:
                d['sx'], d['sy'] = stage_of_pixel(ro, (d['u'], d['v']), Jn, img.shape)
                d['frame'] = i
        out['frames'].append(dict(stage=stage_of(ro), img=img if keep_images else None, ro=ro, detections=dets))
        out['detections'].extend(dets)
        log(f'  survey {i + 1}/{len(positions)} at ({x * 1e6:.0f}, {y * 1e6:.0f}) um: {len(dets)} detection(s)')
        if getattr(scope, 'alarm', False):
            raise Stop('touch alarm during the survey')
    return out


# ---- zoom ladder -------------------------------------------------------------------------------------------------------

def goto_and_zoom(scope, target_stage_xy, target_size_m, final_px, detect_fn, log=print, Jn=None, max_ratio=2.5,
                  tol_px=3.0, max_centre=2, scan_fn=None, refocus_fn=None, refocus_ratio=4.0, replan=True,
                  min_size_px=4.0):
    """Move to a target and zoom in geometric steps <= ``max_ratio``, re-detecting it at every step.

    Each step is ONE set (stage move to the current target estimate + new mag + optional ``scan_fn(mag)`` controls),
    one fresh frame, then ``detect_fn(img, ro, prior_uv) -> (u, v, size_px) | None`` with ``prior_uv`` the predicted
    pixel position. A detection updates the stage estimate (stage_of_pixel). A loss steps back to the previous mag
    once; a second loss ends the ladder. At the final mag up to ``max_centre`` centring moves bring the target within
    ``tol_px`` of the centre; the residual after each move is a live check of the mapping (logged).
    ``replan``: the final mag follows the measured size (size_px >= ``min_size_px``) so it spans ``final_px``.
    ``refocus_fn(scope, img, ro, (u, v, size_px))`` is called after a detection once the mag grew ``refocus_ratio``x.

    Returns dict(found, img, ro, uv, size_px, target (stage x, y), mag, trace, residuals).
    """
    K = field_K(scope)
    lo_m, hi_m = scope.lim('mag')
    target = np.asarray(target_stage_xy, float)
    size_m = float(target_size_m)

    def m_final():
        m = mag_for(K, size_m, final_px)
        return float(min(hi_m, m)) if hi_m else m

    m_now = float(scope.cur.get('mag') or K / 1e-3)
    m_focus = m_now
    trace, residuals = [], []
    img = ro = det = None
    prev_m = None
    lost_once = False
    mf = m_final()
    m_next = m_now if m_now >= mf * 0.95 else min(mf, m_now * max_ratio)
    first = True
    while True:
        kw = dict(stageX=float(target[0]), stageY=float(target[1]), mag=scope.clip('mag', m_next))
        if scan_fn is not None:
            kw.update({k: v for k, v in (scan_fn(m_next) or {}).items() if not str(k).startswith('_')})
        scope.set(**kw)
        img, ro = scope.frame()
        prior = pixel_of_stage(ro, target, Jn, img.shape)
        det = detect_fn(img, ro, prior)
        rec = dict(mag=float(ro['mag']), prior_uv=[round(prior[0], 1), round(prior[1], 1)], found=det is not None)
        if det is None:
            trace.append(rec)
            if prev_m is not None and not lost_once:
                lost_once = True
                log(f'  zoom: target lost at {ro["mag"]:.0f}x; stepping back to {prev_m:.0f}x')
                m_next = prev_m
                continue
            log(f'  zoom: target lost at {ro["mag"]:.0f}x')
            return dict(found=False, img=img, ro=ro, uv=None, size_px=None, target=tuple(target), mag=float(ro['mag']),
                        trace=trace, residuals=residuals)
        u, v, size_px = float(det[0]), float(det[1]), float(det[2]) if len(det) > 2 and det[2] else None
        target = np.asarray(stage_of_pixel(ro, (u, v), Jn, img.shape))
        cx, cy = image_centre(img.shape)
        off = math.hypot(u - cx, v - cy)
        rec.update(uv=[round(u, 1), round(v, 1)], size_px=size_px, offset_px=round(off, 1),
                   err_vs_prior_px=round(math.hypot(u - prior[0], v - prior[1]), 1))
        trace.append(rec)
        if not first:
            residuals.append(rec['err_vs_prior_px'])
        first = False
        log(f'  zoom {ro["mag"]:.0f}x: target at ({u:.0f},{v:.0f}) px, off-centre {off:.1f} px, '
            f'vs predicted {rec["err_vs_prior_px"]:.1f} px' + (f', size {size_px:.1f} px' if size_px else ''))
        if replan and size_px and size_px >= min_size_px:
            size_m = size_px * float(ro['pixel'])
            mf = m_final()
        m_cur = float(ro['mag'])
        if refocus_fn is not None and m_cur / m_focus >= refocus_ratio:
            r = refocus_fn(scope, img, ro, (u, v, size_px))
            m_focus = m_cur
            if r is not None:
                img, ro = r[0], r[1]
        if m_cur >= mf * 0.95:
            break
        prev_m = m_cur
        lost_once = False
        m_next = min(mf, m_cur * max_ratio)
    n = 0
    while off > tol_px and n < max_centre:
        n += 1
        scope.set(stageX=float(target[0]), stageY=float(target[1]))
        img, ro = scope.frame()
        prior = pixel_of_stage(ro, target, Jn, img.shape)
        det2 = detect_fn(img, ro, prior)
        if det2 is None:
            log('  centring: target lost after the centring move')
            break
        u, v = float(det2[0]), float(det2[1])
        size_px = float(det2[2]) if len(det2) > 2 and det2[2] else size_px
        cx, cy = image_centre(img.shape)
        off_new = math.hypot(u - cx, v - cy)
        residuals.append(round(off_new, 1))
        log(f'  centring move {n}: off-centre {off:.1f} -> {off_new:.1f} px'
            + ('  (WARNING: did not shrink: mapping suspect)' if off_new > 0.7 * off and off > 2 * tol_px else ''))
        off = off_new
        target = np.asarray(stage_of_pixel(ro, (u, v), Jn, img.shape))
        trace.append(dict(mag=float(ro['mag']), centring=n, uv=[round(u, 1), round(v, 1)], offset_px=round(off, 1)))
    return dict(found=True, img=img, ro=ro, uv=(u, v), size_px=size_px, target=(float(target[0]), float(target[1])),
                mag=float(ro['mag']), trace=trace, residuals=residuals)


# ---- focus metrics -----------------------------------------------------------------------------------------------------

def _crop(img, roi, step=1):
    a = np.asarray(img, np.float64)
    if roi is not None:
        x0, y0, x1, y1 = [int(round(t)) for t in roi]
        h, w = a.shape
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        a = a[y0:y1, x0:x1]
    st = max(1, int(step))
    if st > 1:
        a = a[(st - 1) // 2::st, (st - 1) // 2::st]
    return a


def gradient_energy(img, roi=None, step=1, smooth=1):
    """Tenengrad-like sharpness: mean squared gradient of a lightly smoothed crop, normalised by mean^2 (contrast /
    brightness changes do not move it). ``step``: native res step (sample the native grid); ``roi`` (x0,y0,x1,y1)."""
    a = _crop(img, roi, step)
    if a.size < 16:
        return None
    if smooth:
        a = _H().box_blur(a, int(smooth))
    gx = np.diff(a, axis=1)[:-1, :]
    gy = np.diff(a, axis=0)[:, :-1]
    return float(np.mean(gx * gx + gy * gy) / (np.mean(a) ** 2 + 1e-9))


def hf_energy(img, roi=None, step=1, r_lo=1, r_hi=4):
    """Band-pass energy (box blur r_lo minus box blur r_hi) / mean^2: less noise-dominated than raw gradients."""
    a = _crop(img, roi, step)
    if a.size < 16:
        return None
    H = _H()
    band = H.box_blur(a, r_lo) - H.box_blur(a, r_hi)
    return float(np.mean(band * band) / (np.mean(a) ** 2 + 1e-9))


def edge_ratio_metric(uv, diam_px, polarity='bright', step=1):
    """Metric fn (img, ro) -> particle edge ratio (proposals.focus_edge.edge_ratio; ~0.8-0.9 in focus) or None.
    Note: on its own this did NOT predict the server's sharpness verdict live; use it as a cross-check."""
    FE = _FE()

    def m(img, ro=None):
        r = FE.edge_ratio(img, uv, diam_px, step=step, polarity=polarity)
        return None if r is None else float(r['ratio'])
    return m


def make_metric(kind='gradient', roi=None, step=1, **kw):
    """Metric fn (img, ro) -> float (higher = sharper): kind 'gradient' | 'hf'."""
    f = {'gradient': gradient_energy, 'hf': hf_energy}[kind]
    return lambda img, ro=None: f(img, roi=roi, step=step, **kw)


def depth_step(pixel, alpha=5e-3, blur_px=1.0):
    """Focus change [m] that blurs by ~``blur_px`` pixels for a beam half-angle ``alpha`` [rad]: a generic
    depth-of-field step (NOT a column-specific prior). At 0.25 um/px and 5 mrad: 50 um."""
    return float(blur_px) * float(pixel) / float(alpha)


# ---- bracket fits --------------------------------------------------------------------------------------------------

def fit_parabola(xs, ys, weights=None, robust=True, n_iter=4):
    """Least-squares y = a + b x + c x^2 (x centred / scaled internally), optionally robust (IRLS, Tukey bisquare on
    MAD-scaled residuals). Returns dict(ok, vertex, c, a, b, r2, weights) - ok means a maximum (c < 0)."""
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    n = len(x)
    if n < 3 or len(set(np.round(x, 15))) < 3:
        return dict(ok=False, reason='fewer than 3 distinct points')
    xc, sc = float(x.mean()), float(np.ptp(x)) or 1.0
    u = (x - xc) / sc
    A = np.column_stack([np.ones(n), u, u * u])
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    rw = np.ones(n)
    sol = None
    for it in range(n_iter if robust else 1):
        ww = np.sqrt(w * rw)
        sol = np.linalg.lstsq(A * ww[:, None], y * ww, rcond=None)[0]
        res = y - A @ sol
        if not robust or n <= 4:
            break
        s = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-12 * (abs(y).max() + 1e-30)
        t = res / (4.685 * s)
        rw = np.where(np.abs(t) < 1, (1 - t * t) ** 2, 0.0)
        if rw.sum() < 3:
            rw = np.ones(n)
            break
    a, b, c = (float(v) for v in sol)
    ss_res = float(np.sum(w * rw * (y - A @ sol) ** 2))
    ss_tot = float(np.sum(w * rw * (y - np.average(y, weights=w * rw + 1e-12)) ** 2)) + 1e-30
    out = dict(a=a, b=b / sc, c=c / sc ** 2, r2=1 - ss_res / ss_tot, weights=rw.tolist(), ok=False)
    if c < 0:
        out.update(ok=True, vertex=xc - b / (2 * c) * sc, peak=a - b * b / (4 * c))
    else:
        out['reason'] = 'no maximum (curvature >= 0)'
    return out


def analyse_curve(xs, ys, n_fit=5, flat_frac=0.03, noise=None):
    """Peak of a bracket curve (metric vs control, higher = better).

    Fits a robust parabola to the ``n_fit`` points nearest the (3-point smoothed) maximum. Status:
      'fit'    vertex inside the fitted window (+ half a step): use it;
      'edge'   the maximum is the first / last point: extend the bracket that way ('direction' = -1 / +1);
      'flat'   max - min below ``flat_frac`` of the max (or < 3 noise): widen the step;
      'argmax' interior maximum but the fit failed or its vertex fell outside: use the best sample.
    Returns dict(best, status, direction, fit, window).
    """
    o = np.argsort(xs)
    x = np.asarray(xs, float)[o]
    y = np.asarray(ys, float)[o]
    n = len(x)
    if n == 0:
        return dict(best=None, status='empty', direction=0, fit=None)
    ys_s = y.copy()
    if n >= 3:
        ys_s[1:-1] = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4
    i = int(np.argmax(ys_s))
    rng = float(y.max() - y.min())
    tol = max(flat_frac * abs(float(y.max())), 3.0 * noise if noise else 0.0)
    if rng < tol:
        return dict(best=float(x[i]), status='flat', direction=0, fit=None, range=rng)
    if i == 0 or i == n - 1:
        j = int(np.argmax(y))
        if j == i or j in (0, n - 1):
            return dict(best=float(x[i]), status='edge', direction=-1 if i == 0 else 1, fit=None)
        i = j
    k = min(n, max(3, n_fit))
    lo = int(min(max(0, i - k // 2), n - k))
    win = slice(lo, lo + k)
    fit = fit_parabola(x[win], y[win])
    step = float(np.median(np.diff(x))) if n > 1 else 0.0
    if fit.get('ok') and x[win][0] - 0.5 * step <= fit['vertex'] <= x[win][-1] + 0.5 * step:
        return dict(best=float(fit['vertex']), status='fit', direction=0, fit=fit, window=[float(x[lo]),
                                                                                          float(x[lo + k - 1])])
    return dict(best=float(x[i]), status='argmax', direction=0, fit=fit, window=[float(x[lo]), float(x[lo + k - 1])])


def control_bracket(scope, key, metric_fn, centre, step, n_each_side=3, n_avg=2, max_extend=2, max_widen=2,
                    first_kw=None, after_kw=None, log=print, label=None, n_fit=5, max_frames=None):
    """Symmetric bracket of one control (focus, stigX, stigY, ...): ``centre + k*step``, k = -n..n, swept in ascending
    order; each point is the mean of ``n_avg`` fresh-frame metric values. Then ``analyse_curve``: an 'edge' result
    extends the bracket that way (``max_extend`` times), 'flat' triples the step (``max_widen`` times). The control is
    left at the best value (``after_kw`` merged into that set). ``first_kw`` is merged into the first set (e.g.
    reduced-area scan). Returns dict(key, best, status, curve[{x, mean, sd, n, values}], fit, step, frames, writes).
    """
    label = label or key
    samples = {}
    frames0, writes0 = scope.frames, getattr(scope.s, 'writes', 0)
    first = dict(first_kw or {})
    status = None
    ext = wid = 0
    res = None
    while True:
        xs = [scope.clip(key, centre + k * step) for k in range(-n_each_side, n_each_side + 1)]
        for x in sorted(set(xs)):
            if any(abs(x - q) < 1e-9 * max(1.0, abs(x)) + 1e-15 for q in samples):
                continue
            if max_frames and scope.frames - frames0 >= max_frames:
                break
            scope.set(**{key: float(x)}, **first)
            first = {}
            vals = []
            for _ in range(max(1, n_avg)):
                img, ro = scope.frame()
                m = metric_fn(img, ro)
                if m is not None and np.isfinite(m):
                    vals.append(float(m))
            samples[float(x)] = vals
            if getattr(scope, 'alarm', False):
                break
        pts = [(x, float(np.mean(v))) for x, v in samples.items() if v]
        if len(pts) < 3:
            status = 'too few valid points'
            res = dict(best=float(centre), status=status, direction=0, fit=None)
            break
        noise = float(np.median([np.std(v) / math.sqrt(len(v)) for v in samples.values() if len(v) > 1] or [0.0]))
        res = analyse_curve([p[0] for p in pts], [p[1] for p in pts], n_fit=n_fit, noise=noise)
        status = res['status']
        if max_frames and scope.frames - frames0 >= max_frames:
            break
        if status == 'edge' and ext < max_extend:
            ext += 1
            centre = res['best'] + res['direction'] * step * n_each_side
            log(f'  {label} bracket: peak at the edge -> extending to centre {centre:.6g}')
            continue
        if status == 'flat' and wid < max_widen:
            wid += 1
            step *= 3.0
            log(f'  {label} bracket: flat curve -> step x3 = {step:.3g}')
            continue
        break
    xs_m = [x for x, v in samples.items() if v]
    best = float(res['best']) if res.get('best') is not None else float(centre)
    if xs_m:
        best = float(min(max(best, min(xs_m)), max(xs_m)))
    best = scope.clip(key, best)
    scope.set(**{key: best}, **(after_kw or {}))
    curve = [dict(x=x, mean=(float(np.mean(v)) if v else None), sd=(float(np.std(v)) if len(v) > 1 else None),
                  n=len(v), values=v) for x, v in sorted(samples.items())]
    fit = res.get('fit')
    if fit:
        fit = {k: v for k, v in fit.items() if k != 'weights'}
    log(f'  {label} bracket: {len(curve)} points x {n_avg} frames, best {best:.6g} ({status}); curve '
        + ' '.join(f"{c['x']:.6g}:{c['mean']:.4g}" for c in curve if c['mean'] is not None))
    return dict(key=key, best=best, status=status, curve=curve, fit=fit, step=step, frames=scope.frames - frames0,
                writes=getattr(scope.s, 'writes', 0) - writes0)


def focus_bracket(scope, metric_fn, centre=None, step=None, n_each_side=3, n_avg=2, log=print, alpha=5e-3, **kw):
    """Through-focus bracket: ``centre`` (default: current focus) +- ``n_each_side`` steps of ``step`` (default: one
    depth-of-field step at the current pixel, ``depth_step``), robust parabola vertex. No column-specific prior."""
    if centre is None:
        centre = float(scope.cur.get('focus'))
    if step is None:
        ro = getattr(scope, 'last_ro', None) or scope.s.readouts()
        step = depth_step(ro['pixel'], alpha)
    return control_bracket(scope, 'focus', metric_fn, float(centre), float(step), n_each_side=n_each_side,
                           n_avg=n_avg, log=log, label='focus', **kw)


def stig_bracket(scope, metric_fn, step=0.05, n_each_side=2, n_avg=2, axes=('stigX', 'stigY'), rounds=1,
                 refocus_step=None, log=print, **kw):
    """Stigmator: the same symmetric bracket on each axis in turn (``rounds`` passes). With ``refocus_step`` a short
    focus bracket (+-2 steps) follows each pass (correcting astigmatism moves the best focus).
    Returns dict(before, after, passes=[bracket results])."""
    before = {k: scope.cur.get(k) for k in axes if scope.has(k)}
    passes = []
    for r in range(rounds):
        s = step / (2.0 ** r)
        for ax in axes:
            if not scope.has(ax):
                continue
            passes.append(control_bracket(scope, ax, metric_fn, float(scope.cur.get(ax) or 0.0), s,
                                          n_each_side=n_each_side, n_avg=n_avg, log=log, label=ax, **kw))
        if refocus_step:
            passes.append(focus_bracket(scope, metric_fn, step=refocus_step, n_each_side=2, n_avg=n_avg, log=log))
    after = {k: scope.cur.get(k) for k in axes if scope.has(k)}
    return dict(before=before, after=after, passes=passes)


# ---- finish ------------------------------------------------------------------------------------------------------------

class _PhotoShim:
    """Minimal stand-in for hunt_particle_find.Solver so its proven ``photo`` method can be reused unchanged."""

    def __init__(self, sess, log):
        self.sess, self.log = sess, log
        self.warnings = []

    def warn(self, msg):
        self.warnings.append(msg)
        self.log('  WARNING: ' + msg)


def photo(scope, sess=None, log=print, max_wait=40.0, resume=False):
    """Built-in 'photo' action (slow high-quality frame): press, wait until the capture finished (scan counter /
    capture / frozen flags), return (img, readouts) or None (not offered / not confirmed). Reuses
    hunt_particle_find.Solver.photo. ``resume``: afterwards press a 'resume'/'live'/'unfreeze' action if the schema
    offers one (unverified live; off by default - submit right after the photo instead)."""
    sess = sess or scope.s
    r = _H().Solver.photo(_PhotoShim(sess, log), scope, max_wait=max_wait)
    if resume:
        for name in ('resume', 'live', 'unfreeze', 'run'):
            if name in (getattr(scope, 'actions', None) or ()):
                try:
                    sess.act(name)
                    log(f'  photo: pressed {name!r} to resume live scanning')
                except Exception as e:                  # noqa: BLE001
                    log(f'  photo: resume action {name!r} failed: {e}')
                break
    return r


def final_lock(scope, uv_fn, log=print, Jn=None, n_measure=2, tol_px=1.5, max_moves=1):
    """Final lock: measure the target on a fresh frame, ONE stage move to centre it when it is more than ``tol_px``
    off (``max_moves`` moves at most), re-measure on ``n_measure`` fresh frames and average the implied answers.

    ``uv_fn(img, ro) -> (u, v[, ...]) | None``. Returns dict(x, y, answers, spread_m, moved, uv, img, ro) or None
    when the target is not found on the first frame."""
    img, ro = scope.frame()
    r = uv_fn(img, ro)
    if r is None:
        log('  final lock: target not found')
        return None
    uv = (float(r[0]), float(r[1]))
    cx, cy = image_centre(img.shape)
    moved = 0
    ans = stage_of_pixel(ro, uv, Jn, img.shape)
    while math.hypot(uv[0] - cx, uv[1] - cy) > tol_px and moved < max_moves:
        moved += 1
        scope.set(stageX=float(ans[0]), stageY=float(ans[1]))
        img, ro = scope.frame()
        r = uv_fn(img, ro)
        if r is None:
            log('  final lock: target lost after the centring move; keeping the pre-move answer')
            return dict(x=ans[0], y=ans[1], answers=[ans], spread_m=None, moved=moved, uv=None, img=img, ro=ro)
        uv = (float(r[0]), float(r[1]))
        ans = stage_of_pixel(ro, uv, Jn, img.shape)
    answers, uvs = [ans], [uv]
    for _ in range(max(0, n_measure - 1)):
        img, ro = scope.frame()
        r = uv_fn(img, ro)
        if r is not None:
            uvs.append((float(r[0]), float(r[1])))
            answers.append(stage_of_pixel(ro, uvs[-1], Jn, img.shape))
    A = np.array(answers)
    x, y = (float(v) for v in A.mean(axis=0))
    spread = float(np.max(np.hypot(A[:, 0] - x, A[:, 1] - y))) if len(A) > 1 else None
    log(f'  final lock: answer ({x * 1e6:.3f}, {y * 1e6:.3f}) um from {len(A)} frame(s), moved {moved}x, last offset '
        f'{math.hypot(uvs[-1][0] - cx, uvs[-1][1] - cy):.1f} px'
        + (f', spread {spread * 1e9:.0f} nm' if spread is not None else ''))
    return dict(x=x, y=y, answers=[tuple(map(float, a)) for a in answers], spread_m=spread, moved=moved,
                uv=uvs[-1], img=img, ro=ro)


# ---- logging ---------------------------------------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 64 else f'<array {o.shape}>'
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


class RunLog:
    """Console + file log in ``hunt_runs/<task>/`` (one folder per task, overwritten each run, small):
    ``log.txt``, ``summary.json`` (``self.summary`` dict, saved by ``save``) and PNGs via ``image``.
    Never pass the key or any credential to it."""

    def __init__(self, task, root=None, echo=print):
        self.dir = os.path.join(root or os.path.join(ROOT, 'hunt_runs'), task)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, 'log.txt')
        self.echo = echo
        self.t0 = time.time()
        self.summary = dict(task=task, started=_dt.datetime.now().isoformat(timespec='seconds'), phases=[],
                            warnings=[])
        with open(self.path, 'w', encoding='utf-8') as fh:
            fh.write(f'# {task} run started {self.summary["started"]}\n')

    def __call__(self, msg='', *a, **k):
        msg = str(msg)
        if self.echo:
            self.echo(msg)
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    def warn(self, msg):
        self.summary['warnings'].append(msg)
        self('  WARNING: ' + msg)

    def phase(self, name, sess=None, scope=None):
        rec = dict(name=name, wall=round(time.time() - self.t0, 1), writes=getattr(sess, 'writes', None),
                   frames=getattr(scope, 'frames', None))
        self.summary['phases'].append(rec)
        self(f"[{name}] writes {rec['writes']}, frames {rec['frames']}, wall {rec['wall']:.1f} s")
        return rec

    def save(self, **extra):
        self.summary.update(extra)
        self.summary['wall_s'] = round(time.time() - self.t0, 1)
        p = os.path.join(self.dir, 'summary.json')
        with open(p, 'w', encoding='utf-8') as fh:
            json.dump(self.summary, fh, indent=1, default=_json_default)
        return p

    def image(self, name, img, marks=(), caption=None, max_side=1024):
        """8-bit PNG (1-99 % stretch) with optional marks [(u, v, radius_px)] drawn as circles. Returns the path or
        None when PIL is missing."""
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return None
        a = np.asarray(img, np.float64)
        lo, hi = np.percentile(a, (1, 99))
        g = np.clip((a - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
        im = Image.fromarray(g).convert('RGB')
        d = ImageDraw.Draw(im)
        for m in marks or ():
            u, v = float(m[0]), float(m[1])
            r = float(m[2]) if len(m) > 2 else 10.0
            d.ellipse([u - r, v - r, u + r, v + r], outline=(255, 0, 0), width=2)
            d.line([u - 4, v, u + 4, v], fill=(0, 255, 0))
            d.line([u, v - 4, u, v + 4], fill=(0, 255, 0))
        if caption:
            d.text((6, 6), caption, fill=(255, 255, 0))
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((int(im.size[0] * s), int(im.size[1] * s)))
        p = os.path.join(self.dir, f'{name}.png')
        im.save(p)
        return p
