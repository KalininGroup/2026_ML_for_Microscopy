"""Photo-based FINISH after focus_edge: decide between a few candidate settings on high-SNR 'photo' frames.

Why: focus_edge's 3-point line searches run on live frames (edge ratio +-0.1 per frame, 2-frame means), so noise can
walk the stigmator far off (live: stigX -0.022 -> -0.381 -> -0.286, rejected 'target not sharp'). A photo
(sess.act('photo'), ~3.5 s) is ~3x less noisy. finish() takes one photo per candidate, scores it by the directional
edge blur^2 (trace of the blur covariance: sees focus AND astigmatism; the area ratio alone is flat inside the line
foci) and leaves the scope on the best one. A candidate other than the incumbent (the first) must be CLEARLY better
(blur^2 < margin x incumbent's) -- 'only accept a move if clearly better'.

    finish(scope, sess, uv, diam_px, polarity, candidates, log, ...) -> dict(best=dict(focus, stigX, stigY),
                                                                      table=[...], actions, photos, ...)
    default_candidates(fe_result_settings, start_settings, df=25e-6)    -> list of dicts
    StigLimitScope(scope, centre, half=0.15)    -> wrapper for focus_edge that clips stig moves to centre +- half

Actions: 1 photo per candidate + 1 set per candidate that differs from the current setting + 1 final set (only if the
best is not the last one measured) + 1 resume at the end (scan frozen after a photo). 4 candidates -> <= 9.
Offline test: proposals/test_focus_finish.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from proposals import focus_edge as FE  # noqa: E402

KEYS = ('focus', 'stigX', 'stigY')


def _step(scope, img):
    """image() is 1024 wide with step x step block repeats of the scan grid."""
    try:
        r = str(scope.cur.get('res', '1024x768'))
        st = max(1, int(round(1024 / int(r.lower().split('x')[0]))))
    except (ValueError, ZeroDivisionError, AttributeError):
        st = 1
    return st if np.shape(img)[1] >= 1024 else 1


def take_photo(sess, scope=None, max_wait=40.0, last=None, log=print):
    """Press 'photo', wait until the capture has finished (same logic as Solver.photo), return (img, readouts)
    or None. Counts 1 action (the act)."""
    before = sess.readouts()
    f0 = (before.get('scan') or {}).get('frame')
    ft = float(before.get('frameTime') or 1.0)
    sess.act('photo')
    active, waited, r = False, 0.0, before
    while waited < max_wait:
        w = max(0.35, min(2.0, 0.5 * ft))
        r = (sess.wait(w) or {}).get('readouts') or sess.readouts()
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
        log('  finish: photo capture not confirmed')
        return None
    img = np.asarray(sess.image(), np.float64).copy()
    if last is not None and img.shape == np.shape(last) and np.array_equal(img, last):
        log('  finish: photo image unchanged')
        return None
    return img, r


def default_candidates(fe, start, df=25e-6, mid=True, focus_pm=True):
    """fe/start: dict(focus, stigX, stigY). Incumbent first (the focus_edge result, no set needed), then the start
    stig at the same focus, the half-way stig, then focus +-df at the fe stig (in that order: the stig candidates
    guard against the noise walk seen live)."""
    fe = {k: float(fe[k]) for k in KEYS}
    c = [dict(fe, tag='fe')]
    ds = math.hypot(fe['stigX'] - start['stigX'], fe['stigY'] - start['stigY'])
    if ds > 0.02:
        c.append(dict(fe, stigX=float(start['stigX']), stigY=float(start['stigY']), tag='stig0'))
        if mid and ds > 0.06:
            c.append(dict(fe, stigX=0.5 * (fe['stigX'] + start['stigX']), stigY=0.5 * (fe['stigY'] + start['stigY']),
                          tag='stigmid'))
    if focus_pm:
        c.append(dict(fe, focus=fe['focus'] + df, tag=f'f+{df * 1e6:.0f}'))
        c.append(dict(fe, focus=fe['focus'] - df, tag=f'f-{df * 1e6:.0f}'))
    return c


def finish(scope, sess, uv, diam_px, polarity='bright', candidates=None, log=print, margin=0.85, max_actions=10,
           photo_fn=None, resume_end=True, resume_each=False):
    """One photo per candidate (incumbent = candidates[0], normally the current setting), score = directional edge
    blur^2 on the photo, pick the best (a non-incumbent only if blur^2 < margin x incumbent's), set it.
    ``photo_fn()`` -> (img, ro) or None overrides the sess-based photo (tests). Returns dict(best, table, ...)."""
    n_act = [0]
    st = {'uv': (float(uv[0]), float(uv[1]))}
    d = float(diam_px)
    last_img = [None]
    frozen = [False]

    def cur(k):
        return float(scope.cur.get(k) or 0.0)

    def setc(**kv):
        kv = {k: scope.clip(k, v) for k, v in kv.items()}
        kv = {k: v for k, v in kv.items() if abs(cur(k) - v) > 1e-12}
        if not kv:
            return
        if frozen[0] and resume_each and 'resume' in (getattr(scope, 'actions', None) or ()):
            sess.act('resume')
            n_act[0] += 1
            frozen[0] = False
        scope.set(**kv)
        n_act[0] += 1

    def photo():
        if photo_fn is not None:
            ph = photo_fn()
        else:
            ph = take_photo(sess, scope, last=last_img[0], log=log)
            if ph is None and frozen[0] and 'resume' in (getattr(scope, 'actions', None) or ()):
                sess.act('resume')            # a photo from a frozen scan was not confirmed: resume, try once more
                n_act[0] += 1
                ph = take_photo(sess, scope, last=last_img[0], log=log)
        n_act[0] += 1
        frozen[0] = True
        if ph is not None:
            last_img[0] = ph[0]
        return ph

    def score(img):
        e = FE.edge_ratio(img, st['uv'], d, _step(scope, img), polarity)
        if e is None or not 0.6 < e['diam_px'] / max(d, 1) < 1.6:
            return None
        st['uv'] = (e['u'], e['v'])
        return e

    if not candidates:
        candidates = [dict({k: cur(k) for k in KEYS}, tag='cur')]
    table = []
    for i, c in enumerate(candidates):
        need = sum(abs(cur(k) - scope.clip(k, float(c[k]))) > 1e-12 for k in KEYS if k in c) > 0
        # keep 1 action for the final set (+1 resume)
        if n_act[0] + need + 1 + 1 + resume_end > max_actions and i > 0:
            log(f"  finish: budget, skipping {c.get('tag')}")
            break
        setc(**{k: float(c[k]) for k in KEYS if k in c})
        ph = photo()
        e = score(ph[0]) if ph is not None else None
        row = dict(tag=c.get('tag', str(i)), **{k: cur(k) for k in KEYS},
                   b2=(e['blur'] ** 2 if e else None), ratio=(e['ratio'] if e else None))
        table.append(row)
        bs = '-' if e is None else '%.2f' % e['blur']
        rs = '-' if e is None else '%.3f' % e['ratio']
        log(f"  finish {row['tag']:>8s}: focus {row['focus'] * 1e3:.4f} mm stig ({row['stigX']:+.3f},"
            f"{row['stigY']:+.3f}) blur {bs} px ratio {rs}")
    inc = table[0] if table else None
    best = inc
    if inc is not None and inc['b2'] is not None:
        for r in table[1:]:
            if r['b2'] is not None and r['b2'] < margin * inc['b2'] and r['b2'] < best['b2']:
                best = r
    elif inc is not None:                      # incumbent not measurable: best measurable one
        ok = [r for r in table if r['b2'] is not None]
        if ok:
            best = min(ok, key=lambda r: r['b2'])
    if best is not None:
        setc(**{k: best[k] for k in KEYS})
    if resume_end and frozen[0] and 'resume' in (getattr(scope, 'actions', None) or ()):
        sess.act('resume')
        n_act[0] += 1
        frozen[0] = False
    try:                                          # hunt Scope: the next frame() re-reads the scan counter
        scope.dirty = scope.slow_dirty = True
    except Exception:                             # noqa: BLE001
        pass
    log(f"  finish: chose {best['tag'] if best else '-'} ({n_act[0]} actions, {len(table)} photos)")
    return dict(best=({k: best[k] for k in KEYS} if best else None), chosen=(best or {}).get('tag'), table=table,
                actions=n_act[0], photos=len(table), uv=st['uv'],
                best_q=(best or {}).get('ratio'), frozen=frozen[0])


class StigLimitScope:
    """Wrap a scope for focus_edge: clip() keeps stigX/stigY within centre +- half (limits the noise walk).
    Everything else passes through."""

    def __init__(self, scope, centre, half=0.15):
        self._s, self._c, self._h = scope, dict(centre), float(half)

    def __getattr__(self, k):
        return getattr(self._s, k)

    def clip(self, k, v):
        v = self._s.clip(k, v)
        if k in ('stigX', 'stigY') and k in self._c:
            v = float(min(max(v, self._c[k] - self._h), self._c[k] + self._h))
        return v
