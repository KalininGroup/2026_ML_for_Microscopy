"""Manual gun + aperture alignment from read-outs only (no images, no automatic procedures).

Why: the live practice run showed gunTransmission 0.041 ("Transmitted beam current 4 %"), probe current 0.7 pA,
15 e-/px -> every zoom frame is shot noise. And apMeta "Wobble image swing ~ 12 px": a misaligned aperture
makes the image walk when the focus changes (the particle coordinates moved after focusing).

    align_gun(scope, log)       -> dict   (~12-24 actions)
    align_aperture(scope, log)  -> dict   (~10 actions, +10 if the stigmator centre is > 1 px off)

Call both right after the start read-outs, before the survey: focus, brightness and contrast all depend on them.
After align_gun the probe current is up to ~20x larger, so the detector image gets brighter: check the next
survey frame and lower ``contrast``/``brightness`` if more than ~1 % of the pixels sit at the top value
(see ``saturation_hint``).

Only ``scope.set`` counts as an action; ``scope.s.wait`` and ``scope.s.readouts`` are free.
"""
import math
import re

import numpy as np

WAIT = 0.1          # [s] the panel refreshes only while instrument time passes
_PX = re.compile(r'≈\s*([\d.]+)\s*px')
_PCT = re.compile(r'([\d.]+)\s*%')


class _Counter:
    """Wraps scope.set to count actions and keeps the latest read-outs.

    Every read-out call returns ALL panels (gunTransmission, apMeta, scMeta), so the reading taken after the last
    write is reused instead of reading again: ``ro()`` hits the server only when a control changed since the
    last read. The latest read-outs are left on ``scope._align_ro`` so the next procedure can start from them."""

    def __init__(self, scope):
        self.scope, self.n = scope, 0
        prev = getattr(scope, '_align_ro', None)
        self.last = prev[1] if prev and prev[0] == dict(scope.cur) else None   # reuse only if nothing changed

    def set(self, **kv):
        kv = {k: v for k, v in kv.items() if self.scope.has(k) and self.scope.cur.get(k) != v}
        if kv:
            self.scope.set(**kv)
            self.n += 1
            self.last = None
            self.scope._align_ro = None

    def ro(self, fresh=False):
        if self.last is None or fresh:
            r = self.scope.s.wait(WAIT)
            self.last = r['readouts'] if isinstance(r, dict) and 'readouts' in r else self.scope.s.readouts()
            self.scope._align_ro = (dict(self.scope.cur), self.last)
        return self.last


def transmission(ro):
    """gunTransmission (0..1) from the read-outs; falls back to the '% ' in panel gunMeta."""
    t = ro.get('gunTransmission')
    if t is not None:
        return float(t)
    m = _PCT.search(str((ro.get('panel') or {}).get('gunMeta', '')))
    return float(m.group(1)) / 100.0 if m else None


def panel_px(ro, key):
    m = _PX.search(str((ro.get('panel') or {}).get(key, '')))
    return float(m.group(1)) if m else None


def _lims(scope, k):
    lo, hi = scope.lim(k)
    return (-1.0 if lo is None else float(lo)), (1.0 if hi is None else float(hi))


# ------------------------------------------------------------------------------------------------- gun
def _line_peak(c, k, h, log):
    """3-point parabola on log(T) along control k (exact for a Gaussian peak). Returns (T_best, moved)."""
    sc = c.scope
    lo, hi = _lims(sc, k)
    x0 = float(sc.cur.get(k, 0.0))
    t0 = transmission(c.ro())
    xc = min(max(x0, lo + h), hi - h)          # keep the three points symmetric inside the range
    pts = {}
    if xc != x0:
        c.set(**{k: xc})
        pts[xc] = transmission(c.ro())
    else:
        pts[xc] = t0
    for x in (xc - h, xc + h):
        c.set(**{k: x})
        pts[x] = transmission(c.ro())
    vals = [pts[xc - h], pts[xc], pts[xc + h]]
    if max(vals) - min(vals) < 1e-6:
        c.set(**{k: x0})
        log(f'  gun {k}: no response (T={t0:.4f}), left at {x0:+.3f}')
        return t0, False
    lm, l0, lp = (math.log(max(v, 1e-5)) for v in vals)
    curv = lm + lp - 2 * l0
    best_x = max(pts, key=pts.get)
    if curv < -1e-9:
        xs = xc + 0.5 * h * (lm - lp) / curv
        xs = float(np.clip(xs, xc - 3 * h, xc + 3 * h))
        xs = float(np.clip(xs, lo, hi))
    else:                                       # not peaked here: step to the better side
        xs = float(np.clip(best_x + (best_x - xc) * 2, lo, hi))
    c.set(**{k: xs})
    ts = transmission(c.ro())
    if ts < pts[best_x]:                        # monotone: never end worse than the best sample
        c.set(**{k: best_x})
        xs, ts = best_x, pts[best_x]
    log(f'  gun {k}: {x0:+.3f} -> {xs:+.3f}  T {t0:.4f} -> {ts:.4f}  (samples {[round(v, 4) for v in vals]})')
    return ts, True


def _group_peak(c, kx, ky, h, log):
    """Both axes of one gun group from 4 readings (centre, x+h, x-h, y+h): log(T) of the live gun is a separable
    quadratic with the SAME curvature along X and Y of a group (live 2026-12-17: gtX/gtY curv -0.755/-0.750,
    gsX/gsY -0.45/-0.45 at h=0.15), so y needs only one extra reading. Both controls move in one write.
    Returns (T, predicted T), or None when the readings do not fit (caller falls back to _line_peak per axis)."""
    sc = c.scope
    (lox, hix), (loy, hiy) = _lims(sc, kx), _lims(sc, ky)
    x0 = min(max(float(sc.cur.get(kx, 0.0)), lox + h), hix - h)
    y0 = min(max(float(sc.cur.get(ky, 0.0)), loy + h), hiy - h)
    c.set(**{kx: x0, ky: y0})
    t0 = transmission(c.ro())
    c.set(**{kx: x0 + h})
    tp = transmission(c.ro())
    c.set(**{kx: x0 - h})
    tm = transmission(c.ro())
    c.set(**{kx: x0, ky: y0 + h})
    ty = transmission(c.ro())
    vals = [t0, tp, tm, ty]
    if any(v is None for v in vals) or max(vals) - min(vals) < 1e-6:
        return None
    l0, lp, lm, ly = (math.log(max(v, 1e-5)) for v in vals)
    curv = lp + lm - 2 * l0
    if curv > -1e-6:
        return None
    ux = (lm - lp) / (2 * curv)                     # peak offsets in units of h
    uy = -(ly - l0 - curv / 2) / curv
    ux, uy = float(np.clip(ux, -3, 3)), float(np.clip(uy, -3, 3))
    pred = math.exp(l0 - curv / 2 * (ux * ux + uy * uy))
    xs, ys = float(np.clip(x0 + ux * h, lox, hix)), float(np.clip(y0 + uy * h, loy, hiy))
    c.set(**{kx: xs, ky: ys})
    ts = transmission(c.ro())
    samples = {(x0, y0): t0, (x0 + h, y0): tp, (x0 - h, y0): tm, (x0, y0 + h): ty}
    if ts is not None:                              # 5th reading checks the shared-curvature assumption along y
        samples[(xs, ys)] = ts
        ux, uy = (xs - x0) / h, (ys - y0) / h
        if abs(uy * uy - uy) > 0.15:
            d = ly - l0
            rest = math.log(max(ts, 1e-5)) - l0 - ((lp - lm) / 2 * ux + curv / 2 * ux * ux)
            cy = 2 * (rest - d * uy) / (uy * uy - uy)
            if cy < -1e-6:
                by = d - cy / 2
                uy2 = float(np.clip(-by / cy, -3, 3))
                gain = (by * uy2 + cy / 2 * uy2 * uy2) - (by * uy + cy / 2 * uy * uy)
                ys2 = float(np.clip(y0 + uy2 * h, loy, hiy))
                if gain > 0.01 and ys2 != ys:          # > 1 % more transmission predicted: one extra write
                    c.set(**{ky: ys2})
                    t2 = transmission(c.ro())
                    log(f'  gun {ky}: curvature {cy:.3f} vs {curv:.3f} along {kx}: {ys:+.3f} -> {ys2:+.3f}  '
                        f'T {ts:.4f} -> {t2}')
                    if t2 is not None:
                        samples[(xs, ys2)] = t2
                        ys, ts = ys2, t2
    best = max(samples, key=samples.get)
    if ts is None or ts < samples[best]:            # never end worse than the best reading
        c.set(**{kx: best[0], ky: best[1]})
        xs, ys = best
        ts = samples[best]
    log(f'  gun {kx}/{ky}: -> {xs:+.3f},{ys:+.3f}  T {t0:.4f} -> {ts:.4f} (predicted {min(pred, 1):.4f}; '
        f'samples {[round(v, 4) for v in vals]})')
    return ts, min(pred, 1.0)


def align_gun(scope, log=print, h=(0.15, 0.06), rounds=2, use_views=False, min_gain=0.02, done=0.98):
    """Maximise readouts['gunTransmission'] with gtX/gtY (source tilt) then gsX/gsY (source shift).

    use_views: switch ``xover`` on while tilting and ``smodX/smodY`` on while shifting (as the panel text
    suggests for a human looking at the screen), restoring them after. Off by default: the transmission
    read-out is a number and should not need the views; each toggle costs actions. Confirm live.
    """
    c = _Counter(scope)
    if not any(scope.has(k) for k in ('gtX', 'gtY', 'gsX', 'gsY')):
        return dict(status='no gun controls', actions=0)
    t_start = transmission(c.ro())
    if t_start is None:
        log('align_gun: no gunTransmission read-out; skipped')
        return dict(status='no readout', actions=0)
    start = {k: scope.cur.get(k) for k in ('gtX', 'gtY', 'gsX', 'gsY', 'xover', 'smodX', 'smodY') if scope.has(k)}
    log(f'align_gun: T = {t_start:.4f}')
    t = t_start
    responded = False
    for r in range(rounds):
        hr = h[min(r, len(h) - 1)]
        t_round = t
        stop = False
        for group, view in ((('gtX', 'gtY'), {'xover': True}), (('gsX', 'gsY'), {'smodX': True, 'smodY': True})):
            t_group = t
            if use_views:
                c.set(**{k: v for k, v in view.items() if scope.cur.get(k) != v})
            if all(scope.has(k) for k in group):     # fast path: one 4-reading fit for both axes
                fit = _group_peak(c, group[0], group[1], hr, log)
                tg = None if fit is None else fit[0]
                if tg is not None and tg >= t * 0.999:
                    t, responded = tg, True
                    if use_views:
                        c.set(**{k: start[k] for k in view if k in start})
                    if t >= done:
                        break
                    continue
                if tg is not None:
                    t = tg
            for k in group:
                if scope.has(k):
                    t, ok = _line_peak(c, k, hr, log)
                    if not ok and not responded:        # frozen read-out? let the clock run, retry once
                        scope.s.wait(1.0)
                        c.last = None
                        t, ok = _line_peak(c, k, hr, log)
                        if not ok:
                            stop = True
                            break
                    responded |= ok
            if use_views:
                c.set(**{k: start[k] for k in view if k in start and scope.cur.get(k) != start[k]})
            if stop or (r > 0 and t - t_group < min_gain * max(t_group, 1e-3)):
                break                                   # round 2: the tilt gained nothing -> skip the shift
        if not responded:
            log('align_gun: transmission did not follow any control (frozen read-out?); restored, giving up')
            c.set(**{k: v for k, v in start.items() if v is not None and scope.cur.get(k) != v})
            break
        if t - t_round < min_gain * max(t_round, 1e-3) and r > 0:
            break
        if stop or t >= done:
            break
    t_end = transmission(c.ro())
    if t_end is not None and t_end < t_start:   # never leave it worse
        c.set(**{k: v for k, v in start.items() if v is not None and k.startswith('g')})
        t_end = transmission(c.ro())
    out = dict(status='ok' if responded else 'no response', before=t_start, after=t_end, actions=c.n,
               controls={k: scope.cur.get(k) for k in ('gtX', 'gtY', 'gsX', 'gsY') if scope.has(k)})
    log(f'align_gun: T {t_start:.4f} -> {t_end:.4f} in {c.n} actions; {out["controls"]}')
    return out


# -------------------------------------------------------------------------------------------- aperture
def _meter(c, key, **kv):
    if kv:
        c.set(**kv)
    return panel_px(c.ro(), key)


def _apex(c, key, kx, ky, h, full=False):
    """Example 05's cone apex: meter = a*|p - p0|, so its square is a*a*|p - p0|^2 (isotropic paraboloid, live
    curvatures x/y 590/609 for apMeta, 30.1/30.6 for scMeta). 4 readings (centre, x+h, x-h, y+h; the centre
    is usually the cached last reading) give a and p0. ``full`` adds y-h and fits the y curvature on its own
    (pass 2+, in case the meter is not isotropic). Returns (apex or None, readings, slope a [px/unit])."""
    sc = c.scope
    lox, hix = _lims(sc, kx)
    loy, hiy = _lims(sc, ky)
    x0 = min(max(float(sc.cur.get(kx, 0.0)), lox + h), hix - h)
    y0 = min(max(float(sc.cur.get(ky, 0.0)), loy + h), hiy - h)
    at = lambda **kv: _meter(c, key, **kv)      # noqa: E731
    e = [at(**{kx: x0, ky: y0}), at(**{kx: x0 + h}), at(**{kx: x0 - h}), at(**{kx: x0, ky: y0 + h})]
    if full:
        e.append(at(**{ky: y0 - h}))
    if any(v is None for v in e) or max(e) - min(e) < 1e-9:
        return None, e, None
    e0, ex1, ex2, ey1 = (v * v for v in e[:4])
    c2 = (ex1 + ex2 - 2 * e0) / (2 * h * h)
    if c2 <= 0:
        return None, e, None
    ax = float(np.clip(x0 + (ex2 - ex1) / (4 * c2 * h), lox, hix))
    cy = (ey1 + e[4] ** 2 - 2 * e0) / (2 * h * h) if full else c2
    if cy <= 0:
        cy = c2
    ay = float(np.clip(y0 + h / 2 - (ey1 - e0) / (2 * cy * h), loy, hiy))
    return (ax, ay), e, math.sqrt(c2)


def _centre(c, key, kx, ky, hs, log, tol):
    """Up to len(hs) apex passes; pass 2 only if the meter is still > tol/2, with a step matched to the residual
    distance (meter / slope, so the readings swing >= ~1 px above the 0.1 px read-out rounding)."""
    sc = c.scope
    start = (sc.cur.get(kx, 0.0), sc.cur.get(ky, 0.0))
    m0 = _meter(c, key)
    if m0 is None:
        log(f'  {key}: no meter in the panel; skipped')
        return dict(status='no meter', before=None, after=None)
    if m0 <= tol * 0.5:
        return dict(status='already ok', before=m0, after=m0)
    best = (m0, start)
    m, h = m0, hs[0]
    for i in range(len(hs)):
        p, e, slope = _apex(c, key, kx, ky, h, full=i > 0)
        if p is None and i == 0:                # frozen panel? let the instrument clock run and try once more
            sc.s.wait(1.0)
            c.last = None
            p, e, slope = _apex(c, key, kx, ky, h)
        if p is None:
            log(f'  {key}: meter does not follow {kx}/{ky} (readings {e}); frozen panel?')
            break
        m = _meter(c, key, **{kx: p[0], ky: p[1]})
        log(f'  {key} pass {i + 1} (h={h:.3f}): readings {e} -> {kx},{ky} = {p[0]:+.4f},{p[1]:+.4f}  meter {m}')
        if m is not None and m < best[0]:
            best = (m, p)
        if m is None or m <= tol * 0.5:
            break
        h = float(np.clip(max(m, 1.0) / slope, hs[-1], hs[0]))
    if (sc.cur.get(kx), sc.cur.get(ky)) != tuple(best[1]):
        c.set(**{kx: best[1][0], ky: best[1][1]})
    return dict(status='ok' if best[0] <= tol else 'partial', before=m0, after=best[0],
                value={kx: best[1][0], ky: best[1][1]})


def align_aperture(scope, log=print, hs=(0.2, 0.02, 0.02), tol=1.0, stig_centre=True):
    """Zero the apMeta wobble swing with apX/apY (1-2 cone-apex passes), then scMeta with scX/scY if > tol/2 px."""
    c = _Counter(scope)
    out = {}
    if scope.has('apX') and scope.has('apY'):
        out['aperture'] = _centre(c, 'apMeta', 'apX', 'apY', hs, log, tol)
    if stig_centre and scope.has('scX') and scope.has('scY'):
        out['stig_centre'] = _centre(c, 'scMeta', 'scX', 'scY', hs, log, tol)
    out['actions'] = c.n
    log(f'align_aperture: {out}')
    return out


def saturation_hint(img, top=None, frac=0.01):
    """After align_gun the signal rises: True if > frac of pixels sit at the top value (lower contrast/brightness)."""
    a = np.asarray(img)
    top = a.max() if top is None else top
    return float(np.mean(a >= top)) > frac
