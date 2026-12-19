"""Final focus by the particle's EDGE RATIO (teammate's working recipe, Previous_work/particle_diameter_v4.py:67-132,
713-862, and examples/04_solve_find_particle.py:146-166 / 296).

Live 2026-12-17: the particle was found and centred, but the server answered "Not accepted: target not sharp".
Example 04 submits only when sharp = sqrt(area above 75 % / area above 25 %) >= 0.7 (a sphere in focus gives
0.8-0.9, 0.2 mm out of focus 0.55). This module focuses on that number directly:

    edge_ratio(img, uv, diam_px, step)            -> dict(ratio, blur, u, v, diam_px, contrast) or None
    focus_edge(scope, uv, diam_px, ...)           -> dict(focus, best_q, status, informative, frames, actions, stig)

Model used for the search: the edge blur b (px) = (r25 - r75) / 1.349 from the same two contour areas as the ratio.
For a Gaussian-like probe b^2 = s0^2 + a^2 (f - f0)^2 + g^2 ((X - X0)^2 + (Y - Y0)^2) (astigmatism: the mean of
the two line-focus variances), i.e. a parabola in each control, separable. So every pass fits the vertex of b^2
(least squares, shared curvature, one offset per state of the other controls) over all valid points of that
control, instead of picking the best grid point:

    scan (+ throwaway frame) -> coarse focus {0, +-100, +-200} um (+ extension) -> fit
    -> stigX, stigY +-0.12 -> focus +-40 um -> stigX, stigY +-0.05 -> focus +-15 um -> verify (best measured).

~26 actions; each point averages ``n_avg`` fresh frames (frames are free). Offline: proposals/test_focus_edge.py.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _H():
    import hunt_particle_find as H     # box_blur, label (numpy only)
    return H


def edge_ratio(img, uv, diam_px, step=1, polarity='bright', search=0.6):
    """sqrt(n75 / n25) of the particle's connected region (levels between the local background and the core
    plateau), on the native scan grid. ``uv`` and ``diam_px`` in 1024-grid px. Also ``blur`` = (r25 - r75)/1.349
    in 1024-grid px (Gaussian edge sigma). Returns None if no clear particle."""
    H = _H()
    st = max(int(step), 1)
    a = np.asarray(img, np.float64)[::st, ::st]
    if polarity == 'dark':
        a = -a
    d = max(float(diam_px) / st, 4.0)
    u0, v0 = float(uv[0]) / st, float(uv[1]) / st
    R = int(math.ceil(1.6 * d + 6))
    h, w = a.shape
    x0, x1 = max(0, int(u0) - R), min(w, int(u0) + R + 1)
    y0, y1 = max(0, int(v0) - R), min(h, int(v0) + R + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = a[y0:y1, x0:x1]
    c = H.box_blur(crop, 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - u0, yy - v0)
    ring = (r >= 0.8 * d) & (r <= 1.5 * d)
    if ring.sum() < 20:
        ring = r >= 0.8 * d
    if ring.sum() < 10:
        return None
    bg = float(np.median(c[ring]))
    noise = 1.4826 * float(np.median(np.abs(c[ring] - bg))) + 1e-9
    inner = r <= search * d
    if not inner.any():
        return None
    c2 = H.box_blur(crop, max(1, int(round(0.12 * d))))      # peak search on a smoother copy (no noise spikes)
    k = np.argmax(np.where(inner, c2, -np.inf))
    sy, sx = np.unravel_index(k, c.shape)
    core = np.hypot(xx - xx[sy, sx], yy - yy[sy, sx]) <= max(1.5, 0.25 * d)
    hi = float(np.median(c[core]))                           # plateau level: median, not a noise-biased max
    if hi - bg < 4.0 * noise:
        return None
    near = r <= 1.05 * d             # never let a contour leak into a neighbour (> 1 diameter from the centre)
    areas = {}
    regs = {}
    for f in (0.25, 0.5, 0.75):
        m = (c > bg + f * (hi - bg)) & near
        lab, n = H.label(m)
        L = lab[sy, sx]
        if L == 0:
            return None
        reg = lab == L
        areas[f] = int(reg.sum())
        regs[f] = reg
    if areas[0.25] > 0.9 * near.sum():                       # flooded: not an isolated particle
        return None
    ys, xs = np.nonzero(regs[0.5])
    cu, cv = xs.mean() + x0, ys.mean() + y0
    uc, vc = cu * st + (st - 1) / 2, cv * st + (st - 1) / 2
    # directional edge widths: the 25 % / 75 % contour radii per angular sector (8 sectors). With astigmatism
    # the area-based width only sees the mean of the two line-focus sigmas (flat in focus inside the line foci);
    # the mean of the directional VARIANCES is the trace of the blur, a clean parabola in focus and in both stigs
    sec = (((np.arctan2(yy - cv, xx - cu) + math.pi) / (2 * math.pi) * 8).astype(int)) % 8
    n25 = np.bincount(sec[regs[0.25]], minlength=8)
    n75 = np.bincount(sec[regs[0.75]], minlength=8)
    wk = (np.sqrt(n25 * (8 / math.pi)) - np.sqrt(n75 * (8 / math.pi))) / 1.349      # r = sqrt(2 A / (2 pi / 8))
    blur = math.sqrt(float(np.mean(np.maximum(wk, 0.0) ** 2)))
    return dict(ratio=math.sqrt(areas[0.75] / max(areas[0.25], 1)), blur=blur * st,
                u=float(uc), v=float(vc), diam_px=2 * math.sqrt(areas[0.5] / math.pi) * st,
                contrast=(hi - bg) / noise)


def _res_step(scope):
    r = str(scope.cur.get('res', '1024x768')) if scope.has('res') else '1024x768'
    try:
        return max(1, 1024 // int(r.split('x')[0]))
    except (ValueError, IndexError):
        return 1


def _fit_min(pts):
    """Vertex of  y = c_e + k (x - x*)^2  over (x, y, epoch) by linear least squares (one offset per epoch,
    shared k and x*). Returns (x*, k) or None when the data show no clear minimum."""
    eps = sorted({p[2] for p in pts}, key=repr)
    if len(pts) < 2 + len(eps) or len({p[0] for p in pts}) < 3:
        return None
    xs = np.array([p[0] for p in pts], float)
    xc = float(xs.mean())
    sc = float(np.ptp(xs)) or 1.0
    u = (xs - xc) / sc
    M = np.zeros((len(pts), 2 + len(eps)))
    M[:, 0], M[:, 1] = u * u, u
    for i, p in enumerate(pts):
        M[i, 2 + eps.index(p[2])] = 1.0
    y = np.array([p[1] for p in pts], float)
    wt = 1.0 / np.maximum(y, 1e-6 + 0.05 * y.min())   # relative residuals: trust the sharp (quadratic) points
    sol = np.linalg.lstsq(M * wt[:, None], y * wt, rcond=None)[0]
    k, m = float(sol[0]), float(sol[1])
    if k <= 1e-12:
        return None
    return xc - m / (2 * k) * sc, k / sc ** 2


def focus_edge(scope, uv, diam_px, polarity='bright', n_avg=2, scan=None, max_actions=30, stig=True, log=print,
               coarse_um=(100, 200), stig_steps=(0.12, 0.05), focus_steps_um=(40, 15), ext_max=2, focus_dir=-1,
               q_margin=0.04, b2_margin=0.8, stig_bound=None):
    """Edge-blur focus + stigmator by parabola fits (see module doc). ``scan``: controls applied first (e.g.
    res/dwell, then one throwaway frame). Every scope.set = 1 action; scope.frame() is free.
    Returns the solver's focus-result keys."""
    st = {'uv': (float(uv[0]), float(uv[1])), 'd': float(diam_px)}
    P = []                  # measured points: dict(f, X, Y, q, b2)
    n_act = [0]
    n_frames = [0]
    has_stig = stig and scope.has('stigX') and scope.has('stigY')

    def setc(**kv):
        scope.set(**kv)
        n_act[0] += 1

    def left():
        return max_actions - n_act[0]

    def cur(k):
        return float(scope.cur.get(k) or 0.0)

    def measure():
        qs, bs = [], []
        for _ in range(n_avg):
            img, ro = scope.frame()
            n_frames[0] += 1
            e = edge_ratio(img, st['uv'], st['d'], _res_step(scope), polarity)
            if e is not None and 0.6 < e['diam_px'] / max(st['d'], 1) < 1.6:
                qs.append(e['ratio'])
                bs.append(e['blur'] ** 2)
                st['uv'] = (e['u'], e['v'])
        p = dict(f=cur('focus'), X=cur('stigX'), Y=cur('stigY'), q=float(np.mean(qs)) if qs else 0.0,
                 b2=float(np.mean(bs)) if len(qs) * 2 > n_avg else None)
        P.append(p)
        return p

    s_start = {k: cur(k) for k in ('stigX', 'stigY')}

    def sclip(k, v):
        """Stig kept within +-stig_bound of its start value (live 141739 wandered stigX -0.02 -> -0.38)."""
        if stig_bound is not None and k in s_start:
            v = min(max(v, s_start[k] - stig_bound), s_start[k] + stig_bound)
        return scope.clip(k, v)

    def at(**kv):
        kv = {k: sclip(k, v) for k, v in kv.items()}
        kv = {k: v for k, v in kv.items() if abs(cur(k) - v) > 1e-12}
        if kv:
            setc(**kv)
        return measure()

    bmax2 = (0.3 * st['d']) ** 2        # beyond this the edge is no longer an edge: keep out of the fits

    def fit(key, lo, hi):
        """Vertex for control ``key`` from all valid points, clamped to [lo, hi]; None if no clear minimum."""
        oth = [k for k in ('f', 'X', 'Y') if k != key]
        pts = [(p[key], p['b2'], tuple(round(p[k], 9) for k in oth)) for p in P
               if p['b2'] is not None and p['b2'] < bmax2]
        r = _fit_min(pts)
        if r is None:
            return None
        return min(max(r[0], lo), hi)

    def best_point():
        ok = [p for p in P if p['q'] > 0]
        return max(ok, key=lambda p: p['q']) if ok else None

    # 0. scan settings first, one throwaway frame (the first frame after a change can be mixed)
    if scan:
        setc(**dict(scan))
        scope.frame()
        n_frames[0] += 1
    f_start = cur('focus')

    # 1. coarse focus, adaptive walk (no fixed grid): step one way (down first: on every live run the best focus
    #    was 50-115 um below the stage wd); keep going while it improves, else jump straight to the other side
    step0 = coarse_um[0] * 1e-6
    p_0 = at(focus=f_start)
    for d in (focus_dir, -focus_dir):
        if left() <= 12:
            break
        last, k, improved = p_0, 1, False
        while left() > 12 and k <= 4:
            pn = at(focus=f_start + d * k * step0)
            if pn['q'] <= last['q'] + q_margin:        # not CLEARLY sharper (2-frame noise ~0.07): stop here
                break
            last, k, improved = pn, k + 1, True
        if improved:
            break
    # far from focus the edge ratio is flat (no clear step either way): fall back to the wide grid +-2 steps
    if max((p['q'] for p in P), default=0.0) < 0.65:
        for o in (-2 * step0, 2 * step0):
            if left() > 12 and not any(abs(p['f'] - (f_start + o)) < 1e-9 for p in P):
                at(focus=f_start + o)
    stepc = (coarse_um[1] - coarse_um[0]) * 1e-6 if len(coarse_um) > 1 else coarse_um[0] * 1e-6
    for _ in range(4):
        fs = sorted({round(p['f'], 9) for p in P})
        qf = {f: max(p['q'] for p in P if round(p['f'], 9) == f) for f in fs}
        fb = max(qf, key=qf.get)
        if qf[fb] <= 0:                      # nothing seen: widen symmetrically
            span = max(abs(f - f_start) for f in fs) + stepc
            for s in (-1, 1):
                if left() > 12:
                    at(focus=f_start + s * span)
            continue
        if fb not in (fs[0], fs[-1]) or left() <= 12:
            break
        at(focus=fb + (stepc if fb == fs[-1] else -stepc))
    bp = best_point()
    if bp is None:
        if abs(cur('focus') - f_start) > 1e-12 and left() > 0:
            setc(focus=scope.clip('focus', f_start))
        log('  focus edge: particle edge not found at any focus')
        return dict(focus=f_start, best_q=0.0, peak_q=0.0, status='lost', informative=False, frames=n_frames[0],
                    actions=n_act[0], stig=dict(changed=[], stigX=scope.cur.get('stigX'),
                                                stigY=scope.cur.get('stigY')), uv=st['uv'], curve=[])
    fb = bp['f']
    fv = fit('f', fb - 1.5 * stepc, fb + 1.5 * stepc)
    f = fb if fv is None else fv

    changed = []

    def line(ctrl, key, h, reserve):
        """3-point pass on one control around its current value (+ up to 2 outward steps while the sharpest
        point is at an end: the blur saturates far out, so a fit there is not trusted), then the pooled fit."""
        c0 = cur(ctrl)
        loc = [measure() if ctrl != 'focus' else at(focus=f)]

        def b2(p):
            return p['b2'] if p['b2'] is not None else math.inf
        # adaptive: one side first; only when it is not sharper, the other side (no revert step in between: every
        # probe is an absolute set). The outward extension below continues on the improving side.
        d0 = focus_dir if ctrl == 'focus' else -1
        if left() > 0:
            p1 = at(**{ctrl: c0 + d0 * h})
            loc.append(p1)
            if not (b2(p1) < b2_margin * b2(loc[0])) and left() > 0:   # not clearly sharper: other side too
                loc.append(at(**{ctrl: c0 - d0 * h}))
        for _ in range(ext_max):
            pb = min(loc, key=b2)
            xs = sorted(p[key] for p in loc)
            if b2(pb) == math.inf or left() <= reserve or pb[key] not in (xs[0], xs[-1]):
                break
            loc.append(at(**{ctrl: pb[key] + (h if pb[key] == xs[-1] else -h)}))
        xs = sorted(p[key] for p in loc)
        v = fit(key, xs[0] - 0.5 * h, xs[-1] + 0.5 * h)
        if v is None:                                    # no clear minimum: the sharpest point of this pass
            v = min(loc, key=lambda p: (b2(p), -p['q']))[key]
        return scope.clip(ctrl, v), c0

    def stig_pass(h, reserve):
        for k, key in (('stigX', 'X'), ('stigY', 'Y')):
            if left() < 3 + reserve:
                return
            if abs(cur('focus') - f) > 1e-12:
                setc(focus=scope.clip('focus', f))       # tune the stigmator at the chosen focus
            sv, s0 = line(k, key, h, reserve + 3)
            sv = sclip(k, sv)
            if abs(cur(k) - sv) > 1e-12:
                setc(**{k: sv})
            if abs(sv - s0) > 0.2 * h:
                changed.append(k)
                log(f'    stig {k} {s0:+.3f} -> {sv:+.3f}')

    def focus_pass(h, reserve):
        nonlocal f
        if left() < 3 + reserve:
            return
        f, _ = line('focus', 'f', h, reserve + 1)

    for i in range(max(len(stig_steps), len(focus_steps_um))):
        # actions kept for the later passes (6 per stig pass, 3 per focus pass, 1 final set)
        rest_s = 6 * max(0, len(stig_steps) - i - 1) * has_stig
        rest_f = 3 * max(0, len(focus_steps_um) - i - 1)
        if has_stig and i < len(stig_steps):
            stig_pass(stig_steps[i], rest_s + rest_f + 3 * (i < len(focus_steps_um)) + 1)
        if i < len(focus_steps_um):
            focus_pass(focus_steps_um[i] * 1e-6, rest_s + rest_f + 1)

    # verify at the fitted setting; if a measured setting was clearly sharper, go back to it
    p_fin = at(focus=f) if left() > 0 or abs(cur('focus') - f) < 1e-12 else measure()
    q_final = p_fin['q']
    bp = best_point()
    if bp is not None and bp['q'] > q_final + 0.03 and left() > 0:
        kv = {k: bp[key] for k, key in (('focus', 'f'), ('stigX', 'X'), ('stigY', 'Y'))
              if abs(cur(k) - bp[key]) > 1e-12}
        if kv:
            setc(**kv)
        p2 = measure()
        if p2['q'] > q_final:
            q_final, f = p2['q'], bp['f']
        else:                                            # the best point was a noise spike: return to the fit
            kv = {k: p_fin[key] for k, key in (('focus', 'f'), ('stigX', 'X'), ('stigY', 'Y'))}
            if left() > 0:
                setc(**kv)
            else:
                q_final, f = p2['q'], bp['f']
    f = float(scope.cur.get('focus', f))
    top = max(p['q'] for p in P)
    status = 'ok' if q_final >= 0.7 else ('weak' if q_final > 0 else 'lost')
    log(f'  focus edge: focus {f * 1e3:.4f} mm, edge ratio {q_final:.3f} (peak {top:.3f}), {n_frames[0]} frames, '
        f'{n_act[0]} actions, stig changed {changed or "none"}, status {status}')
    curve = {}
    for p in P:
        curve.setdefault(round(p['f'], 9), []).append(p['q'])
    return dict(focus=f, best_q=float(q_final), peak_q=float(top), status=status, informative=top > 0,
                frames=n_frames[0], actions=n_act[0], stig=dict(changed=sorted(set(changed)),
                                                                 stigX=scope.cur.get('stigX'),
                                                                 stigY=scope.cur.get('stigY')),
                uv=st['uv'], curve=sorted((k, float(np.mean(v))) for k, v in curve.items()))


def focus_edge_auto(scope, uv, diam_px, polarity='bright', scan=None, max_actions=50, log=print, accept=0.75):
    """Fast pass first (one ±80 um coarse pair, one stig ±0.12 pass, one ±30 um focus pass), then the full
    search only when the fast pass ends below `accept` (start far from focus, edge lost). Synthetic 20 seeds:
    fast pass alone 34 frames / 16 actions, 17/20 >= 0.75 (failures started 200-300 um out); full 44-56 frames."""
    start = {k: scope.cur.get(k) for k in ('focus', 'stigX', 'stigY') if scope.cur.get(k) is not None}
    r1 = focus_edge(scope, uv, diam_px, polarity=polarity, n_avg=2, scan=scan, max_actions=min(20, max_actions),
                    log=log, coarse_um=(80,), stig_steps=(0.12,), focus_steps_um=(30,))
    if r1.get('status') == 'ok' and (r1.get('best_q') or 0) >= accept:
        r1['pass'] = 'fast'
        return r1
    log(f"  focus edge: fast pass ended at {r1.get('best_q') or 0:.3f} ({r1.get('status')}): full search")
    uv2 = r1.get('uv') or uv
    back = {k: v for k, v in start.items() if abs(float(scope.cur.get(k)) - float(v)) > 1e-12}
    if back:                                   # the fast pass may have walked off: restart from where it began
        scope.set(**back)
    left = max(30, max_actions - int(r1.get("actions") or 0))
    r2 = focus_edge(scope, uv2, diam_px, polarity=polarity, n_avg=2, scan=None, max_actions=left, log=log,
                    stig_steps=(0.12, 0.05))
    r2['frames'] = int(r2.get('frames') or 0) + int(r1.get('frames') or 0)
    r2['actions'] = int(r2.get('actions') or 0) + int(r1.get('actions') or 0) + (1 if back else 0)
    ch = list((r1.get('stig') or {}).get('changed') or [])
    st = dict(r2.get('stig') or {})
    st['changed'] = ch + [c for c in st.get('changed') or [] if c not in ch]
    r2['stig'] = st
    r2['pass'] = 'fast+full'
    return r2
