"""Shorter write times for the v2 digital twin: fewer shots, better order.

The host's virtual instrument (third_party/twinlitho/twinlitho_workflows.py,
`recipe`) turns a dose map into one dwell command per exposed pixel and
estimates the write time as

    estimated_us = sum(dwell_us) + n_shots * settle_us

At the default 10 pA, one unit of dose is a 0.075 us dwell, while every shot
costs a 0.1 us settle. So settling, not dose, dominates: our nominal plan
spends half its time settling, because it adds faint "assist" shots outside
the target to shape the exposure.

1. `fast_plan` removes shots. Starting from the nominal plan, it repeatedly
   switches off the faintest shots, re-solves the margin loss on the remaining
   support, snaps to whole dwell ticks on that support, and keeps the cut only
   if the developed IoU (after quantization, exactly what the portal scores)
   stays within `tol` of the nominal plan's and the estimated time falls.

2. Scan order does not enter the host's time estimate or its score: every
   command pays the same settle wherever the beam jumps. On a real pattern
   generator, a long blanked jump needs a full settle, while a step to the
   next pixel does not. `jump_cost` scores an order under that assumption
   (ours, not the host's), and `short_path` orders the shots to cut long jumps:
   serpentine within each connected shape, shapes visited nearest-first.
"""
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from .solver import margin_loss, margin_inverse, DEFAULTS
from .v2 import V2Sim, iou, develop, deliver, dose_quantum, quantized_refine, tw


def write_time(dose, settings, inst=tw.Instrument()):
    """(estimated_us, n_shots) of the host's recipe for this dose."""
    r = tw.recipe(np.minimum(dose, tw.CAP), settings, inst)
    return r['estimated_us'], len(r['commands'])


def _solve_on(sim, target, support, initial, k, margin, lam, maxiter=200):
    """Margin solve with dose fixed to 0 off `support`."""
    cap = tw.CAP
    idx = np.flatnonzero(support)
    full = np.zeros(target.size)

    def fun(x):
        full[:] = 0
        full[idx] = x
        v, g = margin_loss([sim], target, full.reshape(target.shape), k, margin, lam)
        return v, g.ravel()[idx]

    x0 = np.clip(initial.ravel()[idx], 0, cap)
    res = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=[(0.0, cap)] * idx.size,
                   options=dict(maxiter=maxiter, maxcor=20))
    out = np.zeros(target.size)
    out[idx] = np.clip(res.x, 0, cap)
    return out.reshape(target.shape)


def _refine_on(sim, target, dose, support, inst, passes=60, k=DEFAULTS['k'],
               margin=DEFAULTS['margin'], lam=DEFAULTS['lam']):
    """quantized_refine (tli/v2.py), but moves only pixels on `support`.

    Every shot on the support keeps at least one tick, so the shot count is
    exactly support.sum()."""
    q = dose_quantum(sim.s, inst)
    top = int(round(tw.CAP / q))
    lo = np.where(support, 1, 0)
    steps = np.clip(np.floor(dose / q + .5), lo, top * support)
    to_dose = lambda n: np.minimum(n * q, tw.CAP)
    cur = to_dose(steps)
    best = iou(develop(sim, cur), target)
    loss, grad = margin_loss([sim], target, cur, k, margin, lam)
    grad = grad * support
    m = 64
    for _ in range(passes):
        if best == 1.0 or m < 1:
            break
        order = np.argsort(-np.abs(grad).ravel())[:m]
        trial = steps.copy().ravel()
        trial[order] -= np.sign(grad.ravel()[order])
        trial = np.clip(trial.reshape(steps.shape), lo, top * support)
        d = to_dose(trial)
        i = iou(develop(sim, d), target)
        l2, g2 = margin_loss([sim], target, d, k, margin, lam)
        if i >= best and l2 < loss:
            steps, cur, best, loss, grad = trial, d, i, l2, g2 * support
            m = min(256, m * 2)
        else:
            m //= 2
    delivered = deliver(cur, sim.s, inst)
    assert np.allclose(delivered, cur, atol=1e-9)
    return delivered


def fast_plan(settings, target, inst=tw.Instrument(), tol=0.0, frac=0.2, k=DEFAULTS['k'],
              margin=DEFAULTS['margin'], lam=DEFAULTS['lam']):
    """Fewest shots at (nearly) the nominal plan's IoU. Returns (dose, info).

    tol is how much quantized IoU may drop below the nominal quantized plan.
    """
    sim = V2Sim(settings)
    t = np.asarray(target, float)
    d0, _ = margin_inverse([sim], t, k=k, margin=margin, lam=lam)
    ref = quantized_refine(sim, t, d0, inst)
    ref_iou = iou(develop(sim, ref), t)
    floor = ref_iou - tol
    best, (best_us, _) = ref, write_time(ref, settings, inst)
    support = best > 0
    cont = d0 * support
    batch = max(1, int(frac * support.sum()))
    tries = 0
    while batch >= 1 and tries < 40:
        tries += 1
        on = np.flatnonzero(support)
        if on.size <= 1:
            break
        cut = on[np.argsort(cont.ravel()[on])[:batch]]
        trial = support.copy().ravel()
        trial[cut] = False
        trial = trial.reshape(support.shape)
        c = _solve_on(sim, t, trial, cont, k, margin, lam)
        d = _refine_on(sim, t, c, trial, inst)
        us, _ = write_time(d, settings, inst)
        if iou(develop(sim, d), t) >= floor and us < best_us:
            best, best_us, support, cont = d, us, trial, c
        else:
            batch //= 2
    # Then trade dose for time: a larger dose cost on the same support, kept
    # only while IoU holds and the time falls.
    for scale in (3, 10, 30, 100, 300, 1000):
        c = _solve_on(sim, t, support, cont, k, margin, lam * scale)
        d = _refine_on(sim, t, c, support, inst, lam=lam * scale)
        us, _ = write_time(d, settings, inst)
        if iou(develop(sim, d), t) >= floor and us < best_us:
            best, best_us, cont = d, us, c
    return best, dict(ref_iou=ref_iou, iou=iou(develop(sim, best), t), tries=tries)


# ----- scan order -------------------------------------------------------------

def serpentine(dose, order='serpentine'):
    """The host recipe's command order, as (row, col) pairs."""
    pts = []
    n = dose.shape[0]
    for y in range(n):
        xs = range(n - 1, -1, -1) if order == 'serpentine' and y % 2 else range(n)
        pts += [(y, x) for x in xs if dose[y, x] > 0]
    return np.array(pts)


def jump_cost(pts, settle=tw.Instrument().settle):
    """Settle time if only jumps longer than one pixel (8-neighbour) need a
    full settle; also returns the number of such jumps and the blanked travel
    in nm. Our assumption, not the host's model."""
    if len(pts) < 2:
        return dict(settle_us=0.0, long_jumps=0, travel_nm=0.0)
    step = np.abs(np.diff(pts, axis=0)).max(1)
    long = int((step > 1).sum())
    travel = float(np.hypot(*np.diff(pts, axis=0).T)[step > 1].sum() * tw.PITCH)
    return dict(settle_us=(long + 1) * settle, long_jumps=long, travel_nm=travel)


def short_path(dose):
    """Serpentine within each connected shape (8-connected), shapes ordered
    nearest-first from the end of the previous one."""
    on = dose > 0
    lab, n = ndimage.label(on, structure=np.ones((3, 3)))
    parts = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        rows = []
        for j, y in enumerate(np.unique(ys)):
            row = np.sort(xs[ys == y])
            rows += [(y, x) for x in (row[::-1] if j % 2 else row)]
        parts.append(np.array(rows))
    out, pos = [], np.array([0, 0])
    left = list(range(len(parts)))
    while left:
        # enter each shape at whichever end is closer, reversing it if needed
        best = min(((min(np.hypot(*(parts[i][0] - pos)), np.hypot(*(parts[i][-1] - pos))), i)
                    for i in left))[1]
        p = parts[best]
        if np.hypot(*(p[-1] - pos)) < np.hypot(*(p[0] - pos)):
            p = p[::-1]
        out.append(p)
        pos = p[-1]
        left.remove(best)
    return np.concatenate(out) if out else np.zeros((0, 2), int)


def ordered_recipe(dose, settings, inst=tw.Instrument()):
    """The host's recipe for `dose`, with its commands re-ordered by
    short_path. Dwell times and delivered dose are unchanged; `order` is set
    to 'short_path', which the host's tools do not read (they score the
    delivered dose only)."""
    r = tw.recipe(np.minimum(dose, tw.CAP), settings, inst)
    by_px = {(c['row'], c['col']): c for c in r['commands']}
    cmds = [dict(by_px[(int(y), int(x))]) for y, x in short_path(np.array(r['delivered_dose']))]
    assert len(cmds) == len(r['commands'])
    for i, c in enumerate(cmds):
        c['index'] = i
    r['commands'] = cmds
    r['instrument'] = dict(r['instrument'], order='short_path')
    return r
