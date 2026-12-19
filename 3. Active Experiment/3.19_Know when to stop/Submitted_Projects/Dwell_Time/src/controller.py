"""Round-2 controller. All acceptance constants are fixed by the tolerance or by metallurgy, not fitted.

ACCEPT test on any image (view v, blur s chosen on training):
   bracket width (f2 - f3) <= 2*TOL  AND  estimate within the plausible range [10%, 70%]
   (eutectic carbide in 26 wt% Cr HCCI is reported around 20-35%; the range is deliberately loose)
Sequence from the image in hand at voltage V:
   1. cheap image at V: ACCEPT?  -> stop
   2. if V < 20 kV: re-acquire cheap image at 20 kV (cost 1 + overhead); ACCEPT? -> stop
   3. high dwell at the current voltage (cost = high/low ratio); ACCEPT (on high image)? -> stop
   4. ABSTAIN
Estimators: low = E1v (bracket-corrected, per-voltage beta), high = H1 (bracket-corrected); both fitted on training.
"""
import numpy as np
from v3lib import fit_estimators, width, TOL

LO, HI = 0.10, 0.70


def accept(u, view, s, est):
    return width(u, view, s) * 100 <= 2 * TOL and LO <= est <= HI


def control(u, E, m, IDX, allow_kv=True, allow_dwell=True, start20=False, overhead=1.0):
    trace, cost = [], 0.0
    cur = u
    if start20:
        cur = IDX.get((u["inst"], u["region"], 20000))
        if cur is None:
            return None
    cost += 1; trace.append(f"low@{cur['voltage']//1000}")
    est = E["low_E1v"](cur)
    if accept(cur, "low", m["sigma_low"], est):
        return dict(est=est, cost=cost, accepted=True, trace=trace + ["accept"], final=cur)
    if allow_kv and cur["voltage"] < 20000:
        t = IDX.get((cur["inst"], cur["region"], 20000))
        if t is not None:
            cur = t; cost += 1 + overhead * cur["ratio"]; trace.append("raise->20kV")
            est = E["low_E1v"](cur)
            if accept(cur, "low", m["sigma_low"], est):
                return dict(est=est, cost=cost, accepted=True, trace=trace + ["accept"], final=cur)
    if allow_dwell:
        cost += cur["ratio"]; trace.append("high dwell")
        est = E["high_H1"](cur)
        if accept(cur, "high", m["sigma_high"], est):
            return dict(est=est, cost=cost, accepted=True, trace=trace + ["accept"], final=cur)
    return dict(est=est, cost=cost, accepted=False, trace=trace + ["abstain"], final=cur)


def index(U):
    return {(u["inst"], u["region"], u["voltage"]): u for u in U}
