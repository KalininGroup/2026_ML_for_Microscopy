"""Strict two-look observer. Only detached public observations cross this API."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import bayes12
import design12
import forecast13 as f
import onset6
import posterior
import process
import readout6
import reorder12
from prefix_guard import require_prefix


@dataclass(frozen=True)
class Evidence:
    release: int
    score: float
    seconds: float
    valid: bool


def _shapes(q, path, temp, survey, patches, stop):
    if q not in (0, 1) or len(patches) != q+2 or np.shape(temp) != (stop,4):
        raise ValueError("send only the current thermometer and marker prefix")
    if np.shape(survey) != (31,31):
        raise ValueError("expected the initial survey")
    if any(np.shape(x)!=(v.samples,) for x,v in zip(patches,path.visits())):
        raise ValueError("one sample per chronological address, no padding")


def alarm(q, path, ann, temp, survey, patches, cal):
    """13B onset Bayes score. Fit and time this released prefix alone.

    Recompute every fit to charge conservatively. The upcoming patch's length
    is part of the public physical design. Its readings are never requested.
    """
    start = perf_counter()
    visits = path.visits()
    paid = visits[:q+2]
    tick = paid[-1].release
    _shapes(q,path,temp,survey,patches,tick)
    if tuple(v.samples for v in visits) != (961,496,465) or tick > f.CUTOFF[q]:
        raise ValueError("wrong timing or marker plan")
    if np.asarray(cal["o6_event"]).item() != ann:
        raise ValueError("wrong calibration")
    now = np.array([tick],dtype=int)
    centers = [v.center for v in paid]
    ordinal = list(range(q+2))
    def result(value, valid):
        return Evidence(int(tick),float(value),perf_counter()-start,bool(valid))
    error = (ArithmeticError,ValueError,np.linalg.LinAlgError)
    try:
        if not np.isfinite(temp).all() or not np.isfinite(survey).all():
            return result(0.,False)
        padded = np.pad(temp,((0,268-tick),(0,0)),mode="edge")
        state = posterior.state(process.measured(padded),ann,"learned",cal)
        conditioned = onset6.condition(state,temp,ann,cal,mode="thermal")
        root = readout6.read(None,survey)[0]
        if root is None:
            return result(0.,False)
        positions, rates = [], []
        for i,(v,raw) in enumerate(zip(paid,patches)):
            if not np.isfinite(raw).all():
                return result(0.,False)
            x,r = reorder12.read(v,raw,root,design12.route(v,i,"triangle"))
            if x is None or r is None:
                return result(0.,False)
            positions.append(x)
            rates.append(r)
    except error:
        return result(0.,False)
    # A violation of chronology is an integration error, never a negative alarm.
    require_prefix(visits,list(paid),now,centers,ordinal,rates)
    try:
        value = bayes12.score(conditioned,centers,positions,now,ordinal,rates,
                              mode="onset",visit_samples=tuple(v.samples for v in visits))
    except error:
        return result(0.,False)
    return result(value,True) if np.isfinite(value) else result(0.,False)


def issue(q, path, ann, temp, survey, patches, cal, history, cutoff):
    """Forecast with the same thermometer cutoff on both paid clocks."""
    _shapes(q,path,temp,survey,patches,f.CUTOFF[q])
    if (len(history) != q+1 or
            tuple(x.release for x in history) != tuple(v.release for v in path.visits()[1:q+2])):
        raise ValueError("alarm history must match exactly the released visits")
    return f.predict(q,path,"triangle",ann,temp,survey,patches,cal,
                     [a.score for a in history],float(cutoff),
                     alarm_seconds=[a.seconds for a in history],
                     alarm_valid=[a.valid for a in history])
