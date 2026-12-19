"""Study 15 extension of the released 13D forecast boundary.

Flat-module interface alongside the Study 13 scientific sources. No file
access, random draws, training, controller actuation or study launch. Call
predict separately at each released prefix. Commit both decisions before
calling grade with the simulator truth. All times are seconds, positions nm.
"""
from dataclasses import dataclass
from functools import lru_cache
from operator import index
from time import perf_counter

import numpy as np
import design12
import hybrid
import onset6
import posterior
import process
import readout6
import reorder12
import slip10
import remedy15
from prefix_guard import require_prefix


ORIGINAL = ("always_rate", "positions", "alarm", "terminal", "robust",
        "model_average", "slip_model", "warm_only", "first_only",
        "second_only", "quarantine", "terminal_quarantine")
ARMS = (*ORIGINAL, *remedy15.METHODS, "alert_integrated", "terminal_integrated")
METRICS = ("pass", "z_pass", "xyz_pass", "valid", "z_rms", "xyz_rms",
           "xy_rms", "z_peak", "z_mean_error", "z_capped", "xyz_capped",
           "elapsed", "flags", "visit_mask", "rate_mask")
ROWS = (65, 111)
CUTOFF = (179, 241)        # thermometer prefix stops here, exclusive
START = (96. + 65*39/32 + 4 + 64/31, 108. + 111*39/32)
DEADLINE = .100
RESPONSE = 2.
WINDOW = 20.
PRICE_S, ADDRESSES = 272, 19267     # per scan, including both questions
BAD_SENSOR, BAD_POSITION, BAD_RATE = 1, 2, 4
BAD_ALARM, BAD_FORECAST, LATE = 8, 16, 32
_ERR = (ArithmeticError, ValueError, np.linalg.LinAlgError)


def _query(q):
    if isinstance(q, (bool, np.bool_)) or index(q) not in (0, 1):
        raise ValueError("query index must be 0 or 1")
    return index(q)


def _lock(x):
    x.setflags(write=False)
    return x


@lru_cache(maxsize=2)
def _window(q):
    t = (START[q] + np.arange(17)[:, None] * (39/32)
         + (np.arange(128)+.5)[None, :] * (39/32 - .1375)/128)
    t = t[t < START[q]+WINDOW]
    ticks = np.arange(int(START[q]), int(START[q])+21)
    if not (len(t) == 2107 and t[-1] < 264 and ticks[-1] <= 263):
        raise AssertionError("invalid fixed specimen window")
    return _lock(t), _lock(ticks), _lock(t.astype(int)-ticks[0])


@lru_cache(maxsize=32)
def _clock(path, kind):
    if (path.warm != 80 or tuple(path.seams) not in ((49,108), (62,108))
            or path.extra != 0 or path.time != PRICE_S):
        raise ValueError("expected the 272 s 49/108 or 62/108 two-return clock")
    if kind not in ("triangle", "folded", "compact", "forward", "serpentine"):
        raise ValueError("unsupported marker permutation")
    design12.verify(path, kind)
    visits = path.visits()
    if (tuple(v.samples for v in visits) != (961,496,465) or
            tuple(v.release for v in visits) not in ((89,163,241),(89,179,241))):
        raise ValueError("incompatible marker cost or release times")
    timing = path.timing()
    for q, row in enumerate(ROWS):
        t, ticks, _ = _window(q)
        actual = timing[row:]
        actual = actual[actual < START[q]+WINDOW]
        if (t.shape != actual.shape or np.max(abs(t-actual)) > 1.e-9
                or abs(path.row_clock()[row]-START[q]) > 1.e-9
                or CUTOFF[q]+DEADLINE+RESPONSE > START[q]
                or timing[-1,-1] < START[q]+WINDOW
                or visits[q+1].release > CUTOFF[q]
                or (q == 0 and ticks[-1] >= visits[2].release)):
            raise ValueError("insufficient lead or different query clock")
    return visits, tuple(_lock(design12.route(v, j, kind)) for j,v in enumerate(visits))


@dataclass(frozen=True)
class Prediction:
    query: int
    xyz: np.ndarray        # (arms, 21, 3), invalid entries are zero placeholders
    valid: np.ndarray      # (arms,), and only this bit permits an issued forecast
    elapsed: np.ndarray    # conservative per-arm peak latency including detector
    flags: np.ndarray      # invalidity bit mask, 0 when valid
    visit_mask: np.ndarray # bit 0 warm, bit 1 first in-scan, bit 2 second
    rate_mask: np.ndarray  # subset of visit_mask whose rates were used
    first_crossing: int    # 1 or 2 within this prefix, 0 none, -1 bad detector


def _alarm(q, scores, cutoff, seconds, valid):
    v = np.asarray(scores, dtype=float)
    c = np.asarray(cutoff, dtype=float)
    s = np.asarray(seconds, dtype=float)
    if s.ndim == 0:
        s = np.full(q+1, float(s))
    ok = np.ones(q+1, bool) if valid is None else np.asarray(valid)
    if (v.shape != (q+1,) or c.ndim != 0 or s.shape != v.shape
            or ok.shape != v.shape or ok.dtype.kind != 'b'):
        raise ValueError("one alarm score and validity per released look, scalar cutoff")
    if not np.isfinite(s).all() or np.any(s < 0):
        return -1, np.zeros(q+1), BAD_ALARM
    if not ok.all() or not np.isfinite(v).all() or not np.isfinite(c):
        return -1, s, BAD_ALARM
    hit = np.flatnonzero(v > c)
    return int(hit[0])+1 if len(hit) else 0, s, 0


def _choice(name, q, crossing):
    """Keep chronological ordinals, even when dropping a complete return."""
    all_ids = tuple(range(q+2))
    if name in remedy15.METHODS:
        return name, all_ids, False
    if name in ("alert_integrated","terminal_integrated"):
        enabled = (name == "alert_integrated" or q == 1)
        return ("integrated" if enabled and crossing>0 else "hybrid"), all_ids, enabled
    use_alarm = name in ("alarm", "quarantine") or (
        q == 1 and name in ("terminal", "terminal_quarantine"))
    if use_alarm and crossing > 0:
        if name in ("alarm", "terminal"):
            return "levels", all_ids, True
        return "matched", all_ids[:crossing], True
    if name == "warm_only":
        return "matched", (0,), False
    if name == "first_only":
        return "matched", (0,1), False
    if name == "second_only":
        return "matched", ((0,2) if q else (0,)), False
    method = {"positions":"levels", "robust":"robust",
              "model_average":"hybrid", "slip_model":"slip"}.get(name, "matched")
    return method, all_ids, use_alarm


def predict(q, path, kind, ann, sensors, survey, obs, cal, alarm_scores, cutoff,
            *, alarm_seconds, alarm_valid=None):
    """Issue forecasts from exactly the prefix available at this query.

    sensors has shape (CUTOFF[q],4). obs contains the chronological warm
    patch and q+1 in-scan patches. alarm_scores contains q+1 unthresholded
    scores from one frozen detector, in release order. alarm_seconds gives
    externally measured seconds per look, or a conservative scalar peak.
    alarm_valid is optional per-look validity, never a future whole-scan bit.
    Structural or time-support errors stop integration. Observation failures
    remain in the returned denominator with an explicit reason flag.
    """
    q = _query(q)
    visits, ids = _clock(path, kind)
    _, ticks, _ = _window(q)
    paid = visits[:q+2]
    if (np.shape(sensors) != (CUTOFF[q],4) or len(obs) != len(paid)
            or np.shape(survey) not in ((31,31),(961,))
            or any(np.shape(raw) != (v.samples,) for raw,v in zip(obs,paid))):
        raise ValueError("wrong prefix or raw chronological shape")
    if ann not in (116,144,168,196) or np.asarray(cal['o6_event']).item() != ann:
        raise ValueError("mismatched public announcement or calibration")
    if path.seams[0] == 49 and ann != 144:
        raise ValueError("the early exception requires announcement 144")
    n = len(ARMS)
    xyz = np.zeros((n,21,3))
    flags = np.zeros(n, dtype=np.uint16)
    elapsed = np.zeros(n)
    used, rates_used = np.zeros((2,n), dtype=np.uint8)
    before = perf_counter()
    first, alarm_time, bad_alarm = _alarm(q, alarm_scores, cutoff, alarm_seconds, alarm_valid)
    alarm_selection = perf_counter()-before

    start = perf_counter()
    common_flag = 0
    local = None
    try:
        sensor = np.array(sensors, dtype=float, copy=True)
        if not np.isfinite(sensor).all():
            raise ValueError("invalid released thermometer")
        frozen = np.pad(sensor, ((0,268-len(sensor)),(0,0)), mode="edge")
        state = posterior.state(process.measured(frozen), ann, 'learned', cal)
        local = onset6.condition(state, sensor, ann, cal, mode='thermal')
    except _ERR:
        common_flag |= BAD_SENSOR
    try:
        z0 = np.asarray(survey, float)
        root = readout6.read(None, z0)[0] if np.isfinite(z0).all() else None
    except _ERR:
        root = None
    if root is None or not np.isfinite(root).all():
        common_flag |= BAD_POSITION
    common_s = perf_counter()-start
    coords, rates, fit_s = [], [], []
    for i,v in enumerate(paid):
        start = perf_counter()
        try:
            raw = np.asarray(obs[i], float)
            if root is None or not np.isfinite(raw).all():
                x, r = None, None
            else:
                x, r = reorder12.read(v, raw, root, ids[i])
        except _ERR:
            x, r = None, None
        if x is None or not np.isfinite(x).all():
            common_flag |= BAD_POSITION
        coords.append(x)
        rates.append(r)
        fit_s.append(perf_counter()-start)
    # All charged marker positions must have a valid fit. Missing rates
    # disqualify branches that require them, including the live alarm.
    unavailable = tuple(r is None or not np.isfinite(r.value) for r in rates)
    centers = [v.center for v in paid]
    ordinals = list(range(len(paid)))
    check = perf_counter()
    require_prefix(visits, list(paid), ticks, centers, ordinals, rates)
    common_s += sum(fit_s) + perf_counter()-check
    if any(unavailable):
        bad_alarm |= BAD_RATE

    cache = {}
    for i,name in enumerate(ARMS):
        method, chosen, triggered = _choice(name, q, first)
        used[i] = sum(1 << j for j in chosen)
        rates_used[i] = 0 if method == 'levels' else (1 if method == "xy_only" else used[i])
        flags[i] = common_flag | (bad_alarm if triggered else 0)
        if method != 'levels' and any(unavailable[k] for k in chosen):
            flags[i] |= BAD_RATE
        extra = alarm_selection if triggered else 0.
        if triggered and paid[-1].release == CUTOFF[q]:
            extra += alarm_time[-1]
        if not flags[i]:
            key = method, chosen
            if key not in cache:
                t0 = perf_counter()
                try:
                    args = (local, [centers[k] for k in chosen],
                            [coords[k] for k in chosen], ticks, list(chosen),
                            [rates[k] for k in chosen])
                    if method in remedy15.METHODS:
                        result = remedy15.update(*args,method=method)
                    elif method == "slip":
                        result = slip10.update(*args,method="full")
                    else:
                        result = hybrid.update(*args,method=method)
                    if result.shape != (21,3) or not np.isfinite(result).all():
                        result = None
                except _ERR:
                    result = None
                cache[key] = result, perf_counter()-t0
            result, charge = cache[key]
            extra += charge
            if result is None:
                flags[i] |= BAD_FORECAST
            else:
                xyz[i] = result
        elapsed[i] = max(common_s+extra, float(alarm_time.max()) if triggered else 0.)
        if elapsed[i] > DEADLINE:
            flags[i] |= LATE
    valid = flags == 0
    xyz[~valid] = 0.
    return Prediction(q, _lock(xyz), _lock(valid), _lock(elapsed),
                      _lock(flags), _lock(used), _lock(rates_used), first)


def grade(q, d, truth_s, truth_xyz):
    """Score a sealed prediction on the fixed 20 s specimen window.

    Column order is METRICS. Invalid forecasts get zero successes, raw
    residual columns -1 (read only when valid), and maximum capped loss.
    No XYZ grade is an image-quality or hardware claim.
    """
    q = _query(q)
    t, _, offsets = _window(q)
    n = len(ARMS)
    if (d.query != q or d.xyz.shape != (n,21,3)
            or any(a.shape != (n,) for a in (d.valid,d.elapsed,d.flags,d.visit_mask,d.rate_mask))
            or d.valid.dtype.kind != 'b' or not np.isfinite(d.xyz).all()
            or not np.isfinite(d.elapsed).all() or np.any(d.elapsed < 0)
            or np.any(d.valid != (d.flags == 0))
            or np.any(d.valid & (d.elapsed > DEADLINE))):
        raise ValueError("inconsistent decision record")
    s = np.asarray(truth_s, float)
    y = np.asarray(truth_xyz, float)
    if (s.ndim != 1 or len(s)<2 or y.shape != (len(s),3)
            or not np.isfinite(s).all() or not np.isfinite(y).all()
            or not np.all(np.diff(s)>0.) or t[0]<s[0] or t[-1]>s[-1]):
        raise ValueError("truth does not cover the fixed window")
    target = np.column_stack([np.interp(t,s,col) for col in y.T])
    diff = d.xyz[:,offsets,:]-target[None,:,:]
    z = diff[:,:,2]
    mse = np.mean(diff*diff, axis=1)
    rz, rall = np.sqrt(mse[:,2]), np.sqrt(mse.sum(axis=1))
    rxy = np.sqrt(mse[:,:2].sum(axis=1))
    z_ok = d.valid & (rz <= 1.)
    xyz_ok = d.valid & (rall <= 12.)
    mask = lambda a: np.where(d.valid, a, -1.)
    return np.column_stack((z_ok & xyz_ok, z_ok, xyz_ok, d.valid, mask(rz),
                            mask(rall), mask(rxy), mask(abs(z).max(axis=1)),
                            mask(z.mean(axis=1)), np.where(d.valid,np.minimum(rz,1.),1.),
                            np.where(d.valid,np.minimum(rall,12.),12.), d.elapsed,
                            d.flags, d.visit_mask, d.rate_mask))
