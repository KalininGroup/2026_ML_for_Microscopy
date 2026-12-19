"""Causal empirical release scores in nm for the four-corner rescan model.

Only fit sees setup peak labels. Prediction uses the completed heating
programme, the public nominal apparatus and readings through the current
tick. Neither score is a certified upper bound. A separate calibration
must set the release cutoffs on independent complete histories.
"""
from functools import lru_cache
import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal import lfilter

SCORES = ("ridge16", "physics16")
_TICKS = 1801
_START = 96. + .525/128.
_LAGS = (1.2, 1.9, 2.6, 3.3)
_FLOOR = 1.e-10
_RIDGE = .01
_RATE_HALF = .05
_SENSITIVITY_RIDGE = .01
_FEATURES = 13


def _description(m):
    """Only public nominal parameters, with four corner and three XYZ gains."""
    U = np.asarray(m["U"], float)
    corners = U[np.asarray(m["ids"], int)].T
    xyz = U.T @ np.asarray(m["n"].P, float)
    data = np.column_stack((m["r"], m["b"], corners, xyz))
    if (data.shape[1] != 9 or not np.isfinite(data).all() or (data[:, 0] <= 0).any()):
        raise ValueError("Need positive nominal modes, four corners, and three XYZ loads")
    return np.ascontiguousarray(data, dtype=np.float64).tobytes()


@lru_cache(maxsize=1)
def _kernel(description, nfft):
    """Unit-knot impulse response at nominal, slow and fast cooling rates.

    With one-second linearly interpolated input v, a single mode evolves
    as z[k] = a z[k-1] + b (w0 v[k-1] + w1 v[k]). Its unit-knot impulse
    is b*w1 at lag zero and b*(w0+a*w1)*a**(j-1) at positive lags j.
    """
    model = np.frombuffer(description, dtype=np.float64).reshape(-1, 9)
    t = np.arange(nfft-1, dtype=float)
    h = np.empty((3, 7, nfft))
    for j, multiplier in enumerate((1., 1.-_RATE_HALF, 1.+_RATE_HALF)):
        r = model[:, 0]*multiplier
        b = model[:, 1]*multiplier
        a = np.exp(-r)
        total = -np.expm1(-r)/r
        w1 = (1.-total)/r
        w0 = total-w1
        gains = model[:, 2:].copy()
        gains[:, 4:] *= np.exp(-_START*r)[:, None]
        h[j, :, 0] = (b*w1) @ gains
        h[j, :, 1:] = (gains.T*(b*(w0+a*w1))) @ np.exp(-r[:, None]*t)
        for i, tau in enumerate(_LAGS):
            rho = np.exp(-1./tau)
            h[j, i] = lfilter([1.-rho], [1., -rho], h[j, i])
    out = rfft(h, axis=-1, workers=1)
    out.flags.writeable = False
    return out


def _reference(m, knots, count):
    p = np.asarray(knots, float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
            or np.any(np.diff(p[:, 0]) <= 0.) or p[0, 0] != 0.
            or p[-1, 0] != int(p[-1, 0]) or p[0, 1] != 0. or p[-1, 1] != 0.):
        raise ValueError("Provide a completed cold-start programme ending at zero heat")
    end = int(p[-1, 0])
    # Use the same transform size irrespective of the released prefix.
    # Circular wrap affects only indices < end, which are never retained.
    nfft = 3072
    while nfft < end+_TICKS:
        nfft *= 2
    impulse = _kernel(_description(m), nfft)
    heater = np.interp(np.arange(end+1), p[:, 0], p[:, 1])
    drive = rfft(heater, n=nfft, workers=1)
    out = irfft(impulse*drive, n=nfft, axis=-1, workers=1)
    return out[:, :, end:end+count]


def _change(a, lag):
    """lag times the trailing one-second log rate, padding with tick zero."""
    out = np.empty_like(a)
    out[:, :lag] = a[:, :lag]-a[:, :1]
    out[:, lag:] = a[:, lag:]-a[:, :-lag]
    return out


def _values(m, knots, readings, baseline, nominal, physical):
    y = np.asarray(readings, float)
    y0 = np.asarray(baseline, float)
    if (y.ndim != 2 or y.shape[1] != 4 or not 1 <= len(y) <= _TICKS
            or y0.shape != (4,) or not np.isfinite(y0).all()
            or not np.isfinite(y).all()):
        raise ValueError("Need a finite [ticks,4] thermometer prefix and [4] cold baseline")
    n = len(y)
    public = _reference(m, knots, n)
    predicted = np.log(np.maximum(public[:, :4], _FLOOR))
    first = np.log(np.maximum(np.sqrt(np.sum(public[:, 4:]**2, axis=1)), _FLOOR))
    features = np.empty((_FEATURES, n))
    if nominal is None:
        features[0] = first[0]
    else:
        peak = np.asarray(nominal, float)
        if (peak.ndim != 1 or len(peak) < n or not np.isfinite(peak[:n]).all()
                or (peak[:n] < 0).any()):
            raise ValueError("Public nominal peak must cover the supplied prefix")
        features[0] = np.log(np.maximum(peak[:n], _FLOOR))
    ratio = np.log(np.maximum((y-y0).T, _FLOOR))-predicted[0]
    features[1:5] = ratio
    features[5:9] = _change(ratio, 30)
    features[9:13] = _change(ratio, 60)
    if not physical:
        return features, None

    # Fit the local approximation log(T/T0) = gain + sensitivity * rate.
    # Profile out the common gain at each tick. Trailing differences
    # cancel that nuisance as well. No fitted displacement label enters.
    sensitivity = (predicted[2]-predicted[1])/(2.*_RATE_HALF)
    response = (first[2]-first[1])/(2.*_RATE_HALF)
    mean_s, mean_y = sensitivity.mean(0), ratio.mean(0)
    z = sensitivity-mean_s
    numerator = np.sum(z*(ratio-mean_y), axis=0)
    denominator = np.sum(z*z, axis=0)+_SENSITIVITY_RIDGE
    for lag, values in ((30, features[5:9]), (60, features[9:13])):
        z = _change(sensitivity, lag)
        numerator += np.sum(z*values, axis=0)
        denominator += np.sum(z*z, axis=0)
    rate = np.clip(numerator/denominator, -_RATE_HALF, _RATE_HALF)
    return features, mean_y+(response-mean_s)*rate


def fit(m, records):
    """Return numeric ridge coefficients. Consume setup records once.

    A record is (knots, readings, baseline, peak_path[, nominal_path]).
    peak_path is the setup target in nm. nominal_path, if supplied, must
    be derived entirely from the public apparatus and programme.
    """
    count = 0
    mean = np.zeros(_FEATURES+1)
    moment = np.zeros((_FEATURES+1, _FEATURES+1))
    for record in records:
        if len(record) not in (4, 5):
            raise ValueError("Setup needs a four- or five-element record")
        knots, readings, baseline, target = record[:4]
        nominal = record[4] if len(record) == 5 else None
        x, _ = _values(m, knots, readings, baseline, nominal, False)
        peak = np.asarray(target, float)
        if (peak.shape != (x.shape[1],) or not np.isfinite(peak).all()
                or (peak < 0.).any()):
            raise ValueError("Missing or invalid setup peak labels")
        residual = np.log(np.maximum(peak, _FLOOR))-x[0]
        design = np.vstack((x, residual))
        # Equal mass per history, emphasizing nominal peaks near the public
        # 1 nm operating criterion. The weighting uses no observed crossing.
        log_w = -.5*(x[0]/.8)**2
        weights = np.exp(log_w-log_w.max())
        weights /= weights.sum()
        mean += design @ weights
        moment += (design*weights) @ design.T
        count += 1
    if not count:
        raise ValueError("Need setup histories")
    mean /= count
    cov = moment/count-np.outer(mean, mean)
    sd = np.sqrt(np.maximum(np.diag(cov)[:-1], 0.))
    sd[sd < 1.e-8] = 1.
    gram = cov[:-1, :-1]/sd[:, None]/sd[None, :]
    coef = np.linalg.solve(gram+_RIDGE*np.eye(_FEATURES), cov[:-1, -1]/sd)/sd
    return {"coef": coef, "intercept": np.asarray(mean[-1]-coef @ mean[:-1]),
            "histories": np.asarray(count)}


def predict(m, knots, readings, baseline, fit, nominal=None):
    """Return ridge16 and physics16 score arrays in nm. Smaller means cooler.

    The output length equals the number of supplied readings. Only tick t
    and earlier thermometer values affect score[t]. Supply the same nominal
    convention in setup and use. Never pass a measured assessment peak.
    """
    x, physics = _values(m, knots, readings, baseline, nominal, True)
    coef = np.asarray(fit["coef"], float)
    if coef.shape != (_FEATURES,) or not np.isfinite(coef).all():
        raise ValueError("Invalid ridge predictor")
    learned = float(fit["intercept"])+coef @ x
    # Bound extrapolation far outside the nominal operating regime.
    limit = np.log(4.)
    return {name: np.exp(x[0]+np.clip(residual, -limit, limit))
            for name, residual in zip(SCORES, (learned, physics))}
