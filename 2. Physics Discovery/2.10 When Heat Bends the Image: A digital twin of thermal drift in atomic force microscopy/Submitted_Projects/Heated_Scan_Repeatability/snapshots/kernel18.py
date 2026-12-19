"""Program-only and screened forward bounds for a cold repeat.

The public cooling clock scales all rates and the drive by one multiplier.
The source and the 18 mechanical coefficients each have a +/-5% box.
Output at wait w bounds every exposure at and after w + FIRST. No fitted
parameter, de-lagging, inverse mode estimate or assessment data is used.
"""
from types import SimpleNamespace
import numpy as np
from scipy.signal import lfilter

FIRST = 96. + .525/128.
_END = 1800
_LOW, _HIGH, _BOX = .95, 1.05, .05
_STEP = 4
_TAIL = 2048
_LAGS = (1.2, 1.9, 2.6, 3.3)
_K_PAD = 2.e-8
_NM_PAD = 2.e-7


def _weights(x):
    """Coefficients of the two endpoints in a linearly forced interval."""
    h = -np.expm1(-x)/x
    w1 = (1.-h)/x
    return h-w1, w1


def _ramp_response(gamma, r, drive, corners, horizon):
    """Forward thermometer response to a unit ramp after each heater knot."""
    decay = gamma[:, None]*r
    alpha = np.exp(-decay)
    w0, w1 = _weights(decay)
    first = gamma[:, None]*drive*w1
    rest = gamma[:, None]*drive*(w0+alpha*w1)
    age = np.arange(horizon, dtype=float)
    out = np.empty((horizon+1, len(gamma), 4))
    # A heater knot of unit value contributes at lag zero and then decays.
    # Integrating the impulse twice gives the response to [0,1,2,...].
    for j in range(len(gamma)):
        signal = np.empty((horizon, 4))
        signal[0] = first[j] @ corners
        signal[1:] = np.exp(-age[:-1, None]*decay[j]) @ (rest[j, :, None]*corners)
        for i, lag in enumerate(_LAGS):
            rho = np.exp(-1./lag)
            signal[:, i] = lfilter([1.-rho], [1., -rho], signal[:, i])
        out[0, j, :] = 0.
        out[1:, j, :] = signal.cumsum(axis=0).cumsum(axis=0)
    return out


def prepare(m, *, bins=20, max_programme_s=2048):
    """Prepare once from the public nominal cool16 setup dictionary."""
    U, r, D, A = (np.asarray(m[k], float) for k in ('U', 'r', 'D', 'A'))
    source = np.asarray(m['n'].S, float)
    ids = np.asarray(m['ids'], int)
    if (U.shape != (40, 40) or r.shape != (40,) or D.shape != (40, 6)
            or A.shape != (6, 3) or source.shape != (40,)
            or tuple(ids) != (0, 8, 27, 35) or np.any(r <= 0.)
            or np.any(np.diff(r) <= 0.) or np.any(source < 0.)
            or not all(np.isfinite(x).all() for x in (U, r, D, A, source))
            or not np.allclose(D @ A, m['n'].P, atol=1.e-12, rtol=0.)
            or int(bins) != bins or bins < 1 or int(max_programme_s) != max_programme_s
            or max_programme_s < 1):
        raise ValueError("Expected the public 40-mode network, six loads and four ordered corners")
    gamma = np.linspace(_LOW, _HIGH, int(bins)+1)
    b = U.T @ source
    width = np.abs(U).T @ source
    modes = U.T @ D
    xyz = modes @ A
    loads = np.column_stack((modes, xyz))
    # Bound all possible source coefficients independently in each mode.
    # A second bound below recovers cancellation when the first mode dominates.
    nominal = b[:, None]*loads
    variation = _BOX*width[:, None]*np.abs(loads)
    live = source > 0.
    root = U[live, 0]
    if not (np.all(root > 1.e-12) or np.all(root < -1.e-12)):
        raise ValueError("Expected a sign-definite first mode on heated sites")
    ratio = np.max(np.abs(U[live]/root[:, None]), axis=0)
    excess = ratio[:, None]*np.abs(loads)
    excess[0] *= -1.
    # Per-mode norm bound for curvature and the infinite tail only.
    ceiling = (np.abs(b)+_BOX*width)*np.linalg.norm(
        np.abs(xyz)+_BOX*np.abs(modes) @ np.abs(A), axis=1)
    clock = gamma[:, None]*r
    projection = np.column_stack((nominal, variation, excess))
    grid = FIRST+np.arange(0, _TAIL+1, _STEP)
    decay = np.exp(-clock[:, None, :]*grid[None, :, None])

    # Twice differentiating gamma*exp(-gamma*r*t) gives opposite lobes.
    # For nonnegative bounded heating either integrated lobe has mass at
    # most 4*exp(-2)/(gamma^2*r). At later times the positive tail shrinks.
    interp = np.max(np.diff(gamma))**2/(8.*_LOW**2)
    q = np.maximum(2., _LOW*(FIRST+np.arange(_END+1)[:, None])*r)
    rate_pad = interp*((q*q*np.exp(-q)) @ (ceiling/r))
    corners = U[ids].T
    temp_pad = interp*(4.*np.exp(-2.)) * ((np.abs(b)/r) @ np.abs(corners))
    table = _ramp_response(gamma, r, b, corners, int(max_programme_s)+_END)
    return SimpleNamespace(gamma=gamma, clock=clock, Aerr=_BOX*np.abs(A),
                           root_mass=width[0], projection=projection, ceiling=ceiling,
                           decay=decay, rate_pad=rate_pad, temp_pad=temp_pad,
                           table=table, maximum=int(max_programme_s))


def _knots(g, knots):
    p = np.asarray(knots, float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2
            or not np.isfinite(p).all() or p[0, 0] != 0. or p[-1, 0] > g.maximum
            or np.any(np.diff(p[:, 0]) <= 0.) or np.any(p[:, 0] != np.floor(p[:, 0]))
            or p[0, 1] != 0. or p[-1, 1] != 0. or p[:, 1].min() < 0.):
        raise ValueError("Need a cold-to-ambient nonnegative heater programme on integer knots")
    return p


def _nodes(g, p, count):
    """All-future displacement upper bound per fixed rate node and wait."""
    s, u = p.T
    dt = np.diff(s)
    x = g.clock[..., None]
    left, right = _weights(x*dt)
    integrals = np.sum(np.exp(-x*(s[-1]-s[1:]))*dt*
                       (left*u[:-1]+right*u[1:]), axis=-1)
    profile = g.decay*(g.gamma[:, None, None]*integrals[:, None, :])
    projected = profile @ g.projection
    center = np.abs(projected[:, :, :9])
    radius = projected[:, :, 9:18]
    # Split uncertain coefficients by their sign relative to the slow mode.
    # Opposite-sign mass can contribute twice its size beyond the net sum.
    opposite = g.root_mass*np.maximum(projected[:, :, 18:], 0.)
    amp = center + np.minimum(radius, _BOX*(center+2.*opposite))
    largest = amp[:, :, 6:] + amp[:, :, :6] @ g.Aerr
    norm = np.sqrt(np.sum(largest*largest, axis=2))

    # Bound every intervening time by a chord plus a second-derivative
    # remainder. At the last knot, switch to a monotone absolute tail.
    dd = np.einsum('btj,bj->bt', profile, g.clock**2*g.ceiling)
    slack = dd[:, :-1]*(_STEP**2/8.)
    segments = np.empty_like(norm)
    segments[:, :-1] = np.maximum(norm[:, :-1], norm[:, 1:])+slack
    segments[:, -1] = profile[:, -1] @ g.ceiling
    future = np.maximum.accumulate(segments[:, ::-1], axis=1)[:, ::-1]
    j, rem = np.divmod(np.arange(count), _STEP)
    a, b = norm[:, j], norm[:, j+1]
    partial = np.maximum(b, a+(b-a)*(rem/_STEP))+slack[:, j]
    return np.maximum(partial, future[:, j+1]).T


def _bins(g, p, count):
    node = _nodes(g, p, count)
    envelope = np.maximum(node[:, 1:], node[:, :-1])
    envelope += p[:, 1].max()*g.rate_pad[:count, None]
    return envelope*(1.+2.e-10)+_NM_PAD


def command(g, knots, count=1801):
    """Signed command-only comparison, independent of all thermometer data."""
    if not 1 <= count <= _END+1 or int(count) != count:
        raise ValueError("Count must include wait zero and stop by 1800 s")
    return _bins(g, _knots(g, knots), int(count)).max(1)


def _temperatures(g, p, count):
    # Decompose the entire completed programme into slope changes, then
    # shift and sum the precomputed 1 Hz lagged corner ramp responses.
    slope = np.diff(p[:, 1])/np.diff(p[:, 0])
    jumps = np.diff(slope, prepend=0., append=0.)
    ages = (p[-1, 0]-p[:, 0]).astype(int)
    T = np.zeros((count, len(g.gamma), 4))
    for jump, age in zip(jumps, ages):
        T += jump*g.table[age:age+count]
    return T


def predict(g, knots, readings, baseline, error_K=.001, *, details=False):
    """Bound nm at waits 0 through len(readings)-1. Smaller is cooler.

    error_K bounds the baseline-subtracted error simultaneously for all
    supplied ticks and channels. A contradiction or malformed reading
    returns +inf from the first affected tick. No future sensor enters.
    """
    p = _knots(g, knots)
    y, base = np.asarray(readings, float), np.asarray(baseline, float)
    err = np.broadcast_to(np.asarray(error_K, float), (4,))
    if (y.ndim != 2 or y.shape[1] != 4 or not 1 <= len(y) <= _END+1
            or base.shape != (4,) or not np.isfinite(base).all()
            or not np.isfinite(err).all() or np.any(err < 0.)):
        raise ValueError("Expected 1 Hz readings, four baselines, and an absolute error bound")
    n = len(y)
    bins = _bins(g, p, n)
    T = _temperatures(g, p, n)
    margin = p[:, 1].max()*g.temp_pad+_K_PAD
    # Positivity of the forward heat response bounds ALL spatial source
    # perturbations by 0.95 and 1.05 times the nominal-source prediction.
    # A whole bin must be incompatible before it can be discarded.
    low = (1.-_BOX)*np.maximum(0., np.minimum(T[:, :-1], T[:, 1:])-margin)
    high = (1.+_BOX)*(np.maximum(T[:, :-1], T[:, 1:])+margin)
    rise = (y-base)[:, None, :]
    compatible = np.all((low <= rise+err) & (high >= rise-err), axis=2)
    keep = np.logical_and.accumulate(compatible, axis=0)
    possible = np.any(keep, axis=1)
    upper = np.max(bins, axis=1, where=keep, initial=0.)
    upper[~possible] = np.inf
    if details:
        return dict(command=bins.max(1), screened=upper,
                    surviving_bins=keep.sum(1), conflict=~possible)
    return upper
