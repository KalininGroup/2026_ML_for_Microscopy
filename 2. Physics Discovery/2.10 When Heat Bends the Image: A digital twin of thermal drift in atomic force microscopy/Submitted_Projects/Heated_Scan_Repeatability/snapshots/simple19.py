"""Causal all-history thermometer screen for the public cool16 apparatus.

Compare an absolute temperature envelope, single-probe temporal ratios and
a one-probe source-amplitude bound. Neither reversing a lag filter nor
estimating the device's 36 individual sources is required. See METHOD.md.
"""
from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter
import kernel18 as k18

_C = .05
_TEMP_PAD = 1.e-7
_READ_PAD = 1.e-12
_POST = np.array([0, 4, 10, 20, 35, 50, 70, 95, 120, 150, 180, 220, 260,
                  320, 400, 500, 620, 760])


def _source_table(clock, gamma, corners, sites, horizon):
    """Response of each thermometer to each source under a unit heater ramp."""
    l, r = k18._weights(clock)
    decay = np.exp(-clock)
    table = np.zeros((horizon+1, len(gamma), 4, sites.shape[1]))
    age = np.arange(horizon-1, dtype=float)
    for j, rate in enumerate(clock):
        impulse = np.empty((horizon, len(rate)))
        impulse[0] = gamma[j]*r[j]
        impulse[1:] = (gamma[j]*(l[j]+decay[j]*r[j]) *
                       np.exp(-age[:, None]*rate))
        for i, tau in enumerate(k18._LAGS):
            rho = np.exp(-1./tau)
            filtered = lfilter([1.-rho], [1., -rho], impulse, axis=0)
            ramp = filtered.cumsum(0).cumsum(0)
            table[1:, j, i] = ramp @ (corners[i, :, None]*sites)
    table.flags.writeable = False
    return table


def prepare(m, *, bins=20, max_programme_s=1024):
    """Prepare once. m is the public nominal network and six-load map."""
    core = k18.prepare(m, bins=bins, max_programme_s=max_programme_s)
    U = np.asarray(m['U'], float)
    rate = np.asarray(m['r'], float)
    source = np.asarray(m['n'].S, float)
    sites = U[source > 0.].T*source[source > 0.]
    root = np.abs(sites[0])/core.root_mass
    corners = U[np.asarray(m['ids'], int)]
    # The rate-interpolation remainder must hold for every spatial source
    # perturbation, even for a contrast with opposite temporal signs.
    bound = np.abs(sites.sum(axis=1)) + _C*np.abs(sites).sum(axis=1)
    rem = (np.max(np.diff(core.gamma))**2/(8.*k18._LOW**2) *
           4.*np.exp(-2.)*(np.abs(corners) @ (bound/rate)))
    table = _source_table(core.clock, core.gamma, corners, sites,
                          core.maximum+int(_POST[-1]))
    return SimpleNamespace(core=core, root=root, remainder=rem, table=table)


def _programme(p):
    time = p[:, 0].astype(int)
    jumps = np.diff(np.diff(p[:, 1])/np.diff(time), prepend=0., append=0.)
    pivot = time[len(time)-1-np.argmax(p[::-1, 1])]
    # At release zero the entire forced history is already observed.
    # Post-programme checkpoints do not depend on supplied prefix length.
    mids = (time[:-1]+time[1:])//2
    early = np.array([2, 4, 8, 12, 20, 32])
    snap = np.unique(np.concatenate((time, mids, early[early < time[-1]], time[-1]+_POST)))
    return time, jumps, snap, int(pivot)


def _absolute(c, p, time, jumps, rise, err):
    """Every 1 Hz reading from baseline through the latest release."""
    n = len(rise)
    net = np.zeros((n, len(c.gamma), 4))
    for start, delta in zip(time, jumps):
        net[start:] += delta*c.table[:n-start]
    pad = c.temp_pad*p[:, 1].max()+_TEMP_PAD
    low = (1.-_C)*np.maximum(0., np.minimum(net[:, :-1], net[:, 1:])-pad)
    high = (1.+_C)*(np.maximum(net[:, :-1], net[:, 1:])+pad)
    # The nonnegative lower bound clips away the kernel pad at cold zero.
    # Subtracting a stored cold value can move a reading exactly at -err
    # a few ulps below that boundary. Round out the observed interval too.
    tolerance = err + _READ_PAD
    match = np.all((low <= rise[:, None, :]+tolerance)
                   & (high >= rise[:, None, :]-tolerance), axis=2)
    return np.logical_and.accumulate(match, axis=0)[time[-1]:]


def _pair(g, p, time, jumps, snap, pivot, rise, err):
    """Pair screens and first-mode amplitude caps. No measured ratios."""
    snap = snap[snap < len(rise)]
    ref = int(np.searchsorted(snap, pivot))
    K = np.zeros((len(snap), len(g.core.gamma), 4, len(g.root)))
    for start, delta in zip(time, jumps):
        K += delta*g.table[np.maximum(snap-start, 0)]
    # Positive weights fixed by the public endpoint predictions. For all
    # endpoints the measured contrast is the same a*y(t)-b*y(pivot).
    mean = K.sum(axis=-1)
    h = np.maximum(0., .5*(mean[:, :-1]+mean[:, 1:]))
    denom = np.maximum(h+h[ref], 1.e-12)
    a, b = h[ref]/denom, h/denom
    y = rise[snap, None, :]
    measured = a*y-b*y[ref]
    pad = g.remainder*p[:, 1].max()+_TEMP_PAD
    # The source normalization is independent of readings. Protect near-zero
    # nominal temperatures without dividing by a measured rise.
    d = np.maximum(1.e-7, np.minimum(mean[:, :-1], mean[:, 1:]))
    lower, upper, extra = np.inf, -np.inf, -np.inf
    for sl in (slice(None, -1), slice(1, None)):
        kernel, base = K[:, sl], mean[:, sl]
        contrast = a[..., None]*kernel - b[..., None]*kernel[ref]
        center = a*base - b*base[ref]
        radius = _C*np.abs(contrast).sum(axis=-1)
        lower = np.minimum(lower, center-radius)
        upper = np.maximum(upper, center+radius)
        # d*alpha = reading + (d*root - kernel) @ unknown_source.
        cost = _C*np.abs(d[..., None]*g.root-kernel).sum(axis=-1)
        extra = np.maximum(extra, cost-base)
    good = np.all((measured+err+pad >= lower) & (measured-err-pad <= upper), axis=2)
    cap = 1.+(y+err+pad+extra)/d
    cap = np.clip(cap.min(axis=2), 1.-_C, 1.+_C)
    slots = np.searchsorted(snap, np.arange(time[-1], len(rise)), side='right')-1
    return (np.logical_and.accumulate(good, axis=0)[slots],
            np.minimum.accumulate(cap, axis=0)[slots])


def _bounds(c, p, n):
    """Evaluate the signed command bound and two fixed root amplitudes.

    Time interpolation and the infinite tail use the same conservative
    remainder for all three bounds. Each endpoint of the root interval is
    bounded independently of the other source projections.
    """
    s, u = p.T
    dt = np.diff(s)
    x = c.clock[..., None]
    left, right = k18._weights(x*dt)
    integral = np.sum(np.exp(-x*(s[-1]-s[1:]))*dt*
                      (left*u[:-1]+right*u[1:]), axis=-1)
    f = c.decay*(c.gamma[:, None, None]*integral[:, None, :])
    proj = f @ c.projection
    signed = proj[:, :, :9]
    center = np.abs(signed)
    radius = proj[:, :, 9:18]
    opp = c.root_mass*np.maximum(proj[:, :, 18:], 0.)
    original = center+np.minimum(radius, _C*(center+2.*opp))
    first = _C*f[:, :, :1]*c.projection[0, :9]
    remaining = np.maximum(0., radius-np.abs(first))
    load = np.stack((original, np.abs(signed-first)+remaining,
                     np.abs(signed+first)+remaining))
    xyz = load[..., 6:] + load[..., :6] @ c.Aerr
    norm = np.sqrt(np.sum(xyz*xyz, axis=-1))
    dd = np.einsum('btj,bj->bt', f, c.clock**2*c.ceiling)
    slack = dd[:, :-1]*(k18._STEP**2/8.)
    segments = np.empty_like(norm)
    segments[..., :-1] = np.maximum(norm[..., :-1], norm[..., 1:])+slack
    segments[..., -1] = f[:, -1] @ c.ceiling
    future = np.maximum.accumulate(segments[..., ::-1], axis=-1)[..., ::-1]
    j, rem = np.divmod(np.arange(n), k18._STEP)
    a, b = norm[:, :, j], norm[:, :, j+1]
    partial = np.maximum(b, a+(b-a)*(rem/k18._STEP))+slack[:, j]
    nodes = np.maximum(partial, future[:, :, j+1]).transpose(0, 2, 1)
    bins = np.maximum(nodes[:, :, :-1], nodes[:, :, 1:])
    bins += u.max()*c.rate_pad[:n, None]
    return bins*(1.+2.e-10)+k18._NM_PAD


def _maximum(values, keep):
    worst = np.max(values, axis=1, where=keep, initial=-np.inf)
    return np.where(np.isfinite(worst), worst, np.inf)


def predict(g, knots, readings, baseline, error_K=.001, details=False):
    """Return upper bounds in nm, starting at wait 0, ending at wait W.

    Row zero is cold, row H is the final heater knot. Supply all H+W+1 rows.
    error_K is an absolute simultaneous bound after cold-baseline subtraction.
    Missing or inconsistent observations fail closed at and after discovery.
    """
    p = k18._knots(g.core, knots)
    time, jumps, snap, pivot = _programme(p)
    y, cold = np.asarray(readings, float), np.asarray(baseline, float)
    e = np.broadcast_to(np.asarray(error_K, float), (4,))
    if (y.ndim != 2 or y.shape[1] != 4 or not 1 <= len(y)-time[-1] <= k18._END+1
            or cold.shape != (4,) or not np.isfinite(cold).all()
            or np.any(e < 0.) or not np.isfinite(e).all()):
        raise ValueError("Supply cold-start readings through the current wait and four baselines")
    n = len(y)-time[-1]
    rise = y-cold
    bad = ~np.isfinite(rise).all(axis=1)
    rise[bad] = 0.
    ordinary = _absolute(g.core, p, time, jumps, rise, e)
    ordinary &= ~np.logical_or.accumulate(bad)[time[-1]:, None]
    compared, cap = _pair(g, p, time, jumps, snap, pivot, rise, e)
    keep = ordinary & compared
    full, at_low, at_high = _bounds(g.core, p, n)
    weight = np.clip((cap-(1.-_C))/(2.*_C), 0., 1.)
    # Isolate the effect of a shared root before applying the sensor cap.
    uncapped = np.maximum(at_low, at_high)
    tighter = np.minimum(uncapped, at_low + weight*np.maximum(at_high-at_low, 0.))
    single = _maximum(np.minimum(full, tighter), keep)
    if not details:
        return single
    return dict(command=full.max(1), envelope=_maximum(full, ordinary),
                ratio=_maximum(full, keep), root_box=_maximum(np.minimum(full, uncapped), keep),
                single=single,
                surviving_bins=keep.sum(axis=1), conflict=~keep.any(axis=1))
