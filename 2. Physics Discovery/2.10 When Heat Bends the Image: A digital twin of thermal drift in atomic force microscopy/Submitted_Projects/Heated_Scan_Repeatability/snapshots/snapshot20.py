"""Reported-epochs-only version of the simple19 forward certificate.

Each report has only the selected physical thermometer channels. The
thermometers keep their original 1 Hz filters even between reports.
The only observations accepted here are the cold baseline and the rows
of reports at the declared epochs. No hidden values are reconstructed.
"""
import numpy as np
import kernel18
import simple19

PLANS = ("eight", "anchor")
_C = .05
_COOL = {
    2: (20, 95),
    3: (10, 50, 120),
    4: (10, 35, 70, 150),
    5: (4, 20, 50, 95, 180),
    6: (4, 10, 20, 50, 95, 180),
    7: (4, 10, 20, 35, 50, 95, 180),
}


def epochs(knots, plan="eight"):
    """Strictly increasing positive integer report times since heating began.

    Tick zero is always supplied separately as the cold baseline. The plan
    depends solely on the completed public heater programme.
    """
    p = np.asarray(knots, float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
            or np.any(p[:, 0] != np.floor(p[:, 0])) or np.any(np.diff(p[:, 0]) <= 0.)
            or p[0, 0] != 0. or p[0, 1] != 0. or p[-1, 1] != 0. or p[:, 1].min() < 0.):
        raise ValueError("Expected an integer-second nonnegative programme from and to ambient")
    time, _, snap, pivot = simple19._programme(p)
    anchors = snap[snap > 0]
    if plan == "anchor":
        return anchors
    if plan != "eight":
        raise ValueError("Plan must be eight or anchor")
    end = int(time[-1])
    selected = {end, pivot}
    hot = np.flatnonzero(p[:, 1] > 0.)
    if len(hot):
        j = int(np.searchsorted(time, pivot))
        i = j
        while i > 0 and p[i-1, 1] == p[j, 1]:
            i -= 1
        # First and last maximum of this plateau, first following return
        # to ambient, and the final return if a different pulse follows.
        ret = j+1+int(np.flatnonzero(p[j+1:, 1] == 0.)[0])
        final = int(time[hot[-1]+1])
        selected.update((int(time[i]), int(time[ret]), final))
        # This is a genuine checkpoint only when the last rest is one
        # uninterrupted knot interval and lasts at least thirty seconds.
        if end-final >= 30 and time[-2] == final:
            selected.add((final+end)//2)
    selected.update(end+d for d in _COOL[8-len(selected)])
    out = np.asarray(sorted(selected), dtype=int)
    if len(out) != 8 or not np.isin(out, anchors).all():
        raise ValueError("The supplied simple19 checkpoint convention has changed")
    return out


def _constraints(g, p, indices, rise, error, channels):
    """Return one compatible-bin mask and one source cap per observed row."""
    time, jumps, _, pivot = simple19._programme(p)
    count = len(indices)
    rates = len(g.core.gamma)
    kernels = np.zeros((count, rates, len(channels), len(g.root)))
    nominal = np.zeros((count, rates, len(channels)))
    for start, delta in zip(time, jumps):
        age = np.maximum(indices-start, 0)
        # Tables are public model responses. Restrict both the measured
        # comparisons and the response coefficients to the supplied probes.
        kernels += delta*g.table[age[:, None], :, channels[None, :], :].swapaxes(1, 2)
        nominal += delta*g.core.table[age[:, None], :, channels[None, :]].swapaxes(1, 2)
    # Single-report absolute envelope. Interpolation remainder, positivity
    # of the forward filter, and source tolerance are retained.
    maximum = p[:, 1].max()
    pad = g.core.temp_pad[channels]*maximum + simple19._TEMP_PAD
    lower = (1.-_C)*np.maximum(0., np.minimum(nominal[:, :-1], nominal[:, 1:])-pad)
    upper = (1.+_C)*(np.maximum(nominal[:, :-1], nominal[:, 1:])+pad)
    y = rise[:, None, :]
    tol = error+simple19._READ_PAD
    good = np.all((lower <= y+tol) & (upper >= y-tol), axis=2)
    # A comparison may use a pivot only if that exact row was reported.
    ref = int(np.searchsorted(indices, pivot))
    paired = ref < count and indices[ref] == pivot
    mean = kernels.sum(axis=-1)
    pad = g.remainder[channels]*maximum+simple19._TEMP_PAD
    if paired:
        h = np.maximum(0., .5*(mean[:, :-1]+mean[:, 1:]))
        denom = np.maximum(h+h[ref], 1.e-12)
        a, b = h[ref]/denom, h/denom
        observed = a*y-b*y[ref]
        lo, hi = np.inf, -np.inf
    # Each observed channel separately bounds the slowest source amplitude.
    d = np.maximum(1.e-7, np.minimum(mean[:, :-1], mean[:, 1:]))
    extra = -np.inf
    for sl in (slice(None, -1), slice(1, None)):
        kernel, base = kernels[:, sl], mean[:, sl]
        if paired:
            contrast = a[..., None]*kernel-b[..., None]*kernel[ref]
            center = a*base-b*base[ref]
            radius = _C*np.abs(contrast).sum(axis=-1)
            lo = np.minimum(lo, center-radius)
            hi = np.maximum(hi, center+radius)
        cost = _C*np.abs(d[..., None]*g.root-kernel).sum(axis=-1)
        extra = np.maximum(extra, cost-base)
    if paired:
        good &= np.all((observed+error+pad >= lo) & (observed-error-pad <= hi), axis=2)
    cap = 1.+(y+error+pad+extra)/d
    return good, np.clip(cap.min(axis=2), 1.-_C, 1.+_C)


def predict(g, knots, indices, reports, baseline, error_K=.001, plan="eight",
            last=1800, *, bounds=None, channels=(0, 1, 2, 3)):
    """Return upper nm for waits 0..last using only already reported rows.

    g = simple19.prepare(m). Optional bounds must be the public, data-free
    simple19._bounds(g.core, p, n) for this exact programme and n>=last+1.
    indices is a sorted subset of epochs(knots, plan), and reports has
    shape (len(indices), len(channels)). Physical labels 0,1,2,3 refer to
    SW, SE, NW and NE. Baseline and per-probe errors use the same channel
    order as the reports. If the pivot was omitted the temporal contrasts
    are disabled. A nonfinite report or empty support gives +inf from that
    time onward. error_K bounds the difference from the cold baseline.
    """
    p = kernel18._knots(g.core, knots)
    if int(last) != last or not 0 <= last <= kernel18._END:
        raise ValueError("Expected an integer final wait in 0..1800")
    n, end = int(last)+1, int(p[-1, 0])
    t = np.asarray(indices)
    y = np.asarray(reports, float)
    cold = np.asarray(baseline, float)
    channels = np.asarray(channels)
    if (channels.ndim != 1 or channels.dtype.kind not in 'iu' or not len(channels)
            or len(np.unique(channels)) != len(channels)
            or np.any(channels < 0) or np.any(channels > 3)):
        raise ValueError("Need distinct physical channel labels from 0 through 3")
    error = np.broadcast_to(np.asarray(error_K, float), (len(channels),))
    allowed = epochs(p, plan)
    if (t.ndim != 1 or (t.size and t.dtype.kind not in 'iu')
            or y.shape != (len(t), len(channels)) or not np.isin(t, allowed).all()
            or np.any(t[1:] <= t[:-1]) or cold.shape != (len(channels),)
            or not np.isfinite(cold).all() or not np.isfinite(error).all()
            or np.any(error < 0.)):
        raise ValueError("Need ordered planned reports, matching baselines and nonnegative tolerances")
    size = int(np.searchsorted(t, end+n))
    t = t[:size].astype(int, copy=False)
    rise = y[:size]-cold
    bins = len(g.core.gamma)-1
    # Index zero carries the unconditioned physical box. Additional rows
    # correspond one-to-one to the actual observations supplied.
    keep = np.ones((size+1, bins), dtype=bool)
    cap = np.full((size+1, bins), 1.+_C)
    if size:
        bad = ~np.isfinite(rise).all(axis=1)
        rise[bad] = 0.
        good, limit = _constraints(g, p, t, rise, error, channels)
        good[bad] = False
        keep[1:] = np.logical_and.accumulate(good, axis=0)
        cap[1:] = np.minimum.accumulate(limit, axis=0)
    slots = np.searchsorted(t, end+np.arange(n), side='right')
    if bounds is None:
        bounds = simple19._bounds(g.core, p, n)
    full, low, high = (np.asarray(v, float)[:n] for v in bounds)
    if any(b.shape != (n, bins) for b in (full, low, high)):
        raise ValueError("Cached public bounds must cover every requested wait and rate bin")
    weight = np.clip((cap[slots]-(1.-_C))/(2.*_C), 0., 1.)
    tighter = np.minimum(np.maximum(low, high), low+weight*np.maximum(high-low, 0.))
    return simple19._maximum(np.minimum(full, tighter), keep[slots])
