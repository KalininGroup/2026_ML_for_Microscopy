"""Optional fail-closed precondition for a batch of Study 05 raster commands.

Call at the forecast boundary after checking that 'paid' is the actual read
ledger. This checks release times, successful fit ordinals and rate support.
It cannot authenticate the provenance of arrays or prevent arbitrary I/O.
"""
import math
from operator import index


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _ticks(values):
    return tuple(index(i) for i in values)


def _release(visit):
    # Two seconds to the marker, four seconds per full map, two seconds back,
    # one additional second to make the result usable at an integer command.
    expected = math.ceil(visit.start + 5 + 4 * len(visit.rows)/31 + visit.extra - 1.e-10)
    _need(index(visit.release) == expected, "Marker release does not match its paid duration")
    return expected


def require_prefix(seq, paid, now, centers, ordinal, rates=None, *, stop=264):
    """Validate before a position-only or rate-assisted update. Raises on error."""
    ticks = _ticks(now)
    _need(ticks and ticks == tuple(range(ticks[0], ticks[-1] + 1))
          and 96 <= ticks[0] <= ticks[-1] < stop, "Invalid command ticks")
    first, last = ticks[0], ticks[-1]
    n = len(paid)
    _need(n and tuple(paid) == tuple(seq[:n]), "Read ledger is not the scheduled prefix")
    releases = tuple(_release(v) for v in paid)
    _need(max(releases) <= first, "A paid marker is still unreleased")
    _need(n == len(seq) or last < _release(seq[n]), "Batch spans another marker release")
    order = _ticks(ordinal)
    _need(len(centers) == len(order) and tuple(sorted(set(order))) == order
          and all(0 <= j < n for j in order), "Wrong successful-visit ordinals")
    _need(rates is None or len(rates) == len(order), "Wrong number of rate entries")
    for i, j in enumerate(order):
        v = paid[j]
        center = v.start + 2 + 2 * len(v.rows)/31 + getattr(v, "hiatus", 0)/2
        _need(abs(centers[i] - center) < 1.e-8, "Position from the wrong visit")
        if rates is None or rates[i] is None:
            continue
        rate = rates[i]
        _need(abs(rate.center - center) < 1.e-8 and index(rate.release) == releases[j],
              "Rate from the wrong visit")
        sample_count = 31 * len(v.rows)
        start = math.floor(v.start + 2 + 2/961)
        end = math.floor(v.start + 2 + (sample_count - .5) * 4/961 + getattr(v, "hiatus", 0)) + 1
        _need(_ticks(rate.ticks) == tuple(range(start, end + 1))
              and len(rate.weights) == end - start + 1 and end < releases[j],
              "Rate support outside the paid patch")


def sensor_prefix(y, tick):
    """Supply a detached, read-only temperature prefix for a one-time decision."""
    t = index(tick)
    _need(t >= 1 and y.ndim == 2 and len(y) >= t and y.shape[1] == 4,
          "Four-channel sensor history through tick-1 required")
    x = y[:t].copy(order="C")
    x.setflags(write=False)
    return x
