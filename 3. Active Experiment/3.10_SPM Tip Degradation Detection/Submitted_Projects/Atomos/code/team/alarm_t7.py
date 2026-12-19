"""Streaming, causal port of Eryn's T7 line-by-line grating alarm
(notebooks/grating_alarm_check.py). NumPy only.

Per line: z = (trace + retrace) / 2 minus the line's median, 3-px smoothing.
Base = median of smoothed lines 0-96. Rising/falling crossings at the line's own
10/90-percentile midpoint are matched to the base edges; E(y) = max(|median left
shift|, |median right shift|) px (nan -> 0). Output Em(y) = median of E over
lines max(0, y-8)..y.

Gate: at line 96, sample_type(averaged(lines 0-96), pitch) == 'GRATING'.
Non-gratings return 0.0 from line 97 on and do no further work.
Lines < 97 return nan (alarm cannot fire before 103 anyway).
"""
import numpy as np

REF = 97
WIN = 9
_K3 = np.ones(3) / 3


def _crossings(s, mid):
    a = s - mid
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    i = i[(i > 2) & (i < s.size - 3)]
    x = i + a[i] / (a[i] - a[i + 1])
    up = a[i + 1] > a[i]
    return x[up], x[~up]


def _match(x, ref):
    if not x.size or not ref.size:
        return np.nan
    dd = x[:, None] - ref[None, :]
    j = np.argmin(np.abs(dd), 1)
    m = dd[np.arange(x.size), j]
    period = np.median(np.diff(ref)) if ref.size > 2 else 50
    m = m[np.abs(m) < period / 2]
    return np.median(m) if m.size else np.nan


class T7Stream:
    def __init__(self, pitch):
        self.pitch = pitch
        self.y = 0
        self.is_grating = None
        self._t = []          # raw rows 0..96 (for the gate)
        self._r = []
        self._S = []          # smoothed rows 0..96
        self._rr0 = self._ff0 = None
        self._E = []          # last WIN E values

    def _smooth(self, t, r):
        z = (np.asarray(t, dtype=float) + np.asarray(r, dtype=float)) / 2
        z = z - np.median(z)
        return np.convolve(z, _K3, 'same')

    def _edge_E(self, s):
        l, h = np.percentile(s, 10), np.percentile(s, 90)
        rr, ff = _crossings(s, (l + h) / 2)
        a, b = _match(rr, self._rr0), _match(ff, self._ff0)
        return float(np.nanmax([abs(a) if a == a else 0, abs(b) if b == b else 0]))

    def _push(self, e):
        self._E.append(e)
        if len(self._E) > WIN:
            self._E.pop(0)
        return float(np.median(self._E))

    def update(self, row_trace, row_retrace):
        y = self.y
        self.y += 1
        if y < REF:
            self._t.append(np.array(row_trace, dtype=float))
            self._r.append(np.array(row_retrace, dtype=float))
            self._S.append(self._smooth(row_trace, row_retrace))
            if y < REF - 1:
                return np.nan
            # line 96: gate
            from team.shape_tests import averaged, sample_type
            self.is_grating = sample_type(averaged(np.array(self._t), np.array(self._r)),
                                          self.pitch) == 'GRATING'
            self._t = self._r = None
            if self.is_grating:
                S = np.array(self._S)
                base = np.median(S, 0)
                lo, hi = np.percentile(base, 10), np.percentile(base, 90)
                self._rr0, self._ff0 = _crossings(base, (lo + hi) / 2)
                for s in S[REF - WIN:]:
                    self._push(self._edge_E(s))
            self._S = None
            return np.nan
        if not self.is_grating:
            return 0.0
        return self._push(self._edge_E(self._smooth(row_trace, row_retrace)))
