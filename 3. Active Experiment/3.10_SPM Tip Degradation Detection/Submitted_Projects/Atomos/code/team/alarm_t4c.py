"""Streaming, causal port of Eryn's T4c (notebooks/ghost_persist_test.py).

T4c = rate of strong peaks that carry a PARALLEL weaker partner (a copy at a constant signed
distance, followed for >= L consecutive lines), measured over the last W lines, minus the
same rate over the baseline block (lines 0-96). A double tip / debris copy sits at a fixed
offset from its fibre on every line; natural look-alikes drift.

Usage (one call per scan line, y = 0, 1, 2, ...):
    s = T4cStream(pitch)
    v = s.update(row_trace, row_retrace)   # float, np.nan while undefined
NumPy only, deterministic, uses only the current and past lines.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

N_BASE = 97          # baseline block = lines 0..96
FIRST_EVAL = 103     # value only defined from line 103 on
MIN_STRONG = 20      # window and baseline need >= 20 strong peaks


def _peak_list(s, w, P):
    """Eryn's peak_list: local maxima with approximate prominence >= P."""
    n = s.size
    pad = np.pad(s, w, mode='edge')
    win = swv(pad, w + 1)
    prom = s - np.maximum(win[:n].min(1), win[w:w + n].min(1))
    loc = np.zeros(n, bool)
    loc[1:-1] = (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])
    k = np.flatnonzero(loc & (prom >= P))
    return k, prom[k]


class T4cStream:
    def __init__(self, pitch):
        pix = float(pitch)
        self.pix = pix
        self.L = 10 if pix == 1 else 6
        self.XTOL = 12 if pix == 1 else 4
        self.W = 60 if pix == 1 else 30
        self.w = max(int(round(45 / pix)), 3)
        self.dmin, self.dmax = 5 / pix, 45 / pix
        self.y = 0
        # baseline buffers (freed at line 96)
        self._z0 = []        # median-removed rows for noise
        self._s0 = []        # smoothed rows
        self.P = None
        self.Pbig = None
        self.prev = []       # (x_strong, signed d, run length) of previous line
        # ring buffer of per-line counts for the last W lines + running sums
        self._ns_ring = np.zeros(self.W)
        self._np_ring = np.zeros(self.W)
        self._ns_win = 0.0
        self._np_win = 0.0
        self._ns_base = 0.0
        self._np_base = 0.0
        self._base = None

    @staticmethod
    def _prep(row_trace, row_retrace):
        z = (np.asarray(row_trace, float) + np.asarray(row_retrace, float)) / 2
        z = z - np.median(z)
        s = np.convolve(z, np.ones(3) / 3, 'same')
        return z, s

    def _track(self, y, s):
        """Process one line's smoothed row (P, Pbig known); update counts."""
        k, p = _peak_list(s, self.w, self.P)
        cur = []
        ns = 0
        npar = 0
        Pbig, XTOL, L = self.Pbig, self.XTOL, self.L
        for x, pp in zip(k, p):
            if pp < Pbig:
                continue
            ns += 1
            dd = k - x
            m = (p >= 0.2 * pp) & (p <= 0.85 * pp) & (np.abs(dd) >= self.dmin) & (np.abs(dd) <= self.dmax)
            if not m.any():
                continue
            ddm = dd[m]
            dsel = ddm[np.argmin(np.abs(ddm))]
            run_len = 1
            for (x0, d0, n0) in self.prev:
                if abs(x - x0) <= XTOL and abs(dsel - d0) <= 1.5:
                    run_len = n0 + 1
                    break
            cur.append((x, dsel, run_len))
            if run_len >= L:
                npar += 1
        self.prev = cur
        # running window sums (ring buffer of the last W lines)
        i = y % self.W
        self._ns_win += ns - self._ns_ring[i]
        self._np_win += npar - self._np_ring[i]
        self._ns_ring[i] = ns
        self._np_ring[i] = npar
        if y < N_BASE:
            self._ns_base += ns
            self._np_base += npar

    def update(self, row_trace, row_retrace):
        y = self.y
        self.y += 1
        z, s = self._prep(row_trace, row_retrace)
        if self.P is None:
            self._z0.append(z)
            self._s0.append(s)
            if y < N_BASE - 1:
                return np.nan
            # line 96: baseline statistics, then replay lines 0..96
            Z = np.asarray(self._z0)
            noise = 1.4826 * np.median(np.abs(np.diff(Z, axis=1))) / np.sqrt(2)
            self.P = max(5 * noise, 0.3)
            pks = [_peak_list(r, self.w, self.P) for r in self._s0]
            bp = np.concatenate([pr for _, pr in pks])
            self.Pbig = max(3 * self.P, 0.3 * np.percentile(bp, 95)) if bp.size else 3 * self.P
            for yy, r in enumerate(self._s0):
                self._track(yy, r)
            self._z0 = self._s0 = None
            self._base = self._np_base / max(self._ns_base, 1)
            return np.nan
        self._track(y, s)
        if y < FIRST_EVAL:
            return np.nan
        # window = lines max(0, y-W+1)..y (W <= 103 so always a full ring)
        n_ = self._ns_win
        if n_ >= MIN_STRONG and self._ns_base >= MIN_STRONG:
            return float(self._np_win / n_ - self._base)
        return np.nan
