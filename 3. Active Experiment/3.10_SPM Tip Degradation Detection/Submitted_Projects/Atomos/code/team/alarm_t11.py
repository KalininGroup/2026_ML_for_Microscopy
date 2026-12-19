"""T11 lower-flank alarm, streaming and strictly causal (NumPy only).

Eryn's T11 (notebooks/flank_test.py, line-by-line check notebooks/flank_alarm_check.py):
a blunter tip makes the LOWER flanks of tall bumps less steep. For every line we
measure the lower-flank slopes (nm of x per nm of height, between 45% and 5% of
the bump prominence) of the strong bumps, both sides, with team.shape_tests._flanks.

  ratio(y) = median of all flank values in lines y-W+1..y  (W = 60 at 1 nm/px,
             30 otherwise; needs >= 30 values)
           / median of all flank values in lines 0-96      (needs >= 30 values)

Line z = (trace + retrace) / 2 minus its median. noise, P and Pbig come from
lines 0-96 exactly as in her script, so lines 0-96 are stored and their flanks
computed at line 96.

Gate (Eryn's idea): spread = 90th / 10th percentile of the lines 0-96 flank
values. Wide spread = flank slope not a stable property of this sample (thin
fibres, mixed heights) -> the stream switches OFF (returns 0.0 from line 97 on,
no more computation). Also OFF when the baseline has < 30 values.

update() returns np.nan when the ratio is undefined (y < 103, too few values).
"""
from collections import deque

import numpy as np

from team.shape_tests import _flanks

REF = 97          # lines 0-96 are the healthy reference
FIRST = 103       # onset is never before line 103
MIN_VALUES = 30


class T11Stream:
    def __init__(self, pitch, gate_spread=2.5):
        self.pitch = float(pitch)
        self.gate_spread = float(gate_spread)
        self.W = 60 if self.pitch == 1 else 30
        self.y = -1
        self._zref = []                      # z rows of lines 0-96 (freed at line 96)
        self._ring = deque(maxlen=self.W)    # per-line flank lists, last W lines
        self.P = self.Pbig = None
        self.base = None                     # median flank slope, lines 0-96
        self.spread = None
        self.gated = None                    # True = stream OFF

    def update(self, row_trace, row_retrace):
        self.y += 1
        y = self.y
        if self.gated:
            return 0.0
        z = (np.asarray(row_trace, dtype=np.float64) + np.asarray(row_retrace, dtype=np.float64)) / 2
        z = z - np.median(z)

        if y < REF:
            self._zref.append(z)
            if y == REF - 1:
                self._init_reference()
                return 0.0 if self.gated else np.nan
            return np.nan

        self._ring.append(_flanks(z, self.P, self.Pbig, self.pitch))
        if y < FIRST:
            return np.nan
        win = [f for line in self._ring for f in line]
        if len(win) < MIN_VALUES:
            return np.nan
        return float(np.median(win) / self.base)

    def _init_reference(self):
        zb = np.array(self._zref)
        self._zref = None
        noise = 1.4826 * np.median(np.abs(np.diff(zb, axis=1))) / np.sqrt(2)
        self.P = max(5 * noise, 0.3)
        self.Pbig = max(3 * self.P, 0.3 * np.percentile(zb, 99.5))
        F = [_flanks(zb[k], self.P, self.Pbig, self.pitch) for k in range(REF)]
        base = [f for line in F for f in line]
        if base:
            self.spread = float(np.percentile(base, 90) / max(np.percentile(base, 10), 1e-6))
        else:
            self.spread = float('nan')
        if len(base) < MIN_VALUES or not (self.spread < self.gate_spread):
            self.gated = True
            self._ring = None
            return
        self.gated = False
        self.base = float(np.median(base))
        for line in F[REF - self.W:]:
            self._ring.append(line)
