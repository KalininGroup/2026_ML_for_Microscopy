# -*- coding: utf-8 -*-
"""Causal abrupt-change signals (s_abrupt) for 3.10 v7 streaming detector.

Identical maths to the offline ExpertAbrupt module (quadratic-detrended
avg/min/trace rows, positive row-difference l2 and mass, record-ratio spike
`gm`, s_abrupt = min(gm(v_diff), gm(v_mass))) without the secondary autocorrelation
channel, which costs ~1 s/scan and is not used by v7. Deterministic, NumPy/SciPy-only.
"""
import numpy as np
from collections import deque

_x = np.linspace(-1.0, 1.0, 1024)
_B = np.stack([np.ones(1024), _x, _x ** 2], 1)
_PINV = np.linalg.pinv(_B)


def _detrend(row, nx):
    if nx != 1024:
        x = np.linspace(-1.0, 1.0, nx)
        B = np.stack([np.ones(nx), x, x ** 2], 1)
        co = np.linalg.lstsq(B, row, rcond=None)[0]
        out = row - B @ co
    else:
        out = row - _B @ (_PINV @ row)
    return out - np.median(out)


def _gm(v, runmax_prev, prev_vals, k, cap):
    if runmax_prev <= 0 or len(prev_vals) < k:
        return 0.0
    rat = v / (runmax_prev + 1e-9)
    pm = max(list(prev_vals)[-k:])
    sp = v / (pm + 1e-9)
    if rat > 1.0 and sp > 1.0:
        return float(np.sqrt(rat * min(sp, cap)))
    return 0.0


class FastAbrupt:
    """Per-line s_abrupt / v_diff / v_mass. step(y, row_trace, row_retrace) in order."""

    def __init__(self, scan_info=None, k=2, cap=3.0, warmup=102):
        self.nx = int((scan_info or {}).get("n_columns", 1024))
        self.k, self.cap, self.warmup = int(k), float(cap), int(warmup)
        self.prev = None
        self.runmax = {"diff": 0.0, "mass": 0.0}
        self.hist = {"diff": deque(maxlen=k + 1), "mass": deque(maxlen=k + 1)}

    def step(self, y, row_trace, row_retrace):
        tr = np.asarray(row_trace, dtype=np.float64)
        rt = np.asarray(row_retrace, dtype=np.float64)
        nx = tr.size
        avg = 0.5 * (tr + rt)
        mn = np.minimum(tr, rt)
        det = {"a": _detrend(avg, nx), "m": _detrend(mn, nx), "t": _detrend(tr, nx)}
        out = {"s_abrupt": 0.0, "s_diff": 0.0, "s_mass": 0.0, "v_diff": 0.0, "v_mass": 0.0}
        if self.prev is not None:
            vl = []
            for key in ("a", "m", "t"):
                d = det[key] - self.prev[key]
                pos = np.maximum(d, 0.0)
                vl.append(float(np.sqrt((pos * pos).mean())))
                if key == "a":
                    v_mass = float(pos.mean())
            v_diff = float(np.mean(vl))
            out["v_diff"], out["v_mass"] = v_diff, v_mass
            if y >= self.warmup:
                out["s_diff"] = _gm(v_diff, self.runmax["diff"], self.hist["diff"], self.k, self.cap)
                out["s_mass"] = _gm(v_mass, self.runmax["mass"], self.hist["mass"], self.k, self.cap)
                out["s_abrupt"] = min(out["s_diff"], out["s_mass"])
            self.runmax["diff"] = max(self.runmax["diff"], v_diff)
            self.runmax["mass"] = max(self.runmax["mass"], v_mass)
            self.hist["diff"].append(v_diff)
            self.hist["mass"].append(v_mass)
        self.prev = det
        return out
