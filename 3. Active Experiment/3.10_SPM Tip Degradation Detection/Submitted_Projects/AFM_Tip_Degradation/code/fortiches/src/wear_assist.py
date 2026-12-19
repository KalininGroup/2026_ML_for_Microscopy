"""Preserve original alarms, allowing an earlier alert for sustained wear evidence."""

from functools import lru_cache
import json
import numpy as np
from .mixed_temporal import Detector as Mixed
from .temporal import MODEL

LIMITS = MODEL.with_name("wear_assist.json")
WINDOW = 16


@lru_cache
def limits():
    a = json.loads(LIMITS.read_text())
    if not (0 < a["tree"] < 1 and 0 < a["wear"] < 1):
        raise ValueError("Invalid thresholds")
    return a["tree"], a["wear"]


def combine(p, c, wear):
    t, w = limits()
    added = np.clip(t + np.asarray(wear) - w, 0, 1)
    peak = np.maximum(p, added)
    use = (np.asarray(p) < t) & (added >= t)
    cls = np.zeros_like(c)
    cls[..., 1] = 1.0
    cond = np.asarray(c)[..., 1:] / np.maximum(np.asarray(p)[..., None], 1e-30)
    cls[..., 1:] = np.where((use | (np.asarray(p) == 0))[..., None], cls[..., 1:], cond)
    cls[..., 1:] *= peak[..., None]
    cls[..., 0] = 1.0 - peak
    return peak, cls


def sustained(c):
    values = np.asarray(c)
    roll = np.lib.stride_tricks.sliding_window_view(values, WINDOW).min(-1)
    return np.maximum.accumulate(np.r_[np.zeros(WINDOW - 1), roll])


class Detector(Mixed):
    def __init__(self, info):
        super().__init__(info)
        self.history = []
        self.best = 0.0

    def step(self, y, a, b):
        _, v = self.network.step(y, a, b)
        p, c = self.trees.step(y, a, b)
        self.history.append(v[1])
        if len(self.history) >= WINDOW:
            self.best = max(self.best, min(self.history[-WINDOW:]))
        return combine(p, c, self.best)
