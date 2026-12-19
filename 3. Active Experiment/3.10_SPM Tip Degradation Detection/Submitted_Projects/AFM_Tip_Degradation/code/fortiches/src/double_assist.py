"""Add local double-tip alerts without delaying existing detector decisions."""

from functools import lru_cache
import json
import numpy as np
from .double_tip import Signal, MODEL
from .wear_assist import limits, Detector as Wear

LIMIT = MODEL.with_suffix(".json")


@lru_cache
def threshold():
    x = json.loads(LIMIT.read_text())["max_clean"]
    if not np.isfinite(x):
        raise ValueError("Invalid threshold")
    return x


def combine(p, c, peak):
    t = limits()[0]
    if p >= t or peak <= threshold():
        return p, c
    return t, np.array([1 - t, 0, 0, t, 0])


class Detector(Wear):
    def __init__(self, info):
        super().__init__(info)
        self.double = Signal(info)
        self.best_double = -np.inf

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        self.previous = (p, c)
        self.best_double = max(self.best_double, self.double.step(y, a, b))
        return combine(p, c, self.best_double)
