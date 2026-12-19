"""Preserve online decisions, with optional prefix confirmation or rescue."""

from functools import lru_cache
import json
import numpy as np
from scipy.special import expit
from .prefix_net import MODEL, Evidence
from .classify import Detector as Original

CONFIG = MODEL.with_suffix(".json")
METHODS = ("base", "rescue", "support")


@lru_cache
def config():
    return json.loads(CONFIG.read_text())


def fuse(p, z, method, cut):
    if method == "base":
        return p
    if method == "rescue":
        return np.where(z > cut, np.maximum(p, 0.9), p)
    if method == "support":
        # Reward joint evidence while retaining a separate strong prefix trigger.
        return np.maximum(p * (0.8 + 0.2 * expit(z)), 0.8 * expit(z - cut))
    raise ValueError(method)


class Trace(Original):
    def __init__(self, info):
        super().__init__(info)
        self.evidence = Evidence()
        self.scores = []

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        self.scores.append(self.evidence.update(self.network.net.x))
        return p, c


class Detector(Trace):
    method = "rescue"

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        q = float(fuse(p, self.scores[-1], self.method, config()["cut"]))
        if q == p:
            return p, c
        cls = np.zeros(5)
        cls[0] = 1 - q
        if p > 0:
            cls[1:] = c[1:] * q / p
        else:
            cls[self.evidence.cls] = q
        return q, cls


class Support(Detector):
    method = "support"
