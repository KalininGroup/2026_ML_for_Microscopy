"""Require matching evidence from local sectors and the whole scan line."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from .features import Features, impulse
from .detector import Forest
from .wear import Curvature, summary, evidence
from .support import Support, abrupt, gradual


@lru_cache(maxsize=4)
def forest(name):
    return Forest(name)


class Detector:
    def __init__(self, info):
        self.features = Features(info)
        self.support = Support(info)
        self.curve = Curvature(info)
        self.curves = []
        self.ref = []
        self.sectors = []
        self.pitch = float(info["pixel_size_nm"])
        self.scales = np.load(
            Path(__file__).resolve().parents[1] / "models/support_scales.npy"
        )
        if (
            self.scales.shape != (2,)
            or not np.isfinite(self.scales).all()
            or self.scales.min() <= 0
        ):
            raise ValueError("Invalid training scales")
        self.last = 0.0
        self.best = 0.0
        self.weights = np.zeros(4)

    def update(self, value, weights):
        if value > self.best:
            self.best = value
            self.weights = weights / weights.sum()

    def step(self, y, a, b):
        sector = self.support.step(y, a, b)
        feat = self.features.step(y, a, b)
        if not y:
            self.x = np.empty((1024, len(feat)))
            self.u = np.empty((1024, *sector.shape))
        self.x[y] = feat
        self.u[y] = sector
        self.curves.append(self.curve.step(y, a, b))
        if 106 <= y <= 924:
            w = forest("fast")(impulse(self.x[: y + 1], self.pitch))
            confirmation = forest("across")(abrupt(self.u[: y + 1]))
            self.update((1 - w[0]) * (1 - confirmation[0]) / self.scales[0], w[1:])
        if len(self.curves) == 16:
            self.sectors.append(self.u[y - 15 : y + 1].mean(0))
            self.ref.append(summary(np.stack(self.curves)))
            self.curves.clear()
            if len(self.ref) >= 9:
                score = (
                    forest("wear")(evidence(self.ref))[1]
                    * forest("persistent")(gradual(self.sectors))[1]
                )
                self.update(
                    min(self.last, score) / self.scales[1], np.array([1.0, 0, 0, 0])
                )
                self.last = score
        p = self.best / (1 + self.best)
        return p, np.r_[1 - p, p * self.weights]
