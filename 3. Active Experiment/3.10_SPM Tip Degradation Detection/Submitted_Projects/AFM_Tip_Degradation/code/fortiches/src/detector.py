import numpy as np
from pathlib import Path
from functools import lru_cache
from .features import Features, describe, impulse


class Forest:
    def __init__(self, kind):
        with np.load(
            Path(__file__).resolve().parents[1] / "models" / (kind + ".npz")
        ) as file:
            self.data = dict(file)

    def __call__(self, row):
        d = self.data
        row = np.asarray(row, dtype=np.float32)
        idx = d["start"]
        for _ in range(int(d["depth"])):
            idx = np.where(
                row[d["index"][idx]] <= d["threshold"][idx],
                d["left"][idx],
                d["right"][idx],
            )
        return d["probs"][idx].mean(0)


@lru_cache(maxsize=2)
def model(kind):
    return Forest(kind)


class Detector:
    """A short transient test and an independent sustained-shape test."""

    def __init__(self, info):
        self.features = Features(info)
        self.rows = None
        self.slow = []
        self.best = 0.0
        self.classes = np.full(4, 0.25)

    def update(self, p, weights):
        if p > self.best:
            self.classes = weights / weights.sum()
            self.best = float(p)

    def step(self, y, row_trace, row_retrace):
        v = self.features.step(y, row_trace, row_retrace)
        if self.rows is None:
            self.rows = np.empty((1024, len(v)))
        self.rows[y] = v
        prefix = self.rows[: y + 1]
        pitch = self.features.pitch
        if 106 <= y <= 924:
            w = model("fast")(impulse(prefix, pitch))
            self.update(w[1:].sum(), w[1:])
        if y >= 128 and y % 4 == 0:
            self.slow.append(model("slow")(describe(prefix, pitch)))
            if len(self.slow) >= 6:
                w = np.mean(self.slow[-6:], axis=0)[1:]
                self.update(0.60 * w.sum() ** 5, w)
        return self.best, np.r_[1 - self.best, self.best * self.classes]
