"""Estimate persistent damage from the observed prefix, every 16 lines."""

import numpy as np
from functools import lru_cache
from .classify import MODEL as CLASSIFIER

MODEL = CLASSIFIER.with_name("prefix.npz")
ENDS = np.arange(128, 1025, 16)


def signals(scan, ends):
    if (
        scan.ndim != 2
        or scan.shape[1] != 155
        or not np.isfinite(scan).all()
        or not np.isin(ends, ENDS).all()
        or max(ends) > len(scan)
    ):
        raise ValueError("Invalid scan prefix")
    z = scan[:, :-1].astype(float)
    ref = z[1:97]
    m = ref.mean(0)
    s = ref.std(0)
    parts = [
        np.full((len(ends), 1), scan[0, -1] / 5),
        np.broadcast_to(m, (len(ends), len(m))),
    ]
    for width in [32, 96]:
        recent = z[ends[:, None] + np.arange(-width, 0)]
        sd = recent.std(1)
        parts.extend(
            [
                np.arcsinh((recent.mean(1) - m) / (s + sd + 0.0002)),
                np.log((sd + 0.001) / (s + 0.001)),
            ]
        )
    return np.column_stack(parts).astype("f")


@lru_cache
def weights():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)


def logits(x, w):
    h = np.clip((x - w["mean"]) / w["scale"], -7, 7)
    for k in ["0", "3", "6"]:
        h = h @ w[k + ".weight"].T + w[k + ".bias"]
        if k != "6":
            h = np.maximum(h, 0)
    return h


class Evidence:
    def __init__(self):
        self.peak = -100.0
        self.last = -100.0
        self.cls = 1

    def update(self, scan):
        end = len(scan)
        if end >= 128 and end % 16 == 0:
            x = signals(np.stack(scan), np.array([end]))[0]
            z = logits(x, weights())
            value = float(np.logaddexp.reduce(z[1:].astype(float)) - z[0])
            strength = min(value, self.last)
            if strength > self.peak:
                self.peak = strength
                self.cls = int(np.argmax(z[1:])) + 1
            self.last = value
        return self.peak
