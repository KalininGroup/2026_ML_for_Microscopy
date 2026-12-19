"""Refine the conditional damage class only when the last line has arrived."""

from functools import lru_cache
import numpy as np
from scipy.special import softmax
from .double_assist import Detector as Online
from .temporal import MODEL as TEMPORAL

MODEL = TEMPORAL.with_name("classifier.npz")
FIRST = 103
LAST = 921


def descriptors(scan):
    if scan.shape != (1024, 155) or not np.isfinite(scan).all():
        raise ValueError("Expected 1024 valid line descriptors")
    z = scan[:, :-1].astype(float)
    t = np.arange(FIRST, LAST + 1)

    def sums(x):
        return np.vstack([np.zeros((1, x.shape[1])), x.cumsum(0)])

    s = sums(z)
    sq = sums(z * z)

    def moments(a, b):
        mu = (s[b] - s[a]) / (b - a)[:, None]
        return mu, np.sqrt(np.maximum(0, (sq[b] - sq[a]) / (b - a)[:, None] - mu**2))

    before, sd = moments(t - 32, t)
    after, sd2 = moments(t + 1, t + 33)
    scale = sd + sd2 + 0.0002
    local = np.concatenate(
        [
            np.arcsinh((2 * z[t] - before - after) / scale),
            np.arcsinh((after - before) / scale),
            np.log((sd2 + 0.001) / (sd + 0.001)),
        ],
        axis=1,
    )
    ref = z[1:97]
    end = z[-96:]
    global_x = np.r_[
        scan[0, -1] / 5,
        np.arcsinh((end.mean(0) - ref.mean(0)) / (end.std(0) + ref.std(0) + 0.0002)),
        np.log((end.std(0) + 0.001) / (ref.std(0) + 0.001)),
        ref.mean(0),
    ]
    return local.astype("f"), global_x.astype("f")


@lru_cache
def weights(path=MODEL):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def logits(local, context, w):
    def linear(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    x = np.clip((local - w["mean"]) / w["scale"], -9, 9)
    g = np.clip((context - w["center"]) / w["spread"], -6, 6)
    h = np.maximum(linear(x, "embed"), 0)
    h = np.maximum(linear(h, "project"), 0)
    attn = softmax(linear(h, "attn").ravel())
    v = np.r_[attn @ h, h.mean(0), h.max(0), np.maximum(linear(g, "summary"), 0)]
    return linear(np.maximum(linear(v, "joint"), 0), "out")


def reclassify(p, x, g, path):
    conditional = softmax(logits(x, g, weights(path))[1:].astype(float))
    return np.r_[1 - p, p * conditional]


class Detector(Online):
    model_path = MODEL

    def step(self, y, a, b):
        p, c = super().step(y, a, b)
        if y == 1023:
            self.initial_class = c.copy()
            x, g = descriptors(np.stack(self.network.net.x))
            c = reclassify(p, x, g, self.model_path)
        return p, c


class Small(Detector):
    model_path = MODEL.with_name("classifier_small.npz")
