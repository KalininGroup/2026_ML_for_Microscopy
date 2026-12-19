"""Line-by-line NumPy inference for a causal dilated convolutional network."""

from functools import lru_cache
import numpy as np
from .reconstruct import Independent, FULL
from scipy.special import softmax

MODEL = FULL.with_name("temporal.npz")
DILATIONS = (1, 2, 4, 8, 16, 32)


def pack(x, u, c, pitch):
    sectors = np.sort(u, axis=-1)[..., [0, 3, 6, 7]]
    return np.concatenate(
        [x, c, sectors.reshape(*x.shape[:-1], 48), np.full((*x.shape[:-1], 1), pitch)],
        axis=-1,
    ).astype("f")


def normalize(x):
    ref = x[1:96].astype(float)
    return np.arcsinh((x - ref.mean(0)) / (ref.std(0) + 1e-4)).astype("f")


@lru_cache
def weights():
    with np.load(MODEL, allow_pickle=False) as data:
        return dict(data)


class Stream:
    def __init__(self):
        self.x = []
        self.past = [[] for _ in DILATIONS]

    def push(self, row):
        y = len(self.x)
        self.x.append(row)
        if y < 95:
            return None
        if y == 95:
            ref = np.stack(self.x[1:]).astype(float)
            self.center = ref.mean(0)
            self.scale = ref.std(0) + 1e-4
        z = np.arcsinh((row - self.center) / self.scale).astype("f")
        w = weights()
        h = np.tanh(w["start.weight"][:, :, 0] @ z + w["start.bias"])
        for i, d in enumerate(DILATIONS):
            history = self.past[i]
            history.append(h)
            layer = w[f"blocks.{i}.weight"]
            u = w[f"blocks.{i}.bias"] + layer[:, :, 2] @ h
            for j in (1, 2):
                if len(history) > d * j:
                    u += layer[:, :, 2 - j] @ history[-1 - d * j]
            h = h + np.tanh(u)
        return w["end.weight"][:, :, 0] @ h + w["end.bias"]


class Detector(Independent):
    def __init__(self, info):
        super().__init__(info)
        self.net = Stream()
        self.peak = 0.0
        self.probs = np.array([1.0, 0, 0, 0, 0])

    def step(self, y, a, b):
        u = self.support.step(y, a, b)
        x = self.features.step(y, a, b)
        c = self.curve.step(y, a, b)
        self.curves.append(c)
        if len(self.curves) == 16:
            from .wear import summary

            self.ref.append(summary(np.stack(self.curves)))
            self.curves.clear()
        self.trace.append(a.copy())
        self.retrace.append(b.copy())
        logits = self.net.push(pack(x, u, c, self.pitch))
        if y >= 103:
            probs = softmax(logits.astype(float))
            if 1 - probs[0] > self.peak:
                self.peak = 1 - probs[0]
                self.probs = probs
        return self.peak, self.probs.copy()
