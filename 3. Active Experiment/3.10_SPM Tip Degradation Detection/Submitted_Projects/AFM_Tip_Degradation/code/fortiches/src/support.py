"""Measure how much of a line supports a tip change, independent of sample identity."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from evaluation.baseline import combine_channels


class Support:
    def __init__(self, info):
        self.prev = None
        self.n = 0

    def step(self, y, a, b):
        if (
            self.n != y
            or a.shape != b.shape
            or a.ndim != 1
            or len(a) % 8
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("Invalid scan line")
        z, noise = combine_channels(a, b)
        z = gaussian_filter1d(z, 1.0)
        delta = z - (self.prev if y else z)
        self.n += 1
        self.prev = z
        d = delta - np.median(delta)

        def blocks(v):
            return v.reshape(8, -1)

        slope = np.gradient(z)
        curve = -np.gradient(slope)
        # Compare changes across lines with slopes along the scan.
        noise = max(noise, 1e-5)

        def rms(v):
            return np.sqrt(np.mean(blocks(v) ** 2, axis=1))

        def peak(v):
            return np.partition(blocks(v), -3, axis=1)[:, -3]

        pos, neg = peak(curve), peak(-curve)
        a1 = rms(d)
        s = rms(slope)
        return np.arcsinh(
            np.array(
                [
                    a1,
                    a1 / (s + noise),
                    rms(np.gradient(d)),
                    peak(d),
                    peak(-d),
                    pos,
                    neg,
                    pos / (np.maximum(neg, 0) + noise),
                    pos / (s + noise),
                    s,
                    blocks(z).std(1),
                    rms(curve) / (s + noise),
                ]
            )
        )


def collapse(x):
    return np.concatenate([np.sort(x, axis=1)[:, [0, 2, 4, 6, 7]].ravel(), x.mean(1)])


def abrupt(data):
    base = data[-20:-4]
    event = data[-4]
    after = data[-3:]
    scale = base.std(0) + 0.001
    return np.concatenate(
        [
            collapse(x)
            for x in [
                (event - base.mean(0)) / scale,
                (event - after.mean(0)) / scale,
                (after.mean(0) - base.mean(0)) / scale,
                event - np.maximum(base.max(0), after.max(0)),
                event,
            ]
        ]
    )


def gradual(blocks):
    z = np.asarray(blocks)
    ref = z[:6]
    recent = z[-3:].mean(0)
    diff = recent - ref.mean(0)
    return np.concatenate(
        [
            collapse(x)
            for x in [
                diff,
                diff / (ref.std(0) + 0.001),
                recent - z[-8:-5].mean(0),
                recent,
                ref.mean(0),
            ]
        ]
    )
