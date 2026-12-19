"""Local spatial evidence for a new contact point on the tip."""

from functools import lru_cache
from collections import deque
import numpy as np
from .temporal import MODEL as TEMPORAL
from evaluation.baseline import combine_channels

MODEL = TEMPORAL.with_name("double.npz")


def line(a, b):
    if a.shape != (1024,) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("Invalid pair of lines")
    z, noise = combine_channels(a, b)
    return z, max(noise, 1e-4)


def encode(z, noise):
    # Suppress the common line offset, comparing the signed jump with local noise.
    delta = np.diff(z, axis=-2)
    delta -= np.median(delta, axis=-1, keepdims=True)
    return np.arcsinh(delta / (noise[..., 1:, None] + noise[..., :-1, None])).astype(
        "f"
    )


def batch(a, b):
    diff = a.astype(float) - b
    offset = np.median(diff, axis=-1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(diff - offset), axis=-1) / np.sqrt(2.0)
    return encode(np.minimum(a, b + offset), noise.clip(1e-4))


@lru_cache
def weights():
    with np.load(MODEL, allow_pickle=False) as data:
        return dict(data)


def predict(x, pitch, w):
    if x.shape != (11, 1024) or pitch not in (1, 5):
        raise ValueError("Invalid window")
    for layer in ("a", "b"):
        kernel = w[layer + ".weight"]
        h = kernel.reshape(len(kernel), -1) @ np.lib.stride_tricks.sliding_window_view(
            x, 3, axis=-1
        ).transpose(0, 2, 1).reshape(-1, x.shape[-1] - 2)
        x = np.maximum(h + w[layer + ".bias"][:, None], 0)
    v = np.concatenate([x.mean(1), x.max(1), np.array([pitch / 5], dtype="f")])
    v = np.maximum(w["c.weight"] @ v + w["c.bias"], 0)
    return float((w["d.weight"] @ v + w["d.bias"])[0])


class Signal:
    def __init__(self, info):
        self.pitch = float(info["pixel_size_nm"])
        self.window = deque(maxlen=12)
        self.count = 0

    def step(self, y, a, b):
        if y != self.count:
            raise ValueError("Nonsequential scan")
        self.window.append(line(a, b))
        self.count += 1
        if not 108 <= y <= 926:
            return -1e6
        z, n = zip(*self.window)
        return predict(encode(np.stack(z), np.array(n)), self.pitch, weights())
