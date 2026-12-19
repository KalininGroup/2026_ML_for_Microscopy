"""Look for a repeated lateral displacement in consecutive AFM strips."""

import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter
from functools import lru_cache
from collections import deque
from evaluation.baseline import combine_channels


@lru_cache
def mask(pitch):
    if pitch not in (1, 5):
        raise ValueError("Unsupported pixel size")
    y, x = np.mgrid[-40:41, -40:41]
    r = np.hypot(y, x)
    return (
        (r >= max(2, 5 / pitch - 0.75))
        & (r <= 40 / pitch + 0.75)
        & ((y > 0) | ((y == 0) & (x > 0)))
    )


def profile(rows, pitch):
    if rows.shape != (96, 1024) or not np.isfinite(rows).all():
        raise ValueError("Invalid strip")
    h = rows - np.median(rows, axis=1, keepdims=True)
    h = (h - gaussian_filter(h, 2.0)) * np.hanning(96)[:, None]
    p = np.abs(rfft2(h, s=(192, 1024))) ** 2
    # Compress dominant specimen frequencies and suppress the white-noise floor.
    ac = irfft2(p / (p + np.median(p) + 1e-10) ** 0.75)
    k = np.arange(-40, 41)
    center = ac[np.ix_(k, k)] / max(ac[0, 0], 1e-10)
    detail = center - gaussian_filter(center, 1.5)
    return np.stack([center[mask(pitch)], detail[mask(pitch)]])


class Ghost:
    def __init__(self, info):
        self.pitch = float(info["pixel_size_nm"])
        self.rows = deque(maxlen=96)
        self.n = 0
        self.last = None
        self.best = np.zeros(2)

    def step(self, y, a, b):
        if self.n != y:
            raise ValueError("Invalid line index")
        self.rows.append(combine_channels(a, b)[0])
        self.n += 1
        if self.n >= 96 and self.n % 32 == 0:
            current = profile(np.stack(self.rows), self.pitch)
            if self.n == 96:
                self.ref = current
            if self.n >= 160:
                diff = current - self.ref
                evidence = np.minimum(current, diff)
                if self.last is not None:
                    self.best = np.maximum(
                        self.best, np.minimum(evidence, self.last).max(1)
                    )
                self.last = evidence
        return self.best
