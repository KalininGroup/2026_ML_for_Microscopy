"""Line-pair features. Only the current and previous trace/retrace are used."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from evaluation.baseline import combine_channels


def stats(x):
    v = np.abs(x)
    return [v.mean(), v.std(), v.max(), -x.min(), np.partition(v, -12)[-12]]


class Features:
    def __init__(self, info):
        self.prev = None
        self.n = 0
        self.pitch = float(info["pixel_size_nm"])

    def step(self, y, a, b):
        if (
            self.n != y
            or a.shape != b.shape
            or a.ndim != 1
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("Invalid scan line")
        z, noise = combine_channels(a, b)
        mid = (a.astype(float) + b) * 0.5
        raw = np.stack([z, mid])
        diff = raw - (self.prev if y else raw)
        self.n += 1
        self.prev = raw
        delta = diff[1]
        centred = delta - np.median(delta)
        smooth = gaussian_filter1d(z, 1.3)
        grad = np.diff(smooth)
        curv = np.diff(grad)
        residual = raw[0] - raw[1]
        x = [
            np.abs(np.median(delta)),
            noise,
            mid.std(),
            delta.std(),
            np.mean(abs(delta)),
        ]
        for u in (
            centred,
            np.diff(centred),
            diff[0] - np.median(diff[0]),
            grad,
            curv,
            residual - np.median(residual),
        ):
            x.extend(stats(u))
        # An offset duplicate apex can create a secondary autocorrelation peak.
        spectrum = np.abs(np.fft.rfft(curv, 2048)) ** 2
        ac = np.fft.irfft(spectrum)[:96]
        ac = ac / (ac[0] + 1e-12)
        for low, high in [(3, 10), (10, 32), (32, 96)]:
            s = ac[low:high]
            x.extend([s.max(), s.min(), s.std()])
        for low, high in [(1, 8), (8, 32), (32, 96), (96, 256), (256, 512)]:
            x.append(spectrum[low:high].mean())
        return np.arcsinh(np.array(x))


def describe(prefix, pitch):
    past = prefix[-97:-1]
    ref = prefix[1:97]
    current = prefix[-1]
    avg = past.mean(0)
    scale = past.std(0) + 1e-5
    recent = prefix[-12:].mean(0)
    return np.concatenate(
        (
            [pitch],
            current,
            avg,
            (current - avg) / scale,
            (recent - ref.mean(0)) / (ref.std(0) + 1e-5),
            recent - avg,
            (prefix[-32:].mean(0) - ref.mean(0)),
        )
    )


def impulse(prefix, pitch):
    # Three lines of confirmation, never looking past the decision time.
    at = prefix[-4]
    before = prefix[-20:-4]
    close = prefix[-3:]
    scale = before.std(0) + 1e-5
    centre = before.mean(0)
    return np.concatenate(
        (
            [pitch],
            at,
            (at - centre) / scale,
            (at - close.mean(0)) / scale,
            (close.mean(0) - centre) / scale,
            at - np.maximum(close.max(0), before.max(0)),
        )
    )
