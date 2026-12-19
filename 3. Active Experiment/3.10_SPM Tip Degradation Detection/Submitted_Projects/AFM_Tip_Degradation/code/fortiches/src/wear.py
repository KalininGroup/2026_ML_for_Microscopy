"""Estimate progressive blunting using persistent loss of convex line detail."""

import numpy as np
from evaluation.baseline import combine_channels
from scipy.ndimage import gaussian_filter1d


class Curvature:
    def __init__(self, info):
        self.pitch = float(info["pixel_size_nm"])
        self.n = 0

    def step(self, y, a, b):
        if (
            self.n != y
            or a.shape != b.shape
            or a.ndim != 1
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("Invalid scan line")
        self.n += 1
        z, noise = combine_channels(a, b)
        z = gaussian_filter1d(z, 0.8)
        out = []
        for k in (1, 2, 4, 8):
            # Height above a local chord and directional slopes in nm/nm.
            left = z[k:-k] - z[: -2 * k]
            right = z[k:-k] - z[2 * k :]
            bend = (left + right) / (k * self.pitch) ** 2
            convex = np.maximum(bend, 0)
            concave = np.maximum(-bend, 0)
            top = np.minimum(left, right) / (k * self.pitch)

            def tail(x):
                return np.partition(x, [-32, -6, -2])[[-32, -6, -2]]

            pos = tail(convex)
            neg = tail(concave)
            out.extend(
                [
                    *pos,
                    *neg,
                    *tail(top),
                    *np.log((pos + 1e-5) / (neg + 1e-5)),
                    np.mean(convex**2),
                    np.mean(concave**2),
                ]
            )
        return np.arcsinh(np.array(out + [noise]))


def summary(chunk):
    return np.concatenate([chunk.mean(0), chunk.std(0), np.median(chunk, axis=0)])


def evidence(history):
    z = np.asarray(history)
    if len(z) < 9:
        raise ValueError("Insufficient history")
    # Six complete blocks end before the earliest possible event.
    ref = z[:6]
    scale = ref.std(0) + 1e-4
    recent = z[-3:].mean(0)
    return np.concatenate(
        [
            (recent - ref.mean(0)) / scale,
            (z[-1] - ref.mean(0)) / scale,
            (recent - z[-8:-5].mean(0)) / scale,
            (recent - ref.mean(0)) / (np.abs(ref.mean(0)) + 1e-4),
        ]
    )


def smooth(scores):
    return min(scores[-2:]) if len(scores) >= 2 else 0.0


def steps(data):
    return [summary(block) for block in np.split(data, 64)]


def peak(forest, data):
    blocks = steps(data)
    scores = [forest(evidence(blocks[:n]))[1] for n in range(9, 65)]
    return max(smooth(scores[:n]) for n in range(2, len(scores) + 1))


class Detector:
    def __init__(self, info):
        import json
        from pathlib import Path
        from .detector import Detector as Fast

        self.fast = Fast(info)
        self.curve = Curvature(info)
        self.rows = []
        self.blocks = []
        self.scores = []
        self.scale = json.loads(
            (Path(__file__).resolve().parents[1] / "models/scales.json").read_text()
        )
        self.peak = 0.0

    def step(self, y, a, b):
        from .detector import model

        f, c = self.fast.step(y, a, b)
        self.rows.append(self.curve.step(y, a, b))
        if len(self.rows) == 16:
            self.blocks.append(summary(np.stack(self.rows)))
            self.rows.clear()
            if len(self.blocks) >= 9:
                self.scores.append(float(model("wear")(evidence(self.blocks))[1]))
                self.peak = max(self.peak, smooth(self.scores))
        transient = f / self.scale["fast"]
        gradual = self.peak / self.scale["wear"]
        s = max(transient, gradual)
        p = s / (1 + s)
        if gradual > transient or f == 0:
            return p, np.array([1 - p, p, 0.0, 0.0, 0.0])
        return p, np.r_[1 - p, p * c[1:] / f]
