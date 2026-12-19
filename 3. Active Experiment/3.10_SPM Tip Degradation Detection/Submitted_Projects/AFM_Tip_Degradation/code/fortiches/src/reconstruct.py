"""Post-scan reconstruction with a per-line effective tip radius in nm."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from .confirmed import Detector as Online
from evaluation.baseline import erode_rows, isotonic_increasing, level_image

MODEL = Path(__file__).resolve().parents[1] / "models" / "radius.npz"


def descriptors(blocks, pitch):
    z = np.asarray(blocks)
    if z.shape != (64, 171) or not np.isfinite(z).all() or pitch not in (1, 5):
        raise ValueError("Expected 64 finite curvature blocks and a supported pitch")
    ref = z[:6]
    centre = ref.mean(0)
    scale = ref.std(0) + 1e-4
    rows = []
    for i in range(len(z)):
        recent = z[max(0, i - 2) : i + 3].mean(0)
        rows.append(
            np.concatenate(
                [[pitch], recent, centre, recent - centre, (recent - centre) / scale]
            )
        )
    return np.stack(rows)


@lru_cache(maxsize=2)
def forest(path=MODEL):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def tree_values(blocks, pitch, path=MODEL):
    z = descriptors(blocks, pitch).astype("f")
    d = forest(path)
    idx = np.broadcast_to(d["roots"], (len(z), len(d["roots"])))
    for _ in range(int(d["depth"])):
        left = z[np.arange(len(z))[:, None], d["feature"][idx]] <= d["boundary"][idx]
        idx = np.where(left, d["left"][idx], d["right"][idx])
    return d["value"][idx]


def predict(blocks, pitch, path=MODEL):
    return tree_values(blocks, pitch, path).mean(1)


def estimate(blocks, pitch, onset, kind):
    if (kind == 0) != (onset == -1) or not -1 <= onset < 1024 or kind not in range(5):
        raise ValueError("Inconsistent event")
    r = np.full(1024, 2.0)
    if kind in (1, 2):
        reg = predict(blocks, pitch)
        # Reconstruct the transition retrospectively. The online alarm is unchanged.
        start = max(103, onset - (96 if kind == 1 else 3))
        fit = isotonic_increasing(reg[max(0, start // 16) :])
        x = np.arange(len(fit)) * 16 + start // 16 * 16 + 7.5
        if kind == 2:
            r[start:] = np.median(fit[len(fit) // 3 :])
        else:
            r[start:] = np.interp(np.arange(start, 1024), x, fit)
    return r.astype("f")


def invert(level, radius, pitch):
    if (
        level.shape != (1024, 1024)
        or radius.shape != (1024,)
        or not np.isfinite(level).all()
        or not np.isfinite(radius).all()
        or radius.min() <= 0
    ):
        raise ValueError("Invalid reconstruction inputs")
    tip = 2 * 1.25 ** np.round(np.log(radius.astype(float) / 2) / np.log(1.25))
    depth = min(12.0, float(np.ptp(level)))
    if not depth:
        return level.astype("f")
    return erode_rows(level, tip, pitch, depth).astype("f")


class Detector(Online):
    def __init__(self, info):
        super().__init__(info)
        self.trace = []
        self.retrace = []
        self.history = []
        self.final_classes = None

    def step(self, y, a, b):
        score, c = super().step(y, a, b)
        self.trace.append(a.copy())
        self.retrace.append(b.copy())
        self.history.append(score)
        self.final_classes = c.copy()
        return score, c

    def finalize(self):
        if len(self.trace) != 1024:
            raise ValueError("Incomplete scan")
        hits = np.flatnonzero(np.asarray(self.history) >= float(forest()["tau"]))
        onset = int(hits[0]) if hits.size else -1
        kind = 1 + int(np.argmax(self.final_classes[1:])) if hits.size else 0
        radius = estimate(self.ref, self.pitch, onset, kind)
        level = level_image(self.trace, self.retrace).astype("f")
        return dict(
            tip_radius_per_line=radius, surface=invert(level, radius, self.pitch)
        )


FULL = MODEL.with_name("full_radius.npz")


def direct_radius(blocks, pitch, path=FULL):
    r = np.repeat(predict(blocks, pitch, path), 16).astype("f")
    r[:96] = 2
    return r


class Independent(Detector):
    def finalize(self):
        if len(self.trace) != 1024:
            raise ValueError("Incomplete scan")
        radius = direct_radius(self.ref, self.pitch)
        level = level_image(self.trace, self.retrace).astype("f")
        return dict(
            tip_radius_per_line=radius, surface=invert(level, radius, self.pitch)
        )
