"""The public baseline: register each series to its stage log, then ask what does not follow the specimen.

    python baseline.py data predictions.csv

Each rule is one a microscopist would use, so the thresholds are easy to argue with (and to beat).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

DRIFT_PX, HOT, HOT_PIXELS, COLUMN = 1.5, 3.5, 5, 0.3
FLAT, JUMP = 0.1, 0.7


def fshift(a, dx, dy):
    """a moved by (dx, dy) pixels, sub-pixel: rounding would scramble a lattice image."""
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def residual(a, b):
    """The shift left between registered frames. A crystal repeats, so if the frames already line up nearly as
    well as anywhere else, none is left."""
    F = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    if max(c[y, x] for y in (-1, 0, 1) for x in (-1, 0, 1)) >= 0.5 * c.max():
        return 0.0
    y, x = np.unravel_index(c.argmax(), c.shape)
    n = a.shape[0]
    return float(np.hypot((x + n / 2) % n - n / 2, (y + n / 2) % n - n / 2))


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def defects(frame):
    """In the detector frame: defects are one pixel sharp, the specimen is not."""
    local = median_filter(frame, 5)
    hot = int((frame > HOT * local).sum())
    col = frame.mean(0)
    return hot, float(np.abs(col / median_filter(col, 5) - 1).max())


def features(frames, stage_nm, pixel_A):
    f = frames.astype(np.float64)
    f = f / f.mean((1, 2), keepdims=True)
    px = stage_nm * 10 / pixel_A
    reg = np.stack([fshift(a, *(p - px[0])) for a, p in zip(f, px)])
    t = int(np.ceil(np.abs(px - px[0]).max())) + 2  # only what all frames share
    t = min(t, 40)
    reg = reg[:, t:-t, t:-t]
    d = [defects(a) for a in f]
    return dict(drift=max(residual(reg[0], r) for r in reg[1:]), hot=max(x[0] for x in d), column=max(x[1] for x in d),
                match=[corr(reg[0], r) for r in reg[1:]], step=[corr(reg[k], reg[k + 1]) for k in range(len(reg) - 1)])


def classify(x):
    if x["hot"] >= HOT_PIXELS or x["column"] >= COLUMN or x["drift"] >= DRIFT_PX:
        return "instrument"
    # how each frame matches the first, on the scale of what noise allows between neighbours
    m = np.r_[1.0, np.array(x["match"]) / max(np.median(x["step"]), 0.05)]
    drops = -np.diff(np.minimum.accumulate(m))
    total = drops.sum()
    if total < FLAT:
        return "sample"
    # one jump, then flat, is a knob; a change that keeps going is the dose
    return "instrument" if drops.max() > JUMP * total else "beam"


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), sys.argv[2]
    with open(data / "cases.csv") as f:
        cases = list(csv.DictReader(f))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "origin"])
        for c in cases:
            d = np.load(data / c["file"])
            w.writerow([c["case"], classify(features(d["frames"], d["stage_nm"], float(c["pixel_A"])))])
