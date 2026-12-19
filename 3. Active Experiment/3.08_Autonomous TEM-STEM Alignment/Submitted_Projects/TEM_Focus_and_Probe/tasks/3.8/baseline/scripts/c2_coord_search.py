"""Smallest honest corrector attempt for Challenge 2 (task 3.8): blind coordinate search on a flatness metric.
TEM task = the organizers' public baseline, unchanged. Corrector = for each of the 10 knob components in turn,
try 4 offsets around the current best and keep the one with the lowest contrast inside the central disk.
No physics model, no learning: this is a floor, not a method."""
import importlib.util, math
from pathlib import Path
import numpy as np

_b = Path(__file__).resolve().parents[1] / "repo/challenges/02-auto-alignment/baseline_submission.py"
_s = importlib.util.spec_from_file_location("pub", _b); _pub = importlib.util.module_from_spec(_s); _s.loader.exec_module(_pub)

# component: (half-range, group); units nm except C3 and A3 (um)
DIMS = [("A1x", 118), ("A1y", 118), ("B2x", 2520), ("B2y", 2520), ("A2x", 2520), ("A2y", 2520), ("C1", 40), ("C3", 60), ("A3x", 15), ("A3y", 15)]
FOLD = {"A1": 2, "B2": 1, "A2": 3, "A3": 4}


def apply(tem, v):
    kw = {}
    for name, n in FOLD.items():
        x, y = v[name + "x"], v[name + "y"]
        kw[name] = (math.hypot(x, y), math.degrees(math.atan2(y, x)) / n % (360 / n))
    tem.aberrations(Cs_um=v["C3"], **kw)
    tem.set(defocus_nm=v["C1"])


def contrast(img):
    n = img.shape[0]; Y, X = np.indices(img.shape); d = img[np.hypot(Y - n / 2, X - n / 2) < 0.3 * n]
    return float(d.std() / (d.mean() + 1e-9))


def align(tem, task):
    if task["id"] != "corrector-ronch":
        return _pub.align(tem, task)
    left = task["budget"] - 2
    v = {k: 0.0 for k, _ in DIMS}
    apply(tem, v); best = contrast(tem.acquire().image); left -= 1
    scale = 1.0
    while left > 0:
        for k, rng in DIMS:
            base = v[k]
            for off in (-1.0, -0.4, 0.4, 1.0):
                if left <= 0:
                    break
                trial = dict(v); trial[k] = base + off * rng * scale
                apply(tem, trial); c = contrast(tem.acquire().image); left -= 1
                if c < best:
                    best, v = c, trial
        scale *= 0.4
    apply(tem, v)
