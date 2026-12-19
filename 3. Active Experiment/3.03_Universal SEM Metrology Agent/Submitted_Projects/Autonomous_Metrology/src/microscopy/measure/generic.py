"""Generic one-frame measurement: Otsu threshold + run lengths along the dominant axis (main's old edges.py).

Kept only as the agent tool's last resort (feature.measure_feature) when a challenge's own frame method finds
nothing; solve() never uses it. Runs shorter than 1 / tolerance px give no value (NaN): on live frames those were scan
streaks. Also defines Measurement, the agent tool's return type.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from microscopy.challenges import TargetSpec
from microscopy.imaging import denoise, normalize, pixel_size


@dataclass
class Measurement:
    value: float  # SI (m) or dimensionless ratio; NaN if nothing found
    value_px: float  # same in pixels (ratio for duty/ratio)
    n_samples: int  # how many runs / objects went into it
    spread: float  # relative spread of the samples (0 = perfectly consistent)
    method: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(b: np.ndarray) -> tuple[list[int], list[int], list[int]]:
    """Lengths of True runs, False runs, and start indices of True runs (runs touching the ends dropped)."""
    d = np.diff(np.r_[0, b.astype(int), 0])
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    on = [(s, e) for s, e in zip(starts, ends, strict=True) if s > 0 and e < len(b)]
    widths = [e - s for s, e in on]
    gaps = [on[i + 1][0] - on[i][1] for i in range(len(on) - 1)]
    return widths, gaps, [s for s, _ in on]


def _spread(x) -> float:
    x = np.asarray(x, float)
    return float(np.std(x) / np.mean(x)) if len(x) > 1 and np.mean(x) > 0 else 1.0


def measure_feature(img: np.ndarray, ro: dict, spec: TargetSpec) -> Measurement:
    a = denoise(normalize(img), 2.0)
    mask = a > threshold_otsu(a)
    gx = float(np.mean(np.abs(ndimage.sobel(a, 1))))
    gy = float(np.mean(np.abs(ndimage.sobel(a, 0))))
    vertical = gx >= gy  # features vary along x
    profile = mask.mean(axis=0 if vertical else 1) > 0.5
    widths, gaps, starts = _runs(profile)
    q = spec.quantity
    tilt = float((ro.get("stage") or {}).get("tilt", 0.0) or 0.0)
    px = float("nan")
    samples: list[float] = []
    if q in ("width", "height") and widths:
        samples = widths
        px = float(np.median(widths))
        if q == "height":
            px /= max(np.sin(tilt), 0.1)  # cartoon: sidewall band / sin(tilt)
    elif q == "gap" and gaps:
        samples = sorted(gaps)[: max(len(gaps) // 2, 1)]  # the narrower gaps
        px = float(np.median(samples))
    elif q == "pitch" and len(starts) > 1:
        samples = list(np.diff(starts))
        px = float(np.median(samples)) * (2.0 if "skip" in spec.hint else 1.0)
    elif q == "diameter":
        lab, n = ndimage.label(mask)
        if n:
            areas = ndimage.sum(mask, lab, range(1, n + 1))
            areas = areas[areas > 10]
            if len(areas):
                samples = list(np.sqrt(4 * areas / np.pi))
                px = float(np.max(samples) if "metalens" in spec.feature else np.median(samples))
    elif q == "duty" and widths and len(starts) > 1:
        samples = widths
        px = float(np.median(widths) / np.median(np.diff(starts)))
    elif q == "ratio" and len(widths) >= 2:
        w = sorted(widths)
        samples = w
        px = float(w[-1] / w[0])
    is_ratio = q in ("duty", "ratio")
    value = px if is_ratio else px * pixel_size(ro)
    details = {"vertical": vertical, "n_widths": len(widths), "n_gaps": len(gaps)}
    # Run lengths are whole pixels from a thresholded mask: +-1 px per run, so a run must be >= 1 / tolerance px
    # to carry the tolerance. On live frames the shorter runs were scan streaks (bursts of 2-3 rows): 3-7 px "widths"
    # read as 3e-7..9e-7 m on three different challenges. Such runs give no value.
    if q != "diameter" and samples:
        scale = float(np.median(samples))
        if scale < 1.0 / spec.tolerance:
            value = px = float("nan")
            details["no_value"] = f"runs of {scale:.0f} px: below 1/tolerance ({1.0 / spec.tolerance:.0f} px)"
    return Measurement(value, px, len(samples), _spread(samples), "otsu-runs", details)
