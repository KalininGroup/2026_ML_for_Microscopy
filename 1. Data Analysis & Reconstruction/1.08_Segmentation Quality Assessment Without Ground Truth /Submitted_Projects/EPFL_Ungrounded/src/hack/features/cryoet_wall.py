"""Image-based features of one cryo-ET prediction: does the label follow the dark vesicle walls?

Moved from notebooks/sam/06_cryoet_wall_profile and 07_cryoet_lost_vesicles, which explain and illustrate them.
Nothing here reads the ground truth or the other predictions. All four features are higher when better:
- `precision`: how much of the label lies on dark wall,
- `completeness`: how much of the dark wall along the circles fitted to the label is labelled,
- `thickness`: how much of the width of the dark line the label fills,
- `vesicle_recall`: share of the strong dark rings of the image that have a label.

    z = normalise(image)
    candidates = find_candidates(z)      # slow (minutes), once per tomogram
    feats = wall_features(z, mask, candidates)

Some constants (the thickness rule, CUTOFF) were chosen in the notebooks after seeing the 5 GT tomograms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import fft
from scipy import ndimage as ndi

FEATURES = ["precision", "completeness", "thickness", "vesicle_recall"]

MIN_SIZE = 500  # voxels; smaller objects are not treated as vesicles
RADIUS = (7, 22)  # accepted circle radius in voxels (11 to 35 nm)
MAX_RESIDUAL = 2.5  # accepted spread of the label around its circle, in voxels
HALF_WALL = 2  # the wall is the fitted radius +/- 2 voxels
OFFSETS = np.arange(-10, 11)  # positions along a ray, relative to the fitted radius
ANGLES = np.linspace(0, 2 * np.pi, 72, endpoint=False)
FINE = np.arange(-8, 8.01, 0.25)  # finer steps, to measure thickness

RADII = np.arange(8, 21)  # ring template radii in voxels
SECTORS = 8
MIN_STRENGTH = 0.8  # weaker candidates are not kept
CUTOFF = 1.2  # ring strength above which a candidate counts as a vesicle
COVERED = 0.2  # a candidate is covered if at least 20 % of its ring has a label


def normalise(image: np.ndarray, sigma: float = 20) -> np.ndarray:
    """Subtract the local mean and divide by the local spread, slice by slice. Negative = darker than around."""
    image = np.asarray(image, dtype=np.float32)
    s = (0, sigma, sigma)
    mean = ndi.gaussian_filter(image, s)
    var = ndi.gaussian_filter(image**2, s) - mean**2
    return (image - mean) / np.sqrt(np.maximum(var, 1e-12))


def objects(mask: np.ndarray) -> np.ndarray:
    """Label the 26-connected components of MIN_SIZE voxels or more."""
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= MIN_SIZE
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab]


# ---------- along the rings of the prediction ----------

def _fit_circle(x, y):
    cx, cy, c = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x**2 + y**2, rcond=None)[0]
    r = np.sqrt(max(c + cx**2 + cy**2, 0))
    return cx, cy, r, np.std(np.hypot(x - cx, y - cy) - r)


def fit_rings(lab: np.ndarray) -> list[tuple]:
    """One circle (object, slice, cx, cy, r) per object and slice, when a circle fits."""
    rings = []
    for i, box in enumerate(ndi.find_objects(lab), 1):
        for k, plane in enumerate(lab[box] == i):
            y, x = np.nonzero(plane)
            if len(y) < 40:
                continue
            cx, cy, r, residual = _fit_circle(x + box[2].start, y + box[1].start)
            if RADIUS[0] < r < RADIUS[1] and residual < MAX_RESIDUAL:
                rings.append((i, box[0].start + k, cx, cy, r))
    return rings


def _thickness(z, lab, rings):
    thickness, values = [], []
    for i, k, cx, cy, r in rings:
        rr = r + FINE[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        t = (ndi.map_coordinates(lab[k], at, order=0) == i).sum(1) * 0.25
        thickness.append(t[t > 0])
        values.append(ndi.map_coordinates(z[k], at, order=1, cval=np.nan)[t > 0])
    profile = np.nanmean(np.concatenate(values), axis=0)
    centre = profile.argmin()
    light = (profile[:centre].max() + profile[centre:].max()) / 2
    width = (profile[np.abs(FINE) < 6] < (profile[centre] + light) / 2).sum() * 0.25
    return np.minimum(np.concatenate(thickness), width).mean() / width


def ring_features(z: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """precision, completeness and thickness of one prediction. NaN when no circle fits."""
    lab = objects(mask)
    rings = fit_rings(lab)
    if not rings:
        return dict.fromkeys(FEATURES[:3], np.nan)
    wall = np.zeros(mask.shape, bool)
    on_label = []
    for i, k, cx, cy, r in rings:
        rr = r + OFFSETS[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        who = ndi.map_coordinates(lab[k], at, order=0)
        value = ndi.map_coordinates(z[k], at, order=1, cval=np.nan)
        value[(who > 0) & (who != i)] = np.nan  # ignore the walls of neighbouring vesicles
        on_label.append(value[(who[:, 6:15] == i).any(1)])
        y0, x0 = max(int(cy - r - 4), 0), max(int(cx - r - 4), 0)
        yy, xx = np.ogrid[y0:min(int(cy + r + 5), z.shape[1]), x0:min(int(cx + r + 5), z.shape[2])]
        wall[k, y0:y0 + yy.shape[0], x0:x0 + xx.shape[1]] |= np.abs(np.hypot(yy - cy, xx - cx) - r) <= HALF_WALL
    profile = np.nanmean(np.concatenate(on_label), axis=0)
    # Rescale so that the average wall centre is 1 and the average surroundings are 0
    dark = profile[9:12].mean()
    light = (profile[2:5].mean() + profile[16:19].mean()) / 2

    def membrane(where):
        return float(((light - z[where]) / (light - dark)).sum())

    inside, missed = membrane(mask), max(membrane(wall & ~mask), 0)
    return {"precision": inside / mask.sum(), "completeness": inside / (inside + missed),
            "thickness": float(_thickness(z, lab, rings))}


# ---------- rings of the image without a label ----------

def ring_strength(z: np.ndarray, workers: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """For every voxel: the strength of the best ring centred there, and its radius."""
    smooth = ndi.gaussian_filter1d(z, 2, axis=0).astype(np.float32)
    h = 32
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    dist, angle = np.hypot(yy, xx), np.arctan2(yy, xx)
    shape = [fft.next_fast_len(n + 2 * h, real=True) for n in z.shape[1:]]
    spectrum = fft.rfft2(smooth, shape, workers=workers)
    best, radius = np.full(z.shape, -np.inf, np.float32), np.zeros(z.shape, np.float32)
    for r in RADII:
        sectors = []
        for a in range(SECTORS):
            here = np.abs(np.angle(np.exp(1j * (angle - 2 * np.pi * a / SECTORS)))) <= np.pi / SECTORS
            wall = here & (np.abs(dist - r) <= 1.5)
            inner = here & (dist < r - 3) & (dist >= r - 7)
            outer = here & (dist > r + 3) & (dist <= r + 6)
            kernel = (inner / inner.sum() + outer / outer.sum()) / 2 - wall / wall.sum()
            k = fft.rfft2(kernel[::-1, ::-1].astype(np.float32), shape)
            sectors.append(fft.irfft2(spectrum * k, shape, workers=workers)[:, h:h + z.shape[1], h:h + z.shape[2]])
        # average of the weaker sectors (ranks 2 to 5 of 8): asks for wall nearly all around
        strength = np.sort(np.stack(sectors), axis=0)[1:5].mean(0)
        better = strength > best
        best[better], radius[better] = strength[better], r
    return best, radius


def find_candidates(z: np.ndarray, workers: int = -1) -> pd.DataFrame:
    """Local maxima of the ring strength, strongest first, keeping one per vesicle."""
    best, radius = ring_strength(z, workers)
    k, y, x = np.nonzero((best == ndi.maximum_filter(best, (9, 15, 15))) & (best > MIN_STRENGTH))
    kept = []
    for j in np.argsort(-best[k, y, x]):
        c = (k[j], y[j], x[j], radius[k[j], y[j], x[j]], best[k[j], y[j], x[j]])
        if not any(np.hypot(c[1] - b[1], c[2] - b[2]) < 0.8 * max(c[3], b[3]) and abs(c[0] - b[0]) < 14 for b in kept):
            kept.append(c)
    return pd.DataFrame(kept, columns=["z", "y", "x", "radius", "strength"]).astype({"z": int, "y": int, "x": int})


def covered(mask: np.ndarray, candidates: pd.DataFrame) -> np.ndarray:
    """For each candidate: does the label (within 2 slices) cover at least COVERED of its ring (radius +/- 3)?"""
    out = np.zeros(len(candidates), bool)
    for j, c in enumerate(candidates.itertuples()):
        rr = c.radius + np.arange(-3, 4)[None]
        at = [c.y + rr * np.sin(ANGLES)[:, None], c.x + rr * np.cos(ANGLES)[:, None]]
        near = mask[max(c.z - 2, 0):c.z + 3].any(0)
        out[j] = ndi.map_coordinates(near.astype(np.uint8), at, order=0).any(1).mean() >= COVERED
    return out


def vesicle_recall(mask: np.ndarray, candidates: pd.DataFrame) -> float:
    """Share of the strong rings of the image that have a label. 1 when the image has no strong ring."""
    strong = candidates[candidates["strength"] >= CUTOFF]
    return float(covered(mask, strong).mean()) if len(strong) else 1.0


def wall_features(z: np.ndarray, mask: np.ndarray, candidates: pd.DataFrame) -> dict[str, float]:
    return ring_features(z, mask) | {"vesicle_recall": vesicle_recall(mask, candidates)}
