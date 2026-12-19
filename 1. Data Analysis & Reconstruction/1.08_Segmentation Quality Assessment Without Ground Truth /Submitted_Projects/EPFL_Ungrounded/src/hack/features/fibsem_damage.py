"""Known damages to a FIB-SEM label, for the damage test of the T011 checks (and later T015).

Each function takes a label (uint8, classes 0-4) and returns a damaged copy; sizes are in nm so that a damage means
the same thing at every pixel size. A damage that cannot be placed (no room in the target class) returns the label
unchanged, so callers should compare with the original.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from hack.features.fibsem import CLASSES, LAMELLA


def _disk(radius_px: float) -> np.ndarray:
    r = max(int(np.ceil(radius_px)), 0)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return yy**2 + xx**2 <= max(radius_px, 0.5) ** 2


def blob(label: np.ndarray, cls: int, into: int, radius_nm: float, pixel_nm: float,
         rng: np.random.Generator) -> np.ndarray:
    """A disk of class `cls`, placed at random entirely inside class `into` (e.g. a crack in vacuum)."""
    r = radius_nm / pixel_nm
    room = ndi.distance_transform_edt(np.pad(label == into, 1))[1:-1, 1:-1] > r + 1
    centres = np.flatnonzero(room)
    out = label.copy()
    if centres.size == 0:
        return out
    cy, cx = np.unravel_index(rng.choice(centres), label.shape)
    d = _disk(r)
    h = d.shape[0] // 2
    sl = (slice(cy - h, cy + h + 1), slice(cx - h, cx + h + 1))
    out[sl][d] = cls
    return out


def grow(label: np.ndarray, cls: int, into: int, px: int) -> np.ndarray:
    """Class `cls` takes the pixels of class `into` within `px` pixels of it: a boundary moved by `px`."""
    if px <= 0:
        return label.copy()
    near = ndi.binary_dilation(label == cls, iterations=px)
    out = label.copy()
    out[near & (label == into)] = cls
    return out


def remove(label: np.ndarray, cls: int, fill: int = LAMELLA, share: float = 1.0,
           rng: np.random.Generator | None = None) -> np.ndarray:
    """A share of the pieces of class `cls` (largest first when `rng` is None, else at random) become `fill`,
    e.g. cracks deleted and called lamella."""
    lab, n = ndi.label(label == cls, structure=np.ones((3, 3), bool))
    out = label.copy()
    if n == 0:
        return out
    ids = np.arange(1, n + 1)
    if rng is None:
        ids = ids[np.argsort(np.bincount(lab.ravel())[1:])[::-1]]
    else:
        ids = rng.permutation(ids)
    k = int(np.ceil(share * n))
    out[np.isin(lab, ids[:k])] = fill
    return out


def speckle(label: np.ndarray, n: int, size_nm: float, pixel_nm: float, rng: np.random.Generator) -> np.ndarray:
    """`n` small squares of side `size_nm`, each of a random class different from the pixel it lands on."""
    out = label.copy()
    s = max(int(round(size_nm / pixel_nm)), 1)
    h, w = label.shape
    for _ in range(n):
        y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
        here = int(label[y, x])
        out[y:y + s, x:x + s] = rng.choice([k for k in CLASSES if k != here])
    return out
