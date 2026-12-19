"""Quality Gate: spot finding, beam centre and keep/drop decision per frame."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from .config import Experiment


@dataclass
class Spots:
    xy: np.ndarray          # (n, 2) x (column), y (row) in pixels
    intensity: np.ndarray   # (n,) background-subtracted sum in r < 3.5 px
    center: np.ndarray      # (2,) beam centre x, y


@dataclass
class QualityReport:
    frame: str
    keep: bool
    reason: str
    n_spots: int
    background: float
    max_count: float
    center_x: float
    center_y: float

    def to_dict(self):
        return asdict(self)


def beam_center(im: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """Direct beam: brightest smoothed region, then weighted centroid within 6 px."""
    sm = ndimage.gaussian_filter(np.where(gap, 0.0, im), 2)
    cy, cx = np.unravel_index(sm.argmax(), sm.shape)
    y0, y1 = max(cy - 7, 0), min(cy + 8, im.shape[0])
    x0, x1 = max(cx - 7, 0), min(cx + 8, im.shape[1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    w = np.where(np.hypot(yy - cy, xx - cx) < 6, im[y0:y1, x0:x1], 0.0)
    if w.sum() <= 0:
        return np.array([cx, cy], float)
    return np.array([(w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()])


def find_spots(frame: np.ndarray, exp: Experiment = Experiment(), sigma_thr: float = 6.0) -> Spots:
    im = frame.astype(float)
    gap = exp.gap_mask() if im.shape == exp.shape else np.zeros(im.shape, bool)
    center = beam_center(im, gap)
    bg = ndimage.median_filter(im, size=15)
    sig = im - bg
    thr = sigma_thr * np.sqrt(bg + 1) + 8
    yy, xx = np.indices(im.shape)
    mask = (ndimage.gaussian_filter(sig, 1) > thr / 2.5) & ~gap
    mask &= np.hypot(yy - center[1], xx - center[0]) > exp.beam_stop_px
    lab, n = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        if m.sum() < 4:
            continue
        wv = np.clip(sig[sl][m], 0, None)
        if wv.sum() <= 0:
            continue
        y0 = (wv * yy[sl][m]).sum() / wv.sum()
        x0 = (wv * xx[sl][m]).sum() / wv.sum()
        r0, r1 = int(max(y0 - 4, 0)), int(min(y0 + 5, im.shape[0]))
        c0, c1 = int(max(x0 - 4, 0)), int(min(x0 + 5, im.shape[1]))
        win = np.hypot(yy[r0:r1, c0:c1] - y0, xx[r0:r1, c0:c1] - x0) < 3.5
        inten = sig[r0:r1, c0:c1][win].sum()
        out.append((x0, y0, inten))
    arr = np.array(out, float).reshape(-1, 3)
    center = refine_center_friedel(arr[:, :2], center)
    return Spots(arr[:, :2], arr[:, 2], center)


def refine_center_friedel(xy: np.ndarray, center: np.ndarray, tol: float = 4.0) -> np.ndarray:
    """Shift the centre to the mean midpoint of Friedel pairs (q, -q); max 3 px per frame."""
    c = np.asarray(center, float).copy()
    if len(xy) < 2:
        return c
    for _ in range(3):
        d = xy - c
        mids = []
        for i in range(len(d)):
            dist = np.linalg.norm(d + d[i], axis=1)
            dist[i] = np.inf
            j = dist.argmin()
            if dist[j] < tol:
                mids.append((d[i] + d[j]) / 2)
        if len(mids) >= 3:
            shift = np.mean(mids, axis=0)
            if np.linalg.norm(shift) < 3:
                c += shift
    return c


def assess(frame_name: str, frame: np.ndarray, spots: Spots, min_spots: int = 6) -> QualityReport:
    info = np.iinfo(frame.dtype).max if np.issubdtype(frame.dtype, np.integer) else np.inf
    mx = float(frame.max())
    n = len(spots.xy)
    if mx >= 0.98 * info:
        keep, reason = False, "saturated"
    elif n < min_spots:
        keep, reason = False, f"too few spots ({n} < {min_spots})"
    else:
        keep, reason = True, "ok"
    return QualityReport(frame_name, keep, reason, n, float(np.median(frame)), mx,
                         float(spots.center[0]), float(spots.center[1]))
