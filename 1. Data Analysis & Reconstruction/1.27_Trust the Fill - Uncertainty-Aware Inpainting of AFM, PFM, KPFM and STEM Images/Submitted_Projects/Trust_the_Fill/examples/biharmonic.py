"""Biharmonic continuation of all gaps with measured pixels held fixed (issue #17).

Point a method at ``examples.biharmonic:predict``. Every parameter lives in
``params`` (see ``DEFAULTS``).

Model
    Inside each gap the fill u solves the discrete biharmonic equation
    Δ²u = 0 (13-point stencil, the Laplacian of the 5-point Laplacian). The
    measured pixels within two pixels (L1) of a gap enter as fixed values
    (Dirichlet data for u and, through the two-pixel ring, its normal slope).
    The fill is C¹-smooth into the measurements and reproduces linear ramps
    inside closed holes.
    Unlike harmonic interpolation it obeys no maximum principle: it can
    overshoot the surrounding values, most visibly next to steps.

Solver
    Discretisation, region split and sparse solve are those of
    ``skimage.restoration.inpaint_biharmonic(..., split_into_regions=True)``.
    We call its per-region routine ourselves, for three reasons. Each region
    can fall back on its own. Runtime is recorded per region. And the public
    function always clips its output to the visible [min, max]. That clip is
    silent and hides overshoot, so here clipping is the explicit
    ``clip`` parameter. With ``clip="visible"`` and float64 input the result
    equals the public function (see tests). Here we always solve in float64,
    standardised by the visible pixels. The public function keeps float32
    input (the challenge data) in float32, which moved large open regions by
    up to 0.25 of the visible range in a Train check. This uses a private
    skimage helper, pinned through ``scikit-image==0.26.0`` in
    requirements-eval.txt.

Image border
    A gap that touches the image border is solved with the stencil truncated
    at the border, as in scikit-image. No values outside the image are
    invented. The border acts as a free, nearly flat edge. Interior holes
    reproduce a linear ramp exactly. At the border the fill bends towards
    zero slope: up to half a pixel step in the border pixel, below 1 % of a
    step three pixels inwards (see tests). Rows or columns that are entirely
    missing simply form a large region, bounded by the rows (columns) on
    either side, or by one side and the free border.

Fallback rule (per region, in this order)
    ``size``       the region has more than ``max_region_pixels`` pixels
                   (solver cost guard).
    ``error``      the sparse solver raised an exception.
    ``nonfinite``  the solution contains NaN or Inf.
    ``excursion``  the solution leaves the visible range by more than
                   ``max_excursion`` visible ranges (blow-up guard). A large
                   region held on one side only, such as a cutoff block, can
                   do this. On Train 4 of 150 cases had such a region.
    Such a region is filled with ``trustfill.reference:axes`` for the same
    input. At cutoff that is the visible median. Count, pixels and reasons are
    recorded in the metadata.

Depth limit (per pixel)
    A missing pixel more than ``max_depth`` pixels (Euclidean) from the
    nearest measured pixel also takes the axes value. The image border is no
    measurement. Biharmonic continuation extrapolates with its boundary
    slope, which helps near the data but drifts far from it. A cutoff block
    is the extreme case: biharmonic for its first rows, the visible median
    below. The default 8 was chosen once on Train cases of rotation 1. There
    biharmonic beat axes up to 4–8 px from the data and lost beyond 8 px,
    both in closed holes and in holes that touch the border. The switch is
    hard, so a seam can appear at this distance. ``null`` disables the limit.

Overshoot
    ``overshoot_pixels`` counts filled pixels outside the visible [min, max]
    of the whole image, measured before any clip. ``overshoot_max`` is the
    largest excursion in units of the visible range.
    ``local_overshoot_pixels`` counts solved pixels outside the [min, max] of
    the measured ring (L1 ≤ 2) around their own region. This is ringing at
    steps.

Statistics (mean, std, min, max) come from visible pixels only. The solve
runs in visible-standardised units. Measured pixels are copied back
unchanged. Nothing besides ``x`` is read, and the result is deterministic.
"""

import time
from collections import Counter

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.restoration.inpaint import (
    _get_neigh_coef,
    _inpaint_biharmonic_single_region,
)

from trustfill.api import Input, Prediction
from trustfill.reference import axes

DEFAULTS = {
    # Regions larger than this go straight to the axes fallback.
    "max_region_pixels": 65536,
    # Pixels farther than this from any measurement take the axes value;
    # None disables (pure biharmonic, including the whole cutoff block).
    "max_depth": 8.0,
    # Blow-up guard in visible ranges beyond visible min/max; None disables.
    "max_excursion": 1.0,
    # False keeps the raw solution; "visible" clips filled pixels to the
    # visible [min, max] like skimage's public function.
    "clip": False,
}
RADIUS = 2  # half-width of the biharmonic stencil
_CROSS = ndi.generate_binary_structure(2, 1)
_REACH = ndi.iterate_structure(_CROSS, RADIUS)  # L1 ball of radius 2
_COEF, _COEF_IDX, _COEF_VALS = _get_neigh_coef(
    (2 * RADIUS + 1,) * 2, (RADIUS,) * 2, dtype=np.float64
)
_OFFSETS = _COEF_IDX - RADIUS


def regions(mask: np.ndarray) -> tuple[np.ndarray, list]:
    """Independent gap regions as in skimage: stencils of different regions never meet."""
    labeled = label(ndi.binary_dilation(mask, structure=_CROSS))
    labeled *= mask
    return labeled, ndi.find_objects(labeled)


def _solve_region(work: np.ndarray, roi: tuple, region: np.ndarray) -> np.ndarray:
    """Solve one region inside its ROI (bounding box + stencil radius)."""
    out = np.ascontiguousarray(work[roi])[..., np.newaxis]
    strides = np.array([s // out.strides[-2] for s in out[..., 0].strides])
    raveled = np.sum(_OFFSETS * strides[:, np.newaxis], axis=0)
    _inpaint_biharmonic_single_region(out, region, out, _COEF, _COEF_VALS, raveled)
    return out[..., 0][region]


def predict(x: Input) -> Prediction:
    start = time.perf_counter()
    cfg = {**DEFAULTS, **x.config}
    if cfg["clip"] not in (False, None, "visible"):
        raise ValueError(f"clip must be false or 'visible', got {cfg['clip']!r}")
    mask = np.asarray(x.mask, dtype=bool)
    visible = x.image[~mask].astype(np.float64)
    center = float(visible.mean())
    scale = float(visible.std()) or 1.0
    work = np.where(mask, 0.0, (x.image.astype(np.float64) - center) / scale)
    low, high = (visible.min() - center) / scale, (visible.max() - center) / scale
    span = (high - low) or 1.0
    limit = cfg["max_excursion"]

    deep = np.zeros_like(mask)
    if cfg["max_depth"] is not None:
        deep = mask & (ndi.distance_transform_edt(mask) > cfg["max_depth"])

    labeled, boxes = regions(mask)
    filled = work.copy()
    solved = np.zeros_like(mask)
    reasons, local_overshoot, solver_seconds, sizes = Counter(), 0, 0.0, []
    for index, box in enumerate(boxes, 1):
        if box is None:
            continue
        roi = tuple(
            slice(max(s.start - RADIUS, 0), min(s.stop + RADIUS, n))
            for s, n in zip(box, mask.shape)
        )
        region = labeled[roi] == index
        sizes.append(int(region.sum()))
        if sizes[-1] > cfg["max_region_pixels"]:
            reasons["size"] += 1
            continue
        tick = time.perf_counter()
        try:
            values = _solve_region(work, roi, region)
        except Exception:  # noqa: BLE001 - preserve fallback on sparse solver failures
            reasons["error"] += 1
            continue
        finally:
            solver_seconds += time.perf_counter() - tick
        if not np.all(np.isfinite(values)):
            reasons["nonfinite"] += 1
            continue
        if limit is not None and (
            values.min() < low - limit * span or values.max() > high + limit * span
        ):
            reasons["excursion"] += 1
            continue
        ring = ndi.binary_dilation(region, structure=_REACH) & ~mask[roi]
        ring_values = work[roi][ring]
        kept = values[~deep[roi][region]]
        tolerance = 1e-9 * span
        local_overshoot += int(
            np.sum(
                (kept < ring_values.min() - tolerance)
                | (kept > ring_values.max() + tolerance)
            )
        )
        filled[roi][region] = values
        solved[roi][region] = True

    fallback = mask & (~solved | deep)
    if fallback.any():
        reference = axes(x).mean.astype(np.float64)
        filled[fallback] = (reference[fallback] - center) / scale

    raw = filled[mask]
    outside = (raw < low) | (raw > high)
    excess = np.maximum(low - raw, raw - high)
    clipped = 0
    if cfg["clip"] == "visible":
        clipped = int(outside.sum())
        filled[mask] = np.clip(raw, low, high)

    result = np.array(x.image, dtype=np.float64)
    result[mask] = filled[mask] * scale + center
    return Prediction(
        result,
        metadata={
            "regions": len(sizes),
            "largest_region": max(sizes, default=0),
            "fallback_regions": int(sum(reasons.values())),
            "fallback_pixels": int(fallback.sum()),
            "depth_fallback_pixels": int((deep & solved).sum()),
            "fallback_reasons": dict(sorted(reasons.items())),
            "overshoot_pixels": int(outside.sum()),
            "overshoot_max": float(max(excess.max(initial=0.0), 0.0) / span),
            "local_overshoot_pixels": local_overshoot,
            "clipped_pixels": clipped,
            "solver_seconds": round(solver_seconds, 4),
            "seconds": round(time.perf_counter() - start, 4),
            "params": cfg,
        },
    )
