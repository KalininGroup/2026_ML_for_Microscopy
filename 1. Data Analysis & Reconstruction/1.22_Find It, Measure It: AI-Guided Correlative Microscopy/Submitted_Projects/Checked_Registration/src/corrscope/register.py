"""Place an AFM height map on the SEM grid and test that placement with slope physics.

A segmented backscatter detector sees surface slope: each quadrant's share of the total signal
changes linearly with the slope towards that quadrant. So for the right placement of the AFM
map, the AFM gradients explain part of every quadrant's share; for a wrong placement they
explain nothing. ``slope_shift_search`` scores every shift by that explained variance.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def bin_mean(a: np.ndarray, step: int) -> np.ndarray:
    rows, cols = a.shape[0] // step, a.shape[1] // step
    return a[: rows * step, : cols * step].reshape(rows, step, cols, step).mean(axis=(1, 3))


def place(afm: np.ndarray, afm_extent: dict, sem_shape: tuple[int, int], sem_extent: dict) -> np.ndarray:
    """Resample ``afm`` onto the SEM pixel grid from the stored frame coordinates (bilinear, NaN outside).

    Extents are dicts with xStart, xEnd, yStart, yEnd in the same length unit; row 0 is at yStart
    and column 0 at xStart for both frames.
    """
    rows, cols = sem_shape
    x = sem_extent["xStart"] + (np.arange(cols) + 0.5) / cols * (sem_extent["xEnd"] - sem_extent["xStart"])
    y = sem_extent["yStart"] + (np.arange(rows) + 0.5) / rows * (sem_extent["yEnd"] - sem_extent["yStart"])
    col = (x - afm_extent["xStart"]) / (afm_extent["xEnd"] - afm_extent["xStart"]) * afm.shape[1] - 0.5
    row = (y - afm_extent["yStart"]) / (afm_extent["yEnd"] - afm_extent["yStart"]) * afm.shape[0] - 0.5
    rr, cc = np.meshgrid(row, col, indexing="ij")
    return ndimage.map_coordinates(afm.astype(float), [rr, cc], order=1, mode="constant", cval=np.nan)


def shift_map(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    rows, cols = a.shape
    out[max(0, dy): rows - max(0, -dy), max(0, dx): cols - max(0, -dx)] = a[max(0, -dy): rows - max(0, dy), max(0, -dx): cols - max(0, dx)]
    return out


def quadrant_shares(quadrants: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    total = sum(np.nan_to_num(q) for q in quadrants.values())
    total = np.where(total == 0, np.nan, total)
    return {k: q / total for k, q in quadrants.items()}


def fit_slopes(gx: np.ndarray, gy: np.ndarray, targets: list[np.ndarray]) -> tuple[float, np.ndarray]:
    """Least squares of each target on (gx, gy, 1). Returns mean R^2 and the [n_targets, 2] gains."""
    design = np.column_stack([gx, gy, np.ones_like(gx)])
    coef, *_ = np.linalg.lstsq(design, np.column_stack(targets), rcond=None)
    resid = np.column_stack(targets) - design @ coef
    r2 = 1.0 - resid.var(axis=0) / np.maximum(np.column_stack(targets).var(axis=0), 1e-30)
    return float(r2.mean()), coef[:2].T


def slope_shift_search(afm_on_sem: np.ndarray, quadrants: dict[str, np.ndarray], step: int = 4, max_shift: int = 60,
                       smooth: float = 2.0, min_overlap: float = 0.6) -> dict:
    """Score every integer shift (in bins of ``step`` SEM pixels) of the AFM map by slope-explained variance."""
    shares = {k: bin_mean(v, step) for k, v in quadrant_shares(quadrants).items()}
    ok_bsd = np.all([np.isfinite(v) for v in shares.values()], axis=0)
    valid_full = ndimage.binary_erosion(np.isfinite(afm_on_sem), iterations=3 * step)
    z = ndimage.gaussian_filter(np.nan_to_num(afm_on_sem, nan=float(np.nanmean(afm_on_sem))), smooth)
    gy_full, gx_full = np.gradient(z)
    gx, gy, valid = bin_mean(gx_full, step), bin_mean(gy_full, step), bin_mean(valid_full.astype(float), step) == 1.0
    rows, cols = valid.shape
    m = max_shift
    r2 = np.full((2 * m + 1, 2 * m + 1), np.nan)
    gains: dict[tuple[int, int], np.ndarray] = {}
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            src = (slice(max(0, -dy), rows - max(0, dy)), slice(max(0, -dx), cols - max(0, dx)))
            dst = (slice(max(0, dy), rows - max(0, -dy)), slice(max(0, dx), cols - max(0, -dx)))
            both = valid[src] & ok_bsd[dst]
            if both.sum() < min_overlap * valid.sum() or both.sum() < 500:
                continue
            r2[dy + m, dx + m], gains[(dy, dx)] = fit_slopes(gx[src][both], gy[src][both], [v[dst][both] for v in shares.values()])
    iy, ix = np.unravel_index(np.nanargmax(r2), r2.shape)
    best = (int(iy - m), int(ix - m))
    far = [r2[j + m, i + m] for (j, i) in gains if max(abs(j - best[0]), abs(i - best[1])) > 5]
    g = gains[best]
    return {
        "best_shift_dy_dx_px": [best[0] * step, best[1] * step],
        "r2_at_best": round(float(r2[iy, ix]), 4),
        "r2_at_zero_shift": None if np.isnan(r2[m, m]) else round(float(r2[m, m]), 4),
        "highest_r2_elsewhere": round(float(max(far)), 4) if far else None,
        "median_r2": round(float(np.nanmedian(r2)), 4),
        "shifts_tried": int(np.isfinite(r2).sum()),
        "quadrant_response_angle_deg": {k: round(float(np.degrees(np.arctan2(g[i, 1], g[i, 0]))), 1) for i, k in enumerate(shares)},
        "quadrant_gain": {k: round(float(np.hypot(g[i, 0], g[i, 1])), 4) for i, k in enumerate(shares)},
        "r2_map": r2,
    }


def similarity(a: np.ndarray, angle_deg: float, scale: float, centre: tuple[float, float] | None = None) -> np.ndarray:
    """Rotate ``a`` by ``angle_deg`` (counter-clockwise in array axes: +x towards +y) and magnify it by ``scale``.

    The transform is about ``centre`` (row, col; default: the centroid of the finite pixels), so
    it does not move the middle of the field. Bilinear; NaN wherever a NaN pixel would contribute.
    """
    finite = np.isfinite(a)
    if centre is None:
        rr, cc = np.nonzero(finite)
        centre = (float(rr.mean()), float(cc.mean()))
    t = np.radians(angle_deg)
    # output pixel -> input pixel, in (row, col): the inverse rotation, divided by the scale
    m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) / scale
    offset = np.asarray(centre) - m @ np.asarray(centre)
    weight = ndimage.affine_transform(finite.astype(float), m, offset=offset, order=1, mode="constant", cval=0.0)
    value = ndimage.affine_transform(np.where(finite, a, 0.0), m, offset=offset, order=1, mode="constant", cval=0.0)
    return np.where(weight > 0.999, value / np.maximum(weight, 1e-9), np.nan)


def slope_similarity_search(afm_on_sem: np.ndarray, quadrants: dict[str, np.ndarray], angles: list[float], scales: list[float],
                            centre: tuple[float, float] | None = None, step: int = 4, max_shift: int = 6,
                            smooth: float = 2.0, min_overlap: float = 0.6) -> dict:
    """Score rotation x scale x shift of the AFM map by slope-explained variance (``slope_shift_search``).

    For every (angle, scale) the map is transformed about ``centre`` and the best shift within
    ``max_shift`` bins is taken. The value at angle 0 and scale 1 is the translation-only score,
    computed by the same code, so the two can be compared directly.
    """
    r2 = np.full((len(angles), len(scales)), np.nan)
    shifts = np.zeros((len(angles), len(scales), 2), dtype=int)
    for i, angle in enumerate(angles):
        for j, scale in enumerate(scales):
            moved = afm_on_sem if (angle == 0 and scale == 1) else similarity(afm_on_sem, angle, scale, centre)
            out = slope_shift_search(moved, quadrants, step=step, max_shift=max_shift, smooth=smooth, min_overlap=min_overlap)
            r2[i, j], shifts[i, j] = out["r2_at_best"], out["best_shift_dy_dx_px"]
    i, j = np.unravel_index(int(np.nanargmax(r2)), r2.shape)
    plain = slope_shift_search(afm_on_sem, quadrants, step=step, max_shift=max_shift, smooth=smooth, min_overlap=min_overlap)
    return {
        "best_angle_deg": float(angles[i]), "best_scale": float(scales[j]),
        "best_shift_dy_dx_px": [int(v) for v in shifts[i, j]], "r2_at_best": round(float(r2[i, j]), 4),
        "r2_translation_only": plain["r2_at_best"], "shift_translation_only_dy_dx_px": plain["best_shift_dy_dx_px"],
        "best_on_border": bool(i in (0, len(angles) - 1) or j in (0, len(scales) - 1)),
        "r2_grid": r2,
    }


def remove_plane(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    yy, xx = np.nonzero(valid)
    coef, *_ = np.linalg.lstsq(np.column_stack([xx, yy, np.ones_like(xx)]), z[valid], rcond=None)
    gy, gx = np.indices(z.shape)
    return z - (coef[0] * gx + coef[1] * gy + coef[2])


def height_agreement(pred: np.ndarray, afm: np.ndarray, erode: int = 10) -> dict:
    """Pearson r and RMS difference (same unit as the inputs) after removing a plane from both."""
    valid = ndimage.binary_erosion(np.isfinite(pred) & np.isfinite(afm), iterations=erode)
    if valid.sum() < 1000:
        return {"pixels": int(valid.sum())}
    x, y = remove_plane(np.nan_to_num(pred), valid)[valid], remove_plane(np.nan_to_num(afm), valid)[valid]
    x, y = x - x.mean(), y - y.mean()
    slope = float(x @ y / (x @ x))
    return {"pixels": int(valid.sum()), "pearson_r": round(float(x @ y / np.sqrt((x @ x) * (y @ y))), 4),
            "rms_pred": round(float(x.std()), 5), "rms_afm": round(float(y.std()), 5),
            "rms_difference": round(float((x - y).std()), 5), "best_scale_afm_per_pred": round(slope, 4),
            "rms_difference_after_scale": round(float((slope * x - y).std()), 5)}


def scale_by_block(pred: np.ndarray, afm: np.ndarray, valid: np.ndarray, blocks: int = 3, min_pixels: int = 1000) -> list[dict]:
    """Best height scale (AFM per ``pred``, least squares) and Pearson r in each of ``blocks`` x ``blocks`` parts.

    Answers "is one scale factor right everywhere?": the maps should already have their plane
    removed; inside each block only the mean is removed. Blocks with fewer than ``min_pixels``
    valid pixels are left out. A block with little relief gives a noisy scale: read it with its
    r and RMS (same unit as the inputs).
    """
    rows = []
    r_edges = np.linspace(0, pred.shape[0], blocks + 1).astype(int)
    c_edges = np.linspace(0, pred.shape[1], blocks + 1).astype(int)
    for i in range(blocks):
        for j in range(blocks):
            part = (slice(r_edges[i], r_edges[i + 1]), slice(c_edges[j], c_edges[j + 1]))
            m = valid[part]
            if m.sum() < min_pixels:
                continue
            x, y = pred[part][m], afm[part][m]
            x, y = x - x.mean(), y - y.mean()
            rows.append({"block_row": i, "block_col": j, "pixels": int(m.sum()),
                         "pearson_r": round(float(x @ y / np.sqrt((x @ x) * (y @ y))), 4),
                         "best_scale_afm_per_pred": round(float(x @ y / (x @ x)), 4),
                         "rms_pred": round(float(x.std()), 5), "rms_afm": round(float(y.std()), 5)})
    return rows


def regression_shift_search(moving: list[np.ndarray], fixed: list[np.ndarray], max_shift: int = 40,
                            min_overlap: float = 0.5, exclude: int = 5) -> dict:
    """Score every integer shift of the ``moving`` maps by how much of the ``fixed`` maps they explain.

    The general form of ``slope_shift_search`` for fields without BSD quadrants: any physical link
    between two channels that holds only at the right placement can be tested this way (mean R^2
    of a least-squares fit with an intercept; NaN marks pixels without data). A shift (dy, dx)
    means the moving maps are displaced down and right by that many pixels of the given grid.
    """
    ok_m = np.all([np.isfinite(a) for a in moving], axis=0)
    ok_f = np.all([np.isfinite(a) for a in fixed], axis=0)
    mov = [np.nan_to_num(a) for a in moving] + [np.ones(ok_m.shape)]
    fix = [np.nan_to_num(a) for a in fixed]
    rows, cols = ok_m.shape
    m = max_shift
    r2 = np.full((2 * m + 1, 2 * m + 1), np.nan)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            src = (slice(max(0, -dy), rows - max(0, dy)), slice(max(0, -dx), cols - max(0, dx)))
            dst = (slice(max(0, dy), rows - max(0, -dy)), slice(max(0, dx), cols - max(0, -dx)))
            both = ok_m[src] & ok_f[dst]
            if both.sum() < min_overlap * min(ok_m.sum(), ok_f.sum()) or both.sum() < 500:
                continue
            x = np.column_stack([a[src][both] for a in mov])
            y = np.column_stack([a[dst][both] for a in fix])
            coef = np.linalg.lstsq(x.T @ x, x.T @ y, rcond=None)[0]  # normal equations: few columns, many rows
            r2[dy + m, dx + m] = float(np.mean(1.0 - (y - x @ coef).var(axis=0) / np.maximum(y.var(axis=0), 1e-30)))
    iy, ix = np.unravel_index(np.nanargmax(r2), r2.shape)
    far = r2.copy()
    far[max(0, iy - exclude): iy + exclude + 1, max(0, ix - exclude): ix + exclude + 1] = np.nan
    return {
        "best_shift_dy_dx": [int(iy - m), int(ix - m)],
        "r2_at_best": round(float(r2[iy, ix]), 4),
        "r2_at_zero_shift": None if np.isnan(r2[m, m]) else round(float(r2[m, m]), 4),
        "highest_r2_elsewhere": None if np.all(np.isnan(far)) else round(float(np.nanmax(far)), 4),
        "median_r2": round(float(np.nanmedian(r2)), 4),
        "shifts_tried": int(np.isfinite(r2).sum()),
        "r2_map": r2,
    }
