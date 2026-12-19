"""How much of a channel is explained by composition and how much by relief.

Every channel is regressed on a set of composition predictors (for example EDS maps), on a set
of relief predictors (derived from the AFM height) and on both. The fit is always scored on
spatial blocks that were left out of the fit, so a number here is a prediction, not a fit.
The split of the explained variance follows the usual partition: what only composition adds,
what only relief adds, and what either could explain (shared).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def relief_features(height: np.ndarray, smooth: float = 1.0, highpass: float = 20.0) -> dict[str, np.ndarray]:
    """Slope, slope magnitude, curvature, band-limited height and plane-removed height (NaN outside the field)."""
    valid = np.isfinite(height)
    filled = np.where(valid, height, np.nanmean(height))
    z = ndimage.gaussian_filter(filled, smooth)
    gy, gx = np.gradient(z)
    weight = np.maximum(ndimage.gaussian_filter(valid.astype(float), highpass), 1e-6)
    background = ndimage.gaussian_filter(np.where(valid, filled, 0.0), highpass) / weight
    yy, xx = np.nonzero(valid)
    plane, *_ = np.linalg.lstsq(np.column_stack([xx, yy, np.ones_like(xx)]), height[valid], rcond=None)
    rr, cc = np.indices(height.shape)
    out = {"slope_x": gx, "slope_y": gy, "slope_abs": np.hypot(gx, gy), "curvature": ndimage.laplace(z),
           "height_highpass": filled - background, "height": filled - (plane[0] * cc + plane[1] * rr + plane[2])}
    # the filters reach across the edge of the field: drop a margin there
    inner = ndimage.binary_erosion(valid, iterations=int(3 * smooth) + 1)
    return {k: np.where(inner, v, np.nan) for k, v in out.items()}


def block_folds(valid: np.ndarray, n_blocks: int = 4, n_folds: int = 4, gap: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Fold number per pixel from an ``n_blocks`` x ``n_blocks`` grid over the valid area, and a mask of
    pixels closer than ``gap`` to a block border (these are kept out of the training side)."""
    rows, cols = np.nonzero(valid)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    rr, cc = np.indices(valid.shape)
    fr = np.clip((rr - r0) * n_blocks / (r1 - r0), 0, n_blocks - 1e-9)
    fc = np.clip((cc - c0) * n_blocks / (c1 - c0), 0, n_blocks - 1e-9)
    # a Latin-square pattern, so every fold holds one block of each row and each column of blocks
    fold = (fr.astype(int) + fc.astype(int)) % n_folds
    edge_r = np.abs(fr - np.round(fr)) * (r1 - r0) / n_blocks
    edge_c = np.abs(fc - np.round(fc)) * (c1 - c0) / n_blocks
    return fold, (np.minimum(edge_r, edge_c) < gap)


def held_out_r2(predictors: list[np.ndarray], target: np.ndarray, fold: np.ndarray, near_border: np.ndarray,
                valid: np.ndarray) -> float:
    """Least squares of ``target`` on the predictors, scored on the left-out blocks (pooled over folds).

    Returns 1 - SSE / SST, where SST is taken around the mean of the training blocks, so a model
    that is worse than a constant gives a negative number.
    """
    if not predictors:
        return 0.0
    x = np.column_stack([p[valid] for p in predictors])
    y, f, edge = target[valid], fold[valid], near_border[valid]
    sse = sst = 0.0
    for k in np.unique(f):
        train, test = (f != k) & ~edge, f == k
        mean, scale = x[train].mean(axis=0), x[train].std(axis=0) + 1e-12
        design = np.column_stack([(x[train] - mean) / scale, np.ones(train.sum())])
        coef, *_ = np.linalg.lstsq(design, y[train], rcond=None)
        pred = np.column_stack([(x[test] - mean) / scale, np.ones(test.sum())]) @ coef
        sse += float(((y[test] - pred) ** 2).sum())
        sst += float(((y[test] - y[train].mean()) ** 2).sum())
    return 1.0 - sse / max(sst, 1e-30)


def fit_r2(predictors: list[np.ndarray], target: np.ndarray, valid: np.ndarray) -> float:
    """The same least squares fitted and scored on all pixels: a fit, shown next to the prediction."""
    if not predictors:
        return 0.0
    design = np.column_stack([p[valid] for p in predictors] + [np.ones(int(valid.sum()))])
    design = design / np.maximum(np.abs(design).max(axis=0), 1e-30)
    coef, *_ = np.linalg.lstsq(design, target[valid], rcond=None)
    return float(1.0 - (target[valid] - design @ coef).var() / max(target[valid].var(), 1e-30))


def partition(target: np.ndarray, composition: list[np.ndarray], relief: list[np.ndarray], n_blocks: int = 4,
              gap: int = 3, min_pixels: int = 500) -> dict:
    """Held-out explained variance of ``target`` by composition, by relief and by both, and its split."""
    valid = np.isfinite(target) & np.all([np.isfinite(p) for p in composition + relief], axis=0)
    if valid.sum() < min_pixels:
        return {"pixels": int(valid.sum()), "note": "too few common pixels"}
    fold, edge = block_folds(valid, n_blocks=n_blocks, gap=gap)
    r2c = held_out_r2(composition, target, fold, edge, valid)
    r2r = held_out_r2(relief, target, fold, edge, valid)
    r2b = held_out_r2(composition + relief, target, fold, edge, valid)
    return {"pixels": int(valid.sum()), "r2_composition": round(r2c, 4), "r2_relief": round(r2r, 4),
            "r2_both": round(r2b, 4), "only_composition": round(r2b - r2r, 4), "only_relief": round(r2b - r2c, 4),
            "shared": round(r2c + r2r - r2b, 4), "unexplained": round(1.0 - r2b, 4),
            "fit_r2_composition": round(fit_r2(composition, target, valid), 4), "fit_r2_relief": round(fit_r2(relief, target, valid), 4),
            "fit_r2_both": round(fit_r2(composition + relief, target, valid), 4)}


SPLIT_KEYS = ("r2_composition", "r2_relief", "r2_both", "only_composition", "only_relief", "shared")


def partition_layouts(target: np.ndarray, composition: list[np.ndarray], relief: list[np.ndarray],
                      layouts: tuple[int, ...] = (2, 3, 4, 6, 8)) -> dict:
    """``partition`` for several block layouts: the median of every number and its range over the layouts.

    A field with one dominant feature gives a different answer depending on where the block
    borders fall. The range says how much; a wide range means the number rests on few features.
    """
    runs = [partition(target, composition, relief, n_blocks=n) for n in layouts]
    if "r2_both" not in runs[0]:
        return runs[0]
    out = {"pixels": runs[0]["pixels"], "layouts_blocks_per_side": list(layouts)}
    for key in SPLIT_KEYS:
        values = [r[key] for r in runs]
        out[key] = round(float(np.median(values)), 4)
        out[f"{key}_range"] = [min(values), max(values)]
    out.update({k: runs[0][k] for k in ("fit_r2_composition", "fit_r2_relief", "fit_r2_both")})
    return out
