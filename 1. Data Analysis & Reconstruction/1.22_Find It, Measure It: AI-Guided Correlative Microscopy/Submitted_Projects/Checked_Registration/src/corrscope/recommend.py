"""Where should the slow measurement go? Tiles scored from fast channels, judged against the slow one.

The field is cut into square tiles. A score per tile comes from fast channels only (SE, BSD,
optionally a coarse EDS map). The slow channel (AFM relief, fine EDS phase boundaries) gives
the truth per tile and is used for nothing else. "Efficient" is measured two ways:

- capture: the share of the truth's total (e.g. of all roughness) that lies in the tiles
  measured, for a budget given as a fraction of the tiles; averaged over all budgets this is the
  area under the capture curve (0.5 for a random plan, 1 is not reachable);
- recall: the share of the truly top tiles (e.g. the roughest fifth) that the plan measures.
"""

from __future__ import annotations

import numpy as np


def tiles(a: np.ndarray, size: int) -> np.ndarray:
    """Cut ``a`` into non-overlapping ``size`` x ``size`` tiles: [tile rows, tile cols, size * size]."""
    rows, cols = a.shape[0] // size, a.shape[1] // size
    return a[: rows * size, : cols * size].reshape(rows, size, cols, size).swapaxes(1, 2).reshape(rows, cols, size * size)


def tile_stat(a: np.ndarray, size: int, stat: str = "mean", min_coverage: float = 0.95) -> np.ndarray:
    """Mean, standard deviation or roughness (RMS after removing the tile's own plane) per tile.

    Tiles with less than ``min_coverage`` finite pixels are NaN.
    """
    t = tiles(a, size)
    ok = np.isfinite(t)
    enough = ok.mean(axis=2) >= min_coverage
    filled = np.where(ok, t, 0.0)
    count = np.maximum(ok.sum(axis=2), 1)
    mean = filled.sum(axis=2) / count
    if stat == "mean":
        out = mean
    elif stat == "std":
        out = np.sqrt(np.maximum((np.where(ok, t - mean[..., None], 0.0) ** 2).sum(axis=2) / count, 0.0))
    elif stat == "roughness":
        yy, xx = np.divmod(np.arange(size * size), size)
        design = np.column_stack([xx - xx.mean(), yy - yy.mean(), np.ones(size * size)])
        out = np.full(mean.shape, np.nan)
        for i, j in zip(*np.nonzero(enough), strict=True):
            m = ok[i, j]
            coef, *_ = np.linalg.lstsq(design[m], t[i, j][m], rcond=None)
            out[i, j] = np.sqrt(np.mean((t[i, j][m] - design[m] @ coef) ** 2))
    else:
        raise ValueError(f"unknown stat {stat!r}")
    return np.where(enough, out, np.nan)


def gradient_magnitude(a: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(a)
    return np.hypot(gx, gy)


def capture_curve(score: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Budget (fraction of tiles measured, best score first) against the share of the truth's total captured."""
    order = np.argsort(-score, kind="stable")
    captured = np.cumsum(truth[order]) / truth.sum()
    return np.arange(1, len(score) + 1) / len(score), captured


def top_tiles(truth: np.ndarray, top: float) -> np.ndarray:
    """The truly top tiles: everything at or above the value of the ``top`` quantile tile, ties included.

    Where fewer tiles than that have any truth at all (e.g. few tiles hold a boundary), only those
    count: tiles with zero truth are never "top", whatever their position in the image.
    """
    k = max(1, int(round(top * len(truth))))
    cut = np.sort(truth)[::-1][k - 1]
    return truth >= cut if cut > 0 else truth > 0


def evaluate(score: np.ndarray, truth: np.ndarray, budgets: tuple[float, ...] = (0.1, 0.2, 0.3), top: float = 0.2) -> dict:
    """Area under the capture curve, capture at each budget, and recall of the true top tiles at each budget."""
    budget, captured = capture_curve(score, truth)
    n = len(score)
    is_top = top_tiles(truth, top)
    order = np.argsort(-score, kind="stable")
    b, c = np.concatenate([[0.0], budget]), np.concatenate([[0.0], captured])
    out = {"auc": round(float(np.sum((b[1:] - b[:-1]) * (c[1:] + c[:-1]) / 2.0)), 4)}
    for b in budgets:
        k = max(1, int(round(b * n)))
        out[f"capture_at_{b}"] = round(float(captured[k - 1]), 4)
        out[f"recall_top_{top}_at_{b}"] = round(float(is_top[order[:k]].sum() / is_top.sum()), 4)
    return out


def random_plans(truth: np.ndarray, n_plans: int = 1000, seed: int = 0, **kwargs) -> dict:
    """The same numbers for random plans: mean, and the 5th and 95th percentile over ``n_plans``."""
    rng = np.random.default_rng(seed)
    runs = [evaluate(rng.random(len(truth)), truth, **kwargs) for _ in range(n_plans)]
    return {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "p05": round(float(np.percentile([r[k] for r in runs], 5)), 4),
                "p95": round(float(np.percentile([r[k] for r in runs], 95)), 4)} for k in runs[0]}


def grid_plans(valid: np.ndarray, truth: np.ndarray, budget: float, top: float = 0.2) -> dict:
    """Uniform grid: every s-th tile in both directions with s = round(1 / sqrt(budget)); mean over the s * s offsets.

    A square grid cannot hit every budget: ``budget_actually_used`` is what it measures (0.111, 0.25,
    0.25 for 0.1, 0.2, 0.3). Compare a score with the grid at that budget, not at the nominal one.

    ``valid`` is the [tile rows, tile cols] mask of tiles that have a truth; ``truth`` its values in row order.
    """
    s = max(1, int(round(1.0 / np.sqrt(budget))))
    rows, cols = np.nonzero(valid)
    is_top = top_tiles(truth, top)
    capture, recall, share = [], [], []
    for oy in range(s):
        for ox in range(s):
            pick = (rows % s == oy) & (cols % s == ox)
            if pick.any():
                capture.append(truth[pick].sum() / truth.sum())
                recall.append(is_top[pick].sum() / is_top.sum())
                share.append(pick.mean())
    return {"spacing_tiles": s, "budget_actually_used": round(float(np.mean(share)), 4), "capture": round(float(np.mean(capture)), 4),
            f"recall_top_{top}": round(float(np.mean(recall)), 4)}


def standardise(x: np.ndarray) -> np.ndarray:
    """Per-field z-score of every column: instrument signals have no common unit across fields."""
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def rank01(a: np.ndarray) -> np.ndarray:
    """Ranks scaled to 0..1: a target that means the same in every field."""
    return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    design = np.column_stack([x, np.ones(len(x))])
    penalty = alpha * np.eye(design.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def ridge_predict(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return np.column_stack([x, np.ones(len(x))]) @ coef
