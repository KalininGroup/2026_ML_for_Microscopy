"""Acquire a grid of tiles with stage moves and stitch them into one mosaic."""

from __future__ import annotations

import numpy as np


def grid_positions(rows: int, cols: int, step_x_nm: float, step_y_nm: float) -> list[tuple[float, float]]:
    """(stage_y_nm, stage_x_nm) for each tile, row-major."""
    return [(r * step_y_nm, c * step_x_nm) for r in range(rows) for c in range(cols)]


def acquire_grid(scope, rows: int, cols: int, step_x_nm: float, step_y_nm: float,
                 focus_offsets_nm: list[float] | None = None, base_defocus_nm: float | None = None) -> list[np.ndarray]:
    """Acquire rows*cols tiles, moving the stage between them.

    focus_offsets_nm (optional) adds a defocus offset per tile (cycled), so a survey
    can contain deliberately out-of-focus tiles for triage to catch.
    """
    tiles = []
    for i, (y, x) in enumerate(grid_positions(rows, cols, step_x_nm, step_y_nm)):
        scope.set(stage_x_nm=x, stage_y_nm=y)
        if focus_offsets_nm is not None and base_defocus_nm is not None:
            scope.set(defocus_nm=base_defocus_nm + focus_offsets_nm[i % len(focus_offsets_nm)])
        tiles.append(scope.acquire())
    return tiles


def stitch(tiles: list[np.ndarray], rows: int, cols: int, step_px: int) -> np.ndarray:
    """Paste tiles on a regular grid, averaging where they overlap. Returns float mosaic."""
    h, w = tiles[0].shape
    H = (rows - 1) * step_px + h
    W = (cols - 1) * step_px + w
    acc = np.zeros((H, W), dtype=float)
    cnt = np.zeros((H, W), dtype=float)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y0, x0 = r * step_px, c * step_px
        acc[y0:y0 + h, x0:x0 + w] += tile
        cnt[y0:y0 + h, x0:x0 + w] += 1.0
    return acc / np.maximum(cnt, 1.0)
