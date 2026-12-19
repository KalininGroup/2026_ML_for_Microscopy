"""Per-segment irregularity metrics along a membrane centreline."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from skimage.morphology import skeletonize

from bm.continuity import _fill_small_holes, _remove_spurs

PATH_STEP_PX = 8  # the saved path keeps every 8th pixel
MIN_BRANCH_NM = 200.0  # shorter side branches are artefacts of the centre line


def _trace_centreline(
    skel_component: NDArray[np.bool_],
) -> list[tuple[int, int]]:
    """Walk from an endpoint through *skel_component*, returning ordered pixels."""
    h, w = skel_component.shape
    kernel = np.ones((3, 3), dtype=int)
    nb = ndimage.convolve(skel_component.astype(int), kernel, mode="constant") - skel_component.astype(int)
    eps = np.argwhere(skel_component & (nb == 1))

    if len(eps) == 0:
        pts = np.argwhere(skel_component)
        if len(pts) == 0:
            return []
        start = (int(pts[0, 0]), int(pts[0, 1]))
    else:
        start = (int(eps[0, 0]), int(eps[0, 1]))

    path: list[tuple[int, int]] = [start]
    visited = {start}

    while True:
        cr, cc = path[-1]
        found = None
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and skel_component[nr, nc] and (nr, nc) not in visited:
                    found = (nr, nc)
                    break
            if found is not None:
                break
        if found is None:
            break
        visited.add(found)
        path.append(found)

    return path


def _trace_all_branches(
    skel_component: NDArray[np.bool_], min_branch_px: float,
) -> list[list[tuple[int, int]]]:
    """Trace *skel_component* until every branch longer than *min_branch_px* is covered once.

    One walk follows a single branch at each junction, so the rest is traced in further walks.
    """
    paths = []
    todo = [skel_component]
    while todo:
        piece = todo.pop()
        path = _trace_centreline(piece)
        paths.append(path)
        rest = piece.copy()
        rest[tuple(np.array(path).T)] = False
        labels, n = ndimage.label(rest, structure=np.ones((3, 3), dtype=int))
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        todo += [labels == i for i in range(1, n + 1) if sizes[i] >= min_branch_px]
    return [p for i, p in enumerate(paths) if i == 0 or len(p) >= min_branch_px]


def _cut_path(
    path: list[tuple[int, int]], segment_px: float,
) -> list[list[tuple[int, int]]]:
    """Split *path* into stretches of approximately *segment_px* arc-length."""
    if len(path) < 2:
        return [path] if path else []

    segments: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = [path[0]]
    arc = 0.0

    for i in range(1, len(path)):
        dr = path[i][0] - path[i - 1][0]
        dc = path[i][1] - path[i - 1][1]
        arc += np.sqrt(dr * dr + dc * dc)
        current.append(path[i])

        if arc >= segment_px:
            segments.append(current)
            current = [path[i]]
            arc = 0.0

    if len(current) > 1:
        segments.append(current)
    elif segments:
        segments[-1].extend(current[1:])

    return segments


def _measure_one_segment(
    pixels: list[tuple[int, int]],
    dt: NDArray[np.float64],
    bp_labels: NDArray[np.intp],
    pixel_size_nm: float,
) -> dict[str, float]:
    """Compute metrics for one centreline stretch."""
    rows = np.array([p[0] for p in pixels], dtype=float)
    cols = np.array([p[1] for p in pixels], dtype=float)

    # Smooth coordinates to remove pixel-staircase bias from waviness.
    sigma = min(7.0, (len(rows) - 1) / 4.0)
    if sigma >= 1.0:
        rows_s = gaussian_filter1d(rows, sigma=sigma, mode="nearest")
        cols_s = gaussian_filter1d(cols, sigma=sigma, mode="nearest")
    else:
        rows_s, cols_s = rows, cols

    dr_s = np.diff(rows_s)
    dc_s = np.diff(cols_s)
    steps = np.sqrt(dr_s**2 + dc_s**2)
    length_px = float(steps.sum())
    length_nm = length_px * pixel_size_nm

    straight_dr = rows_s[-1] - rows_s[0]
    straight_dc = cols_s[-1] - cols_s[0]
    straight_px = np.sqrt(straight_dr**2 + straight_dc**2)
    waviness = length_px / straight_px if straight_px > 1e-10 else 1.0

    widths_nm = np.array(
        [(2.0 * dt[r, c] - 1.0) * pixel_size_nm for r, c in pixels]
    )
    mask_width_mean_nm = float(np.mean(widths_nm))
    mask_width_cv = float(np.std(widths_nm) / mask_width_mean_nm) if mask_width_mean_nm > 0 else 0.0

    median_w = float(np.median(widths_nm))
    threshold = 2.0 * median_w
    in_bulge = widths_nm > threshold
    n_bulges = 0
    for i in range(len(in_bulge)):
        if in_bulge[i] and (i == 0 or not in_bulge[i - 1]):
            n_bulges += 1

    bp_ids = set()
    for r, c in pixels:
        label = int(bp_labels[r, c])
        if label > 0:
            bp_ids.add(label)
    n_branch = len(bp_ids)

    mid = len(pixels) // 2
    return {
        "length_nm": length_nm,
        "waviness": waviness,
        "mask_width_mean_nm": mask_width_mean_nm,
        "mask_width_cv": mask_width_cv,
        "n_bulges": n_bulges,
        "n_branch_points": n_branch,
        "center_row": float(pixels[mid][0]),
        "center_col": float(pixels[mid][1]),
        "path": " ".join(f"{r},{c}" for r, c in [*pixels[:-1:PATH_STEP_PX], pixels[-1]]),
    }


def measure_segments(
    mask: NDArray[np.uint8],
    pixel_size_nm: float,
    segment_nm: float = 1000.0,
) -> list[dict[str, float]]:
    """Segment each membrane centreline and return per-stretch metrics.

    Parameters
    ----------
    mask : ndarray of uint8, shape (H, W)
        Binary mask (1 = membrane).
    pixel_size_nm : float
        Pixel size in nm.
    segment_nm : float
        Approximate length of each stretch in nm.

    Returns
    -------
    list of dict
        One dict per stretch with keys: ``length_nm``, ``waviness``,
        ``mask_width_mean_nm``, ``mask_width_cv``, ``n_bulges``,
        ``n_branch_points``, ``center_row``, ``center_col``, and ``path``
        (points along the stretch as "row,col row,col ...").
    """
    max_hole_area_px = int(0.05e6 / pixel_size_nm**2)
    cleaned = _fill_small_holes(mask > 0, max_hole_area_px)

    skel = skeletonize(cleaned)
    skel = _remove_spurs(skel, MIN_BRANCH_NM / pixel_size_nm)

    dt = distance_transform_edt(cleaned)

    kernel = np.ones((3, 3), dtype=int)
    nb_count = ndimage.convolve(skel.astype(int), kernel, mode="constant") - skel.astype(int)
    bp_mask = skel & (nb_count >= 3)
    bp_labels, _ = ndimage.label(bp_mask)

    dilated = ndimage.binary_dilation(skel, structure=np.ones((3, 3), dtype=bool))
    group_labels, n_groups = ndimage.label(dilated)
    skel_labels = group_labels * skel

    segment_px = segment_nm / pixel_size_nm
    results: list[dict[str, float]] = []

    for gid in range(1, n_groups + 1):
        component = skel_labels == gid
        for path in _trace_all_branches(component, MIN_BRANCH_NM / pixel_size_nm):
            if len(path) < 2:
                continue
            for seg_pixels in _cut_path(path, segment_px):
                if len(seg_pixels) < 2:
                    continue
                results.append(
                    _measure_one_segment(seg_pixels, dt, bp_labels, pixel_size_nm)
                )
            # The branches that meet at a junction must not all count it.
            counted = np.unique(bp_labels[tuple(np.array(path).T)])
            bp_labels[np.isin(bp_labels, counted)] = 0

    return results
