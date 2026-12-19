"""Detect gaps in a binary membrane mask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.morphology import skeletonize


_COS_45 = np.cos(np.pi / 4)


def _fill_small_holes(
    mask_bool: NDArray[np.bool_], max_hole_area_px: int,
) -> NDArray[np.bool_]:
    """Fill enclosed holes smaller than *max_hole_area_px* pixels."""
    filled = ndimage.binary_fill_holes(mask_bool)
    holes = filled & ~mask_bool
    if not holes.any():
        return filled
    hole_labels, n_holes = ndimage.label(holes)
    for i in range(1, n_holes + 1):
        if np.sum(hole_labels == i) > max_hole_area_px:
            filled[hole_labels == i] = False
    return filled


def _heading_at_endpoint(
    skel_component: NDArray[np.bool_], endpoint: NDArray, n_walk: int = 10,
) -> NDArray[np.float64] | None:
    """Outward heading at a skeleton endpoint, from the last ~n_walk pixels."""
    r, c = int(endpoint[0]), int(endpoint[1])
    h, w = skel_component.shape
    visited = {(r, c)}
    cur_r, cur_c = r, c

    for _ in range(n_walk):
        found = None
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cur_r + dr, cur_c + dc
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited and skel_component[nr, nc]:
                    found = (nr, nc)
                    break
            if found is not None:
                break
        if found is None:
            break
        visited.add(found)
        cur_r, cur_c = found

    dr = float(r - cur_r)
    dc = float(c - cur_c)
    norm = np.sqrt(dr * dr + dc * dc)
    if norm < 1e-10:
        return None
    return np.array([dr / norm, dc / norm])


def _endpoints(skel: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Return (N, 2) array of [row, col] skeleton endpoint coordinates."""
    kernel = np.ones((3, 3), dtype=int)
    neighbour_count = ndimage.convolve(skel.astype(int), kernel, mode="constant") - skel.astype(int)
    pts = np.argwhere(skel & (neighbour_count == 1))
    return pts


def _trace_gap_length(
    mask: NDArray[np.uint8], r1: int, c1: int, r2: int, c2: int,
) -> float:
    """Measure gap in pixels by sampling the mask along the line between endpoints."""
    dr = r2 - r1
    dc = c2 - c1
    length = np.sqrt(dr**2 + dc**2)
    if length < 1:
        return 0.0
    n_samples = int(length * 3) + 2
    ts = np.linspace(0.0, 1.0, n_samples)
    rows = np.clip(np.round(r1 + dr * ts).astype(int), 0, mask.shape[0] - 1)
    cols = np.clip(np.round(c1 + dc * ts).astype(int), 0, mask.shape[1] - 1)
    values = mask[rows, cols]
    zero_idx = np.where(values == 0)[0]
    if len(zero_idx) == 0:
        return 0.0
    first, last = zero_idx[0], zero_idx[-1]
    return float(np.sqrt(
        (rows[last] - rows[first]) ** 2 + (cols[last] - cols[first]) ** 2
    ))


def _remove_spurs(
    skel: NDArray[np.bool_], max_spur_length_px: float,
) -> NDArray[np.bool_]:
    """Remove side-branches shorter than *max_spur_length_px* from *skel*."""
    skel = skel.copy()
    h, w = skel.shape
    changed = True
    while changed:
        changed = False
        eps = _endpoints(skel)
        for ep in eps:
            r, c = int(ep[0]), int(ep[1])
            if not skel[r, c]:
                continue
            path = [(r, c)]
            visited = {(r, c)}
            path_length_px = 0.0
            is_spur = False

            while True:
                cr, cc = path[-1]
                unvisited = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and skel[nr, nc] and (nr, nc) not in visited:
                            unvisited.append((nr, nc))

                if len(unvisited) == 0:
                    break
                elif len(unvisited) == 1:
                    nr, nc = unvisited[0]
                    path_length_px += np.sqrt((nr - cr) ** 2 + (nc - cc) ** 2)
                    if path_length_px > max_spur_length_px:
                        break
                    visited.add((nr, nc))
                    path.append((nr, nc))
                else:
                    is_spur = True
                    break

            if is_spur and path_length_px <= max_spur_length_px:
                for pr, pc in path[:-1]:
                    skel[pr, pc] = False
                changed = True

    return skel


def find_gaps(
    mask: NDArray[np.uint8],
    pixel_size_nm: float,
    max_gap_nm: float = 2000.0,
) -> list[dict[str, float]]:
    """Find gaps in a membrane mask.

    Parameters
    ----------
    mask : ndarray of uint8, shape (H, W)
        Binary mask (1 = membrane).
    pixel_size_nm : float
        Pixel size in nm.
    max_gap_nm : float
        Ignore endpoint pairs farther apart than this.

    Returns
    -------
    gaps : list of dict
        Each dict has ``length_nm``, ``mid_row``, ``mid_col`` (pixel coords).
    """
    max_hole_area_px = int(0.05e6 / pixel_size_nm**2)
    cleaned = _fill_small_holes(mask > 0, max_hole_area_px)

    skel = skeletonize(cleaned)
    skel = _remove_spurs(skel, 200.0 / pixel_size_nm)

    # Dilate skeleton by 1 px to merge staircase fragmentation artifacts,
    # then label the merged regions and map back to original skeleton pixels.
    dilated = ndimage.binary_dilation(skel, structure=np.ones((3, 3), dtype=bool))
    group_labels, n_groups = ndimage.label(dilated)
    skel_labels = group_labels * skel

    if n_groups < 2:
        return []

    piece_endpoints: dict[int, NDArray[np.intp]] = {}
    for gid in range(1, n_groups + 1):
        component = skel_labels == gid
        pts = _endpoints(component)
        if len(pts) > 0:
            piece_endpoints[gid] = pts

    endpoint_headings: dict[tuple[int, int], NDArray[np.float64]] = {}
    for gid, pts in piece_endpoints.items():
        component = skel_labels == gid
        for pt in pts:
            heading = _heading_at_endpoint(component, pt)
            if heading is not None:
                endpoint_headings[(int(pt[0]), int(pt[1]))] = heading

    max_gap_px = max_gap_nm / pixel_size_nm
    candidates: list[tuple[float, int, int, int, int]] = []

    label_ids = sorted(piece_endpoints.keys())
    for i, id_a in enumerate(label_ids):
        for id_b in label_ids[i + 1 :]:
            pts_a = piece_endpoints[id_a]
            pts_b = piece_endpoints[id_b]
            for pa in pts_a:
                for pb in pts_b:
                    dist_px = np.sqrt(float((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2))
                    if dist_px > max_gap_px or dist_px < 1e-10:
                        continue
                    key_a = (int(pa[0]), int(pa[1]))
                    key_b = (int(pb[0]), int(pb[1]))
                    h_a = endpoint_headings.get(key_a)
                    h_b = endpoint_headings.get(key_b)
                    if h_a is None or h_b is None:
                        continue
                    gap_dir = np.array([pb[0] - pa[0], pb[1] - pa[1]], dtype=float) / dist_px
                    if np.dot(h_a, gap_dir) < _COS_45:
                        continue
                    if np.dot(h_b, -gap_dir) < _COS_45:
                        continue
                    candidates.append((dist_px, pa[0], pa[1], pb[0], pb[1]))

    candidates.sort(key=lambda c: c[0])

    used_endpoints: set[tuple[int, int]] = set()
    gaps: list[dict[str, float]] = []

    for dist_px, r1, c1, r2, c2 in candidates:
        ep_a = (int(r1), int(c1))
        ep_b = (int(r2), int(c2))
        if ep_a in used_endpoints or ep_b in used_endpoints:
            continue
        used_endpoints.add(ep_a)
        used_endpoints.add(ep_b)
        gap_px = _trace_gap_length(mask, int(r1), int(c1), int(r2), int(c2))
        gaps.append({
            "length_nm": gap_px * pixel_size_nm,
            "mid_row": (r1 + r2) / 2.0,
            "mid_col": (c1 + c2) / 2.0,
        })

    gaps.sort(key=lambda g: g["mid_col"])
    return gaps
