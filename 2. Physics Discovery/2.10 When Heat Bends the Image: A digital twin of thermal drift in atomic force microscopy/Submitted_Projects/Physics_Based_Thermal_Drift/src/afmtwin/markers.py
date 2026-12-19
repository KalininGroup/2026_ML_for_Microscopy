"""Time-stamped marker (particle) tracking.

Every particle centroid in a frame is measured when the tip crosses it, so its position
change relative to frame 0 is a point observation of the drift at a *known* time
(row time + column time). This avoids the bias of frame-level registration when the drift
velocity changes within a frame (ramp start/end), and yields tens of observations per frame.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

from .scan import line_level


def detect(img, cfg, min_height=3.0, border=6):
    """Sub-pixel particle centroids (x_nm, y_nm, row, col) in a frame."""
    g = gaussian_filter(line_level(img), 1.0)
    pk = peak_local_max(g, min_distance=5, threshold_abs=min_height, exclude_border=border)
    out = []
    for r, c in pk:
        w = g[r - 2:r + 3, c - 2:c + 3]
        w = np.clip(w - w.min(), 0, None)
        if w.sum() <= 0:
            continue
        rr, cc = np.mgrid[-2:3, -2:3]
        dr, dc = (w * rr).sum() / w.sum(), (w * cc).sum() / w.sum()
        out.append(((c + dc + 0.5) * cfg.px_nm, (r + dr + 0.5) * cfg.px_nm, r + dr, c + dc))
    return np.array(out).reshape(-1, 4)


def pixel_time(cfg, t0, row, col):
    return t0 + row * cfg.line_time + (col + 0.5) / cfg.n_px * cfg.trace_fraction * cfg.line_time


def track(frames, t_starts, cfg, coarse_offsets, radius_px=5.0):
    """Chain particles frame-to-frame (prediction = coarse registration step) and return
    observations relative to each track's first sighting: t_obs, t_ref, dx, dy (nm)."""
    T, T0, DX, DY, TID = [], [], [], [], []
    prev = detect(frames[0], cfg)
    ids = np.arange(len(prev)); next_id = len(prev)
    first = {k: (t_starts[0], prev[k]) for k in ids}
    for i in range(1, len(frames)):
        cur = detect(frames[i], cfg)
        cur_ids = np.full(len(cur), -1)
        if len(cur) and len(prev):
            step = coarse_offsets[i, :2] - coarse_offsets[i - 1, :2]
            tree = cKDTree(prev[:, :2] + step)
            dist, j = tree.query(cur[:, :2], distance_upper_bound=radius_px * cfg.px_nm)
            ok = np.isfinite(dist)
            vals, cnt = np.unique(j[ok], return_counts=True)
            dup = set(vals[cnt > 1])
            for k in np.where(ok)[0]:
                if j[k] not in dup:
                    cur_ids[k] = ids[j[k]]
        for k in range(len(cur)):
            if cur_ids[k] < 0:
                cur_ids[k] = next_id; first[next_id] = (t_starts[i], cur[k]); next_id += 1
                continue
            t_first, q = first[cur_ids[k]]
            T.append(pixel_time(cfg, t_starts[i], cur[k, 2], cur[k, 3]))
            T0.append(pixel_time(cfg, t_first, q[2], q[3]))
            DX.append(cur[k, 0] - q[0]); DY.append(cur[k, 1] - q[1]); TID.append(cur_ids[k])
        prev, ids = cur, cur_ids
    return np.array(T), np.array(T0), np.array(DX), np.array(DY)


def interp_operator(t_grid, tq):
    """Sparse linear-interpolation matrix (len(tq) x len(t_grid))."""
    dt = t_grid[1] - t_grid[0]
    x = np.clip((np.asarray(tq) - t_grid[0]) / dt, 0, len(t_grid) - 1.000001)
    i0 = np.floor(x).astype(int); f = x - i0
    n = len(tq)
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[i0, i0 + 1]
    vals = np.r_[1 - f, f]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(t_grid)))


def window_operator(t_grid, t_start, duration):
    """Sparse averaging matrix over [t_start, t_start + duration) windows."""
    i0 = np.searchsorted(t_grid, t_start)
    i1 = np.maximum(np.searchsorted(t_grid, np.asarray(t_start) + duration), i0 + 1)
    rows, cols, vals = [], [], []
    for r, (a, b) in enumerate(zip(i0, i1)):
        rows += [r] * (b - a); cols += list(range(a, b)); vals += [1.0 / (b - a)] * (b - a)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(i0), len(t_grid)))


def frame_pair_matches(prev_img, cur_img, t_prev, t_cur, cfg, step_nm, radius_px=5.0):
    """Particles matched between two consecutive frames, using a predicted lateral step
    (e.g. from the twin). Returns arrays (t_prev_p, t_cur_p, dxy (n,2))."""
    a = detect(prev_img, cfg); b = detect(cur_img, cfg)
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0), np.zeros(0), np.zeros((0, 2))
    tree = cKDTree(a[:, :2] + np.asarray(step_nm)[:2])
    dist, j = tree.query(b[:, :2], distance_upper_bound=radius_px * cfg.px_nm)
    ok = np.isfinite(dist)
    vals, cnt = np.unique(j[ok], return_counts=True)
    dup = set(vals[cnt > 1])
    idx = [k for k in np.where(ok)[0] if j[k] not in dup]
    if not idx:
        return np.zeros(0), np.zeros(0), np.zeros((0, 2))
    idx = np.array(idx); ja = j[idx]
    tp = pixel_time(cfg, t_prev, a[ja, 2], a[ja, 3])
    tc = pixel_time(cfg, t_cur, b[idx, 2], b[idx, 3])
    return tp, tc, b[idx, :2] - a[ja, :2]
