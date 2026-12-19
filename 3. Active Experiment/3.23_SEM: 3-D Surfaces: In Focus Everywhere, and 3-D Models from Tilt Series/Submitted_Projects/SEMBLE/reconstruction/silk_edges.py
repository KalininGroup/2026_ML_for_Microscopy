"""Silk paper heights from a focus stack recorded with a large aperture (S2-c, S2-d).

With the 20 um aperture the fibres look sharp at almost any working distance, so ordinary depth from focus fails.
With a large aperture only the edges near the focal plane are razor sharp. So: the height of each strong edge is the
plane where its gradient peaks; those heights are spread across the image without crossing edges; open holes go to
the floor; and each fibre gets its round cross-section back (its edges sit at axis height, its top is one radius up).
"""
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

DS = 4                  # the height field is solved on every 4th pixel


def reconstruct(frames, heights, pixel_um, edge_pct=95.0, offset_px=0.0, smooth=100.0, edge_level=30.0,
                hole_pct=4.0, radius_um=6.0):
    """frames: (N, H, W) uint8, one per plane; heights: (N,) um, evenly spaced. Returns height (H, W) float32 um."""
    heights = np.asarray(heights, float)
    n, (H, W) = len(heights), frames[0].shape
    dz = heights[1] - heights[0]
    best = np.zeros((H, W), np.float32)
    k = np.zeros((H, W), np.int16)
    before, after, prev = (np.zeros((H, W), np.float32) for _ in range(3))
    total = np.zeros((H, W), np.float32)
    for i, frame in enumerate(frames):                       # streaming: keep the peak and its two neighbours
        f = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 1.2)
        g = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
        total += frame
        after = np.where(k == i - 1, g, after)
        up = g > best
        before = np.where(up, prev, before)
        best = np.where(up, g, best)
        k = np.where(up, i, k).astype(np.int16)
        prev = g
    a, b, c = np.log(before + 1), np.log(best + 1), np.log(after + 1)
    den = a - 2 * b + c
    inner = (k > 0) & (k < n - 1) & (den < -1e-6)
    off = np.clip(np.where(inner, 0.5 * (a - c) / np.where(inner, den, 1), 0.0), -1, 1)
    at_edge = (heights[k] + off * dz).astype(np.float32)
    mean = total / n
    comp = np.zeros((H, W), np.float32)
    for i, frame in enumerate(frames):
        comp[k == i] = frame[k == i]

    thr = max(float(np.percentile(best, edge_pct)), 1e-6)
    y, x = np.nonzero((best > thr) & (best >= cv2.dilate(best, np.ones((3, 3))) * 0.8))
    blur = cv2.GaussianBlur(comp, (0, 0), 5)
    gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(blur, cv2.CV_32F, 0, 1)[y, x]
    norm = np.hypot(gx, gy) + 1e-6
    h, w = H // DS, W // DS
    sy = np.clip((y + offset_px * gy / norm).astype(int), 0, H - 1) // DS
    sx = np.clip((x + offset_px * gx / norm).astype(int), 0, W - 1) // DS
    weight = best[y, x] / thr
    data, rhs = np.zeros((h, w)), np.zeros((h, w))
    np.add.at(data, (sy, sx), weight)
    np.add.at(rhs, (sy, sx), weight * at_edge[y, x])

    small = cv2.resize(cv2.GaussianBlur(comp, (0, 0), 2), (w, h), interpolation=cv2.INTER_AREA)
    g = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1)).ravel()
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, vals = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        u, v = idx[:h - dy, :w - dx].ravel(), idx[dy:, dx:].ravel()
        link = smooth / (1 + (np.maximum(g[u], g[v]) / edge_level) ** 4) + 1e-4
        rows += [u, v, u, v]
        cols += [u, v, v, u]
        vals += [link, link, -link, -link]
    lap = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w,) * 2)
    prior = float(np.percentile(at_edge[y, x], 10))
    field = spl.spsolve((lap + sp.diags(data.ravel() + 1e-5)).tocsc(), rhs.ravel() + 1e-5 * prior).reshape(h, w)
    out = cv2.resize(field.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

    edge = best > np.percentile(best, 93)
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
    rmax = int(radius_um / pixel_um)
    half = cv2.resize(cv2.dilate(cv2.resize(dist, (w, h)), np.ones((2 * (rmax // DS) + 1,) * 2, np.uint8)), (W, H))
    radius = np.minimum(np.maximum(half, dist), rmax)
    d = np.minimum(dist, radius)
    dome = cv2.GaussianBlur((np.sqrt(np.maximum(d * (2 * radius - d), 0)) * pixel_um).astype(np.float32), (0, 0), 4)
    floor = float(np.percentile(out, 1))
    out = out + dome
    dark = cv2.medianBlur(np.clip(mean, 0, 255).astype(np.uint8), 9)
    out[dark < np.percentile(dark, hole_pct)] = floor
    return out.astype(np.float32)
