"""Segmenters on one float image (physical units). Output: integer labels, 0 = unassigned/background. Candidate regions only.

S0 = frozen v0 (calls the frozen code unchanged). v0_parts re-derives v0's smoothing, Otsu foreground and markers so that
S4/S5/v3 can reuse exactly the v0 markers; tests check that v0_parts + sobel relief reproduces S0 bit-identically.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import sobel, threshold_otsu
from skimage.measure import label as cc_label
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential, watershed

from ..segmentation.evaluation import candidate_region_statistics
from ..segmentation.physical_runner import to_uint8
from ..segmentation.threshold_methods import _image_01
from ..segmentation.watershed_methods import _remove_small_labels, marker_controlled_watershed

V0 = dict(smoothing_sigma=1.0, foreground_threshold="otsu", marker_min_distance=9, min_area=16)
MIN_AREA = 16


def u8(img):
    return to_uint8(img)[0]


def s0_v0(img, **override):
    p = {**V0, **override}
    labels, _ = marker_controlled_watershed(u8(img), **p)
    return candidate_region_statistics(labels, very_small_area=16)[1]


def v0_parts(img, sigma=1.0, distance=9, min_area=16):
    scaled = _image_01(u8(img))
    smooth = ndi.gaussian_filter(scaled, sigma=sigma)
    t = float(threshold_otsu(smooth)) if np.ptp(smooth) else 1.0
    fg = remove_small_objects(smooth > t, max_size=max(0, min_area - 1))
    coords = peak_local_max(ndi.distance_transform_edt(fg), labels=fg, min_distance=distance, exclude_border=False)
    markers = np.zeros(scaled.shape, np.int32)
    if coords.size:
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    markers = cc_label(markers > 0, connectivity=1)
    return smooth, fg, markers


def watershed_from_parts(relief, fg, markers, min_area=16):
    if markers.max() == 0:
        return np.zeros(fg.shape, np.int32)
    lab = watershed(relief, markers=markers, mask=fg).astype(np.int32)
    lab = _remove_small_labels(lab, min_area)
    return candidate_region_statistics(lab, very_small_area=16)[1]


def components(cluster_map, min_area=MIN_AREA):
    """Connected components (4-connectivity) of every cluster; components below min_area become 0."""
    out = np.zeros(cluster_map.shape, np.int32); nxt = 1
    for k in np.unique(cluster_map):
        cc = cc_label(cluster_map == k, connectivity=1)
        for r in range(1, cc.max() + 1):
            m = cc == r
            if m.sum() >= min_area:
                out[m] = nxt; nxt += 1
    return out


def pixel_features(img):
    x = _image_01(u8(img)).astype(float)
    f = [ndi.gaussian_filter(x, 1), ndi.gaussian_filter(x, 2), ndi.gaussian_gradient_magnitude(x, 1), ndi.gaussian_laplace(x, 2)]
    return np.stack(f, -1)


def _standardize(F):
    F = F.reshape(-1, F.shape[-1])
    return (F - F.mean(0)) / (F.std(0) + 1e-9)


def s1_kmeans(img, k=4, seed=0, extra=None):
    from sklearn.cluster import KMeans
    F = pixel_features(img) if extra is None else np.concatenate([pixel_features(img)] + [pixel_features(e) for e in extra], -1)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(_standardize(F))
    return components(km.labels_.reshape(img.shape))


def s2_gmm(img, k=4, seed=0, extra=None):
    from sklearn.mixture import GaussianMixture
    F = pixel_features(img) if extra is None else np.concatenate([pixel_features(img)] + [pixel_features(e) for e in extra], -1)
    X = _standardize(F)
    g = GaussianMixture(n_components=k, covariance_type="full", random_state=seed, max_iter=200).fit(X[::4])
    return components(g.predict(X).reshape(img.shape))


# ---- versions ---------------------------------------------------------------------------------------------
_TF = [(lambda a: a, lambda a: a), (np.fliplr, np.fliplr), (np.flipud, np.flipud), (lambda a: np.rot90(a, 1), lambda a: np.rot90(a, -1)),
       (lambda a: np.rot90(a, 2), lambda a: np.rot90(a, -2)), (lambda a: np.rot90(a, 3), lambda a: np.rot90(a, -3)),
       (lambda a: np.fliplr(np.rot90(a, 1)), lambda a: np.rot90(np.fliplr(a), -1)), (np.transpose, np.transpose)]


def v1_tta(img, thr=0.5):
    """v0 on 8 flips/rotations; boundary maps and foreground averaged; regions = components of majority foreground minus majority boundary."""
    bsum = np.zeros(img.shape); fsum = np.zeros(img.shape)
    from skimage.segmentation import find_boundaries
    for fwd, inv in _TF:
        lab = inv(s0_v0(np.ascontiguousarray(fwd(img))))
        bsum += find_boundaries(lab, mode="inner"); fsum += lab > 0
    interior = (fsum / 8 >= thr) & ~(bsum / 8 >= thr)
    lab = cc_label(interior, connectivity=1)
    lab = _remove_small_labels(lab, MIN_AREA)
    # give boundary pixels inside the majority foreground back to the nearest region (thin lines between regions stay labelled)
    fgm = fsum / 8 >= thr
    if lab.max():
        idx = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
        filled = lab[tuple(idx)]
        lab = np.where(fgm, filled, 0)
    return candidate_region_statistics(lab, very_small_area=16)[1]


def merge_small(labels, relief, fraction):
    """v3 relative size prior: merge regions smaller than fraction x the image's median region area into the touching
    neighbour with the lowest mean relief along the shared border. No fixed nm value."""
    lab = labels.copy()
    if fraction <= 0 or lab.max() == 0:
        return lab
    for _ in range(3):
        areas = np.bincount(lab.ravel()); areas[0] = 0
        present = np.nonzero(areas)[0]
        if len(present) < 2:
            break
        thr = fraction * np.median(areas[present])
        small = [r for r in present[np.argsort(areas[present])] if areas[r] < thr]
        if not small:
            break
        changed = False
        for r in small:
            m = lab == r
            if not m.any():
                continue
            ring = ndi.binary_dilation(m, iterations=1) & ~m
            nb = lab[ring]; nb = nb[nb > 0]
            if nb.size == 0:
                continue
            best, bestv = None, np.inf
            for n in np.unique(nb):
                v = relief[ring & (lab == n)].mean()
                if v < bestv:
                    best, bestv = n, v
            lab[m] = best; changed = True
        if not changed:
            break
    return relabel_sequential(lab)[0].astype(np.int32)


def v3_size_prior(img, fraction, base=None):
    base = s0_v0(img) if base is None else base
    smooth, _, _ = v0_parts(img)
    return merge_small(base, sobel(smooth), fraction)
