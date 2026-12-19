"""Survey-level feature detection from fast SE/BSD images only.

Detectors (all unsupervised, physically motivated, explainable):

* ``blobs``      dark/bright compact objects (inclusions, pits, particles,
                 polymer domains) via smoothed thresholding + region props
* ``ridges``     line-like features (scratches, interfaces) via multi-scale
                 Sato tubeness + probabilistic Hough segments
* ``segment_kmeans`` multi-channel texture/intensity clustering for domains

Every detected object carries its physical position (µm), size and the
channels that support it.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, transform


def robust_z(img, mask=None):
    v = img[mask] if mask is not None else img[np.isfinite(img)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
    return (img - med) / mad


def blobs(img, polarity=-1, sigma=2.0, z_thresh=4.0, min_area=20, mask=None, bg_sigma=40):
    """Compact objects darker (polarity=-1) or brighter (+1) than background."""
    a = np.where(np.isfinite(img), img, np.nanmedian(img))
    sm = ndi.gaussian_filter(a, sigma) - ndi.gaussian_filter(a, bg_sigma)
    z = robust_z(sm, mask)
    seg = (polarity * z) > z_thresh
    if mask is not None:
        seg &= mask
    seg = morphology.remove_small_objects(seg, min_area)
    seg = ndi.binary_fill_holes(seg)
    lab = measure.label(seg)
    props = measure.regionprops(lab, intensity_image=polarity * z)
    return lab, props


def ridges(img, sigmas=(1, 2, 3), polarity=-1, thresh_pct=97.0, mask=None, min_len=40):
    """Line-like features. polarity -1 = dark lines (grooves), +1 = bright."""
    a = np.where(np.isfinite(img), img, np.nanmedian(img))
    a = (a - ndi.gaussian_filter(a, 20))
    t = filters.sato(a, sigmas=sigmas, black_ridges=(polarity < 0))
    if mask is not None:
        t = np.where(mask, t, 0)
    thr = np.percentile(t[t > 0], thresh_pct) if (t > 0).any() else np.inf
    bw = morphology.remove_small_objects(t > thr, 30)
    skel = morphology.skeletonize(bw)
    segs = transform.probabilistic_hough_line(skel, threshold=10, line_length=min_len, line_gap=6, rng=0)
    return t, bw, segs


def segment_orientation_stats(segs):
    if not segs:
        return {"n": 0}
    ang = np.array([np.degrees(np.arctan2(-(b[1] - a[1]), b[0] - a[0])) % 180 for a, b in segs])
    ln = np.array([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs])
    hist, edges = np.histogram(ang, bins=12, range=(0, 180), weights=ln)
    return {"n": len(segs), "total_length_px": float(ln.sum()),
            "dominant_orientations_deg": [float(edges[i] + 7.5) for i in np.argsort(hist)[::-1][:3]]}


def kmeans_segment(features, mask, k=2, seed=0, n_init=5):
    from sklearn.cluster import KMeans
    X = np.stack([f[mask] for f in features], 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    km = KMeans(k, n_init=n_init, random_state=seed).fit(X)
    lab = np.full(mask.shape, -1)
    lab[mask] = km.labels_
    return lab, km


def object_table(props, frame, pixel_scale=1.0, kind="object", support=()):
    """Physical description of regionprops objects on a frame (µm)."""
    rows = []
    for p in props:
        r, c = p.centroid
        x, y = frame.to_world(c * pixel_scale, r * pixel_scale)
        rows.append({
            "kind": kind, "label": int(p.label),
            "x_um": float(x), "y_um": float(y), "col": float(c), "row": float(r),
            "area_um2": float(p.area * (frame.px * pixel_scale) * (frame.py * pixel_scale)),
            "eq_diameter_um": float(p.equivalent_diameter_area * frame.px * pixel_scale),
            "elongation": float(p.major_axis_length / max(p.minor_axis_length, 1e-6)),
            "orientation_deg": float(np.degrees(p.orientation)),
            "contrast_z": float(p.intensity_mean),
            "bbox": [int(v) for v in p.bbox],
            "support": list(support),
        })
    return rows
