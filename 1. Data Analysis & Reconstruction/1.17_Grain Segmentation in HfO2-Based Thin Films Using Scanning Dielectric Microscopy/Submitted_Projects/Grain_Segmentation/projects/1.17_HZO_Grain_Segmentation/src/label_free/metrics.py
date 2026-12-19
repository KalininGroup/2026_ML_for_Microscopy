"""Metrics. Synthetic: against generated ground truth. Real: consistency only (no ground truth exists)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import wasserstein_distance
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.segmentation import find_boundaries
from sklearn.metrics import adjusted_rand_score

NM_PER_PX = 500.0 / 256.0
NULL_SHIFTS = [(16, 0), (0, 16), (24, 24), (-32, 16), (40, -24), (-20, -36)]   # same chance reference as Phase H


def boundaries(labels):
    return find_boundaries(labels, mode="outer")


def boundary_f(pred_labels, gt_labels, tol: float = 2.0):
    pb, gb = boundaries(pred_labels), boundaries(gt_labels)
    if pb.sum() == 0 or gb.sum() == 0:
        return dict(f=0.0, precision=0.0, recall=0.0)
    dg, dp = distance_transform_edt(~gb), distance_transform_edt(~pb)
    p = float((dg[pb] <= tol).mean()); r = float((dp[gb] <= tol).mean())
    return dict(f=0.0 if p + r == 0 else 2 * p * r / (p + r), precision=p, recall=r)


def iou(x, y):
    u = (x | y).sum()
    return float((x & y).sum() / u) if u else 0.0


def boundary_iou(a_labels, b_labels):
    return iou(boundaries(a_labels), boundaries(b_labels))


def iou_minus_chance(xb, yb):
    """Boundary-map IoU minus the mean IoU after the fixed NULL_SHIFTS (Phase H definition)."""
    ref = float(np.mean([iou(xb, np.roll(yb, s, axis=(0, 1))) for s in NULL_SHIFTS]))
    return iou(xb, yb) - ref, iou(xb, yb), ref


def region_areas(labels):
    a = np.bincount(labels.ravel())[1:]
    return a[a > 0]


def eq_diam_nm(labels):
    return 2 * np.sqrt(region_areas(labels) / np.pi) * NM_PER_PX


def segmentation_scores(pred, gt):
    out = {f"bf_tol{t}": boundary_f(pred, gt, t)["f"] for t in (1, 2, 3)}
    out["boundary_iou"] = boundary_iou(pred, gt)
    out["ari"] = float(adjusted_rand_score(gt.ravel(), pred.ravel()))
    ng, npred = len(region_areas(gt)), len(region_areas(pred))
    out["count_ratio"] = npred / ng
    dp, dg = eq_diam_nm(pred), eq_diam_nm(gt)
    out["median_diam_err_nm"] = float(np.median(dp) - np.median(dg)) if len(dp) else float("nan")
    return out


def size_w1(a_labels, b_labels):
    da, db = eq_diam_nm(a_labels), eq_diam_nm(b_labels)
    return float(wasserstein_distance(da, db)) if len(da) and len(db) else float("nan")


def band_power(img, lo=0.15, hi=0.35):
    n = img.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    p = np.abs(np.fft.fft2((img - img.mean()) * w)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    r = np.hypot(fy, fx)
    return float(p[(r >= lo) & (r < hi)].sum())


def gradmag(img, s=1.0):
    g = gaussian_filter(img, s)
    return np.hypot(*np.gradient(g))


def reconstruction_scores(rec, ref):
    rng = float(ref.max() - ref.min())
    return dict(psnr_db=float(peak_signal_noise_ratio(ref, rec, data_range=rng)),
                ssim=float(structural_similarity(ref, rec, data_range=rng)),
                spectral_band_power_ratio=band_power(rec) / band_power(ref),
                gradient_magnitude_correlation=float(np.corrcoef(gradmag(rec).ravel(), gradmag(ref).ravel())[0, 1]))
