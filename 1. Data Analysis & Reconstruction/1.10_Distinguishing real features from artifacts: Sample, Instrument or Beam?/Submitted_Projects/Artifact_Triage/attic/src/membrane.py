"""Measurement layer for thin curvilinear structures (basement membrane).

Takes a binary mask (and optionally a ground-truth mask) and returns
physical measurements: thickness, continuity, gaps, coverage.
Used by problem 1.11 (segmentation + quantification).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import (skeletonize, remove_small_objects,
                                binary_dilation, disk)


def _remove_small(m, min_size):
    """skimage renamed the kwarg over versions."""
    if min_size <= 0:
        return m
    try:
        return remove_small_objects(m, min_size=min_size)
    except TypeError:
        return remove_small_objects(m, min_size)


@dataclass
class MembraneReport:
    n_components: int
    longest_fraction: float          # 1.0 = one unbroken membrane
    skeleton_px: int
    area_px: int
    thickness_px_median: float       # 2 * EDT at the skeleton (quantised +-1 px)
    thickness_px_iqr: float
    thickness_px_area_based: float   # area / skeleton length (unbiased, inflates at beads)
    gap_count: int                   # bridgeable breaks
    gap_px_total: float
    thickness_nm_median: float | None = None
    coverage_recall: float | None = None
    coverage_precision: float | None = None
    coverage_iou: float | None = None
    skeleton_recall: float | None = None   # GT centreline recovered within tol

    def table(self):
        return [{"metric": k, "value": v} for k, v in asdict(self).items()]


def _endpoints(skel):
    """Skeleton pixels with exactly one 8-neighbour."""
    k = np.ones((3, 3), dtype=int)
    deg = ndi.convolve(skel.astype(int), k, mode="constant") - skel
    return skel & (deg == 1)


def _gaps(skel, max_gap=12.0):
    """Pairs of endpoints on different skeleton pieces within max_gap px."""
    ends = np.argwhere(_endpoints(skel))
    if len(ends) < 2:
        return 0, 0.0
    lab, n = ndi.label(skel, structure=np.ones((3, 3)))
    count, total = 0, 0.0
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if lab[tuple(ends[i])] == lab[tuple(ends[j])]:
                continue
            d = float(np.linalg.norm(ends[i] - ends[j]))
            if d <= max_gap:
                count += 1
                total += d
    return count, total


def measure(mask, gt=None, pixel_size_nm=None, min_size=32,
            max_gap=12.0, tol_px=3):
    """Quantify a membrane mask. gt is optional and only adds coverage fields."""
    m = np.asarray(mask).astype(bool)
    m = _remove_small(m, min_size)
    if not m.any():
        raise ValueError("empty mask")

    edt = ndi.distance_transform_edt(m)
    skel = skeletonize(m)
    t_vals = 2.0 * edt[skel]
    skel_px = int(skel.sum())
    gap_count, gap_total = _gaps(skel, max_gap=max_gap)

    lab, n_comp = ndi.label(skel, structure=np.ones((3, 3)))
    sizes = ndi.sum(skel, lab, range(1, n_comp + 1)) if n_comp else np.array([0.0])
    longest = float(np.max(sizes) / skel_px) if skel_px else 0.0

    rep = MembraneReport(
        n_components=int(n_comp),
        longest_fraction=longest,
        skeleton_px=skel_px,
        area_px=int(m.sum()),
        thickness_px_median=float(np.median(t_vals)) if len(t_vals) else 0.0,
        thickness_px_iqr=float(np.subtract(*np.percentile(t_vals, [75, 25]))) if len(t_vals) else 0.0,
        thickness_px_area_based=float(m.sum() / skel_px) if skel_px else 0.0,
        gap_count=int(gap_count),
        gap_px_total=float(gap_total),
    )

    if pixel_size_nm:
        rep.thickness_nm_median = rep.thickness_px_area_based * pixel_size_nm

    if gt is not None:
        g = np.asarray(gt).astype(bool)
        inter = float((m & g).sum())
        rep.coverage_recall = inter / max(float(g.sum()), 1.0)
        rep.coverage_precision = inter / max(float(m.sum()), 1.0)
        rep.coverage_iou = inter / max(float((m | g).sum()), 1.0)
        g_skel = skeletonize(g)
        near = binary_dilation(m, disk(tol_px))
        rep.skeleton_recall = float((g_skel & near).sum() / max(float(g_skel.sum()), 1.0))

    return rep


if __name__ == "__main__":
    from skimage.filters import threshold_otsu
    from src.phantom import membrane_phantom

    print(f"{'seed':>4} {'angle':>6} {'true_t':>7} {'oracle':>7} "
          f"{'area_b':>7} {'pred_t':>7} {'IoU':>6} {'skel_rec':>8} {'gaps':>5} {'comps':>6}")
    for seed, angle in [(0, 0.0), (1, 12.0), (2, -8.0), (3, 25.0)]:
        img, gt, meta = membrane_phantom(seed=seed, angle=angle)
        pred = img < threshold_otsu(img)

        oracle = measure(gt, gt, min_size=0)
        got = measure(pred, gt)

        print(f"{seed:>4} {angle:>+6.1f} {meta['true_thickness_px']:>7.2f} "
              f"{oracle.thickness_px_median:>7.2f} {oracle.thickness_px_area_based:>7.2f} "
              f"{got.thickness_px_median:>7.2f} {got.coverage_iou:>6.3f} "
              f"{got.skeleton_recall:>8.3f} {got.gap_count:>5} {got.n_components:>6}")