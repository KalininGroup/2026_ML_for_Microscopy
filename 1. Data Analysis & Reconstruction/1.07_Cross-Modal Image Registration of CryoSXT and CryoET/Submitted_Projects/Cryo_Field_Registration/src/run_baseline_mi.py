"""Baseline: Mattes mutual-information registration (SimpleITK).

Mutual information is the standard answer to multimodal registration (Viola &
Wells, Int. J. Comput. Vis. 24 (1997) 137; Maes et al., IEEE TMI 16 (1997) 187),
so it is the baseline this entry has to beat or match.  It is given every
advantage we give our own method: the same masks, the same band-passed images,
the same working resolution, and a multi-start sweep over the same mirror x
rotation x scale grid, with ITK's own multi-resolution gradient-descent
optimiser refining each start.  The best final MI over all starts is reported.

The baseline shares only image loading with micro_reg; the similarity measure,
the optimiser and the transform model are SimpleITK's.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402
import plant as pl  # noqa: E402
import run_real as rr  # noqa: E402

RES = os.path.join(ROOT, "results")

N_ANGLES = 12
SCALES = (0.5, 1.0, 2.0)
MIRRORS = (False, True)


def to_sitk(img, mask):
    a = img.astype(np.float32)
    lo, hi = np.percentile(a[mask], [1, 99]) if mask.any() else (a.min(), a.max())
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    im = sitk.GetImageFromArray(a)
    mk = sitk.GetImageFromArray(mask.astype(np.uint8))
    return im, mk


def run_one(fixed, fmask, moving, mmask, max_starts=None):
    """Multi-start Mattes MI. Returns (best_affine_3x3, best_mi, n_starts, secs)."""
    fimg, fmk = to_sitk(mr.bandpass(fixed, fmask, 1.5, 25.0), fmask)
    best = (None, np.inf, 0)
    t0 = time.time()
    n = 0
    for mir in MIRRORS:
        mov0 = moving[:, ::-1] if mir else moving
        mmk0 = mmask[:, ::-1] if mir else mmask
        mimg, mmk = to_sitk(mr.bandpass(mov0, mmk0, 1.5, 25.0), mmk0)
        for sc in SCALES:
            for th in np.linspace(-np.pi, np.pi, N_ANGLES, endpoint=False):
                n += 1
                if max_starts and n > max_starts:
                    break
                tr = sitk.Similarity2DTransform()
                tr.SetCenter(mimg.TransformContinuousIndexToPhysicalPoint(
                    [(s - 1) / 2.0 for s in mimg.GetSize()]))
                tr.SetAngle(float(th))
                tr.SetScale(float(sc))
                fc = np.array(fimg.TransformContinuousIndexToPhysicalPoint(
                    [(s - 1) / 2.0 for s in fimg.GetSize()]))
                mc = np.array(tr.GetCenter())
                tr.SetTranslation(tuple(fc - mc))
                R = sitk.ImageRegistrationMethod()
                R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
                R.SetMetricFixedMask(fmk)
                R.SetMetricMovingMask(mmk)
                R.SetMetricSamplingStrategy(R.RANDOM)
                R.SetMetricSamplingPercentage(0.20, seed=1234)
                R.SetInterpolator(sitk.sitkLinear)
                R.SetOptimizerAsRegularStepGradientDescent(
                    learningRate=2.0, minStep=1e-3, numberOfIterations=120,
                    gradientMagnitudeTolerance=1e-6)
                R.SetOptimizerScalesFromPhysicalShift()
                R.SetShrinkFactorsPerLevel([4, 2, 1])
                R.SetSmoothingSigmasPerLevel([2, 1, 0])
                R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
                R.SetInitialTransform(tr, inPlace=False)
                try:
                    final = R.Execute(fimg, mimg)
                    v = R.GetMetricValue()
                except RuntimeError:
                    continue
                if v < best[1]:
                    best = (final, float(v), n)
    secs = time.time() - t0
    if best[0] is None:
        return None, float("nan"), n, secs
    return sitk_to_affine(best[0], mir_handled=True, moving_shape=moving.shape), \
        best[1], n, secs


def sitk_to_affine(transform, mir_handled, moving_shape):
    """Convert the SimpleITK transform to a 3x3 (row,col) matrix, moving -> fixed.

    SimpleITK works in (x, y) = (col, row) physical space with unit spacing, and
    its transform maps FIXED points to MOVING points, so it is inverted here.
    """
    inv = transform.GetInverse()
    p0 = np.array(inv.TransformPoint((0.0, 0.0)))
    px = np.array(inv.TransformPoint((1.0, 0.0))) - p0
    py = np.array(inv.TransformPoint((0.0, 1.0))) - p0
    # columns of the (x,y) linear part
    Lxy = np.column_stack([px, py])
    # swap to (row, col)
    S = np.array([[0.0, 1.0], [1.0, 0.0]])
    L = S @ Lxy @ S
    t = S @ p0
    A = np.eye(3)
    A[:2, :2] = L
    A[:2, 2] = t
    return A


def main():
    rows = {}
    for slab in rr.SLABS:
        mos, mosm, _ = rr.load_mosaic(slab)
        et, etm, _ = rr.load_et(slab)
        A, mi, n, secs = run_one(mos, mosm, et, etm)
        mirror, theta, scale = (None, None, None) if A is None else pl.decompose(A)
        rows[slab] = dict(n_starts=n, seconds=round(secs, 1),
                          best_mattes_mi=round(mi, 5) if np.isfinite(mi) else None,
                          mirror=bool(mirror) if A is not None else None,
                          theta_deg=round(theta, 3) if A is not None else None,
                          scale=round(scale, 5) if A is not None else None,
                          affine=[[round(float(v), 6) for v in r] for r in A]
                          if A is not None else None)
        print(f"MI baseline slab {slab}: starts={n} MI={mi:.5f} "
              f"theta={theta:.2f} scale={scale:.4f} ({secs:.0f} s)", flush=True)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "baseline_mi.json"), "w") as f:
        json.dump(dict(n_angles=N_ANGLES, scales=list(SCALES),
                       mirrors=list(MIRRORS), slabs=rows), f, indent=1)


if __name__ == "__main__":
    main()
