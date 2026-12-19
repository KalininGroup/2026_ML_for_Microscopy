"""Fair baseline on the planted data: Mattes mutual information, same task.

The headline experiment (src/run_translation.py) hands the method the true
mirror, rotation and scale and asks for the translation. This runs exactly that
task with mutual information instead of MIND + masked NCC: same planted images,
same masks, same known pose, a grid of translation starts, and ITK's
multi-resolution optimiser. Truth is known, so both can be scored the same way.
"""
from __future__ import annotations

import csv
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
from run_plants import load_fixed, MOSAIC, MOVING_SHAPE  # noqa: E402

RES = os.path.join(ROOT, "results")
N_START = 9   # 3x3 grid of translation starts


def main():
    fixed, fmask = load_fixed(MOSAIC)
    fb = mr.bandpass(fixed, fmask, 1.5, 25.0)
    lo, hi = np.percentile(fb[fmask], [1, 99])
    fimg = sitk.GetImageFromArray(np.clip((fb - lo) / (hi - lo), 0, 1).astype(np.float32))
    fmk = sitk.GetImageFromArray(fmask.astype(np.uint8))
    rows = []
    for i in range(15):
        rng = np.random.default_rng(6000 + i)
        moving, mmask, A_true, params = pl.make_plant(
            fixed, rng, moving_shape=MOVING_SHAPE, remap="nonmonotonic", snr=4.0)
        mt, tt, st = pl.decompose(A_true)
        # resample the moving image to the true pose, so only translation is left:
        # identical preprocessing to the method under test
        mb = mr.bandpass(moving, mmask, 1.5, 25.0)
        mi_img, mi_mask = mr._resample(mb, mmask, mt, tt, st)
        lo2, hi2 = np.percentile(mi_img[mi_mask], [1, 99])
        mimg = sitk.GetImageFromArray(
            np.clip((mi_img - lo2) / max(hi2 - lo2, 1e-6), 0, 1).astype(np.float32))
        mmk = sitk.GetImageFromArray(mi_mask.astype(np.uint8))
        best, bestv = None, np.inf
        t0 = time.time()
        for dy in np.linspace(0, fixed.shape[0] - mi_img.shape[0], N_START):
            for dx in np.linspace(0, fixed.shape[1] - mi_img.shape[1], N_START):
                tr = sitk.TranslationTransform(2, (float(-dx), float(-dy)))
                R = sitk.ImageRegistrationMethod()
                R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
                R.SetMetricFixedMask(fmk)
                R.SetMetricMovingMask(mmk)
                R.SetMetricSamplingStrategy(R.RANDOM)
                R.SetMetricSamplingPercentage(0.3, seed=7)
                R.SetInterpolator(sitk.sitkLinear)
                R.SetOptimizerAsRegularStepGradientDescent(
                    learningRate=4.0, minStep=1e-3, numberOfIterations=200)
                R.SetOptimizerScalesFromPhysicalShift()
                R.SetShrinkFactorsPerLevel([4, 2, 1])
                R.SetSmoothingSigmasPerLevel([2, 1, 0])
                R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
                R.SetInitialTransform(tr, inPlace=False)
                try:
                    f = R.Execute(fimg, mimg)
                    v = R.GetMetricValue()
                except RuntimeError:
                    continue
                if v < bestv:
                    bestv, best = v, f
        if best is None:
            continue
        p = best.GetParameters()          # (x, y) offset, fixed -> moving
        shift = (-p[1], -p[0])            # back to (row, col), moving -> fixed
        A_hat = mr.similarity_affine(mt, tt, st, shift, moving.shape)
        rows.append(dict(seed=6000 + i, n_starts=N_START ** 2,
                         best_mattes_mi=round(float(bestv), 5),
                         corner_rmse_px=round(
                             pl.corner_rmse(A_true, A_hat, moving.shape), 3),
                         seconds=round(time.time() - t0, 1)))
        print(f"  trial {i}: err={rows[-1]['corner_rmse_px']:.2f} px "
              f"MI={bestv:.4f} ({rows[-1]['seconds']:.0f} s)", flush=True)
    e = [r["corner_rmse_px"] for r in rows]
    summary = dict(method="SimpleITK Mattes MI, translation only, true pose given",
                   n=len(rows), starts_per_trial=N_START ** 2,
                   median_corner_rmse_px=round(float(np.median(e)), 3),
                   n_within_2px=int(sum(1 for v in e if v <= 2.0)),
                   n_within_5px=int(sum(1 for v in e if v <= 5.0)),
                   rows=rows)
    with open(os.path.join(RES, "baseline_mi_plants.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
