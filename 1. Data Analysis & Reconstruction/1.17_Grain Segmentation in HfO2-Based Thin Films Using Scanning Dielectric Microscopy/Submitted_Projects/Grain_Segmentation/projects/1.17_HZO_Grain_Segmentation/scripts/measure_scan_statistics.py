"""Measure noise, streak, lag and blur proxies on DEVELOPMENT fields only (Positions 1 and 2).

Read-only on the data. Writes one CSV. Used to set the synthetic benchmark ranges before any scoring.
Definitions (topography = Z Height, physical values in nm after x1000, both scan directions, sub-pixel registered):
  lag_coeff    : least-squares slope of (F - B) on the fast-axis (x) gradient of the smoothed mean image, in px
  noise_sigma  : std of the lag-corrected difference / sqrt(2), nm (assumes independent equal-variance noise: an upper bound if noise is shared)
  streak_sigma : std of row offsets, nm: row means of (image - gaussian_filter(image, 3 px)) per scan line
  blur_sigma   : Gaussian sigma (px) fitted to the log radial power spectrum of the mean image between 0.15 and 0.35 cycles/px
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.smartscan_io import read_smartscan  # noqa: E402

DATA = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"
DEV_POSITIONS = ["Position 1", "Position 2"]


def radial_blur_sigma(img):
    n = img.shape[0]
    f = np.fft.fftshift(np.fft.fft2((img - img.mean()) * np.outer(np.hanning(n), np.hanning(n))))
    p = np.abs(f) ** 2
    y, x = np.indices(p.shape)
    r = np.hypot(y - n // 2, x - n // 2) / n
    bins = np.linspace(0.15, 0.35, 9)
    idx = np.digitize(r.ravel(), bins)
    prof = np.array([p.ravel()[idx == i].mean() for i in range(1, len(bins))])
    fc = 0.5 * (bins[1:] + bins[:-1])
    slope = np.polyfit(fc ** 2, np.log(prof), 1)[0]  # log P = c - 2 (2 pi sigma)^2 f^2 for Gaussian blur of the amplitude
    return float(np.sqrt(max(-slope, 0) / (8 * np.pi ** 2)))


rows = []
for mod in ("SDM", "PFM"):
    for m in ("HZO", "HfO2", "ZrO2"):
        for p in DEV_POSITIONS:
            fs = {d: next((DATA / m / p / mod).glob(f"*Z Height_{d}_*.tiff")) for d in ("Forward", "Backward")}
            a = read_smartscan(fs["Forward"]).values * 1000.0
            b = read_smartscan(fs["Backward"]).values * 1000.0
            sh, _, _ = phase_cross_correlation(a - a.mean(), b - b.mean(), upsample_factor=20)
            b = nd_shift(b, sh, order=1, mode="nearest")
            c = slice(4, -4)
            a, b = a[c, c], b[c, c]
            mean, diff = (a + b) / 2, a - b
            gx = np.gradient(gaussian_filter(mean, 1.0), axis=1)
            coeff = float(np.sum(diff * gx) / np.sum(gx * gx))
            resid = diff - coeff * gx
            hp = lambda im: (im - gaussian_filter(im, 3)).mean(axis=1)
            rows.append(dict(modality=mod, material=m, position=p, reg_dy=sh[0], reg_dx=sh[1], lag_coeff_px=coeff,
                             diff_std_nm=diff.std(), noise_sigma_nm=resid.std() / np.sqrt(2),
                             streak_sigma_nm=(hp(a).std() + hp(b).std()) / 2, signal_std_nm=mean.std(),
                             blur_sigma_px=radial_blur_sigma(mean)))
out = pd.DataFrame(rows)
dest = ROOT / "docs" / "p3_dev_scan_statistics.csv"
out.round(4).to_csv(dest, index=False, mode="x")
print(out.groupby("modality")[["lag_coeff_px", "noise_sigma_nm", "streak_sigma_nm", "signal_std_nm", "blur_sigma_px"]].agg(["min", "median", "max"]).round(3).T.to_string())
