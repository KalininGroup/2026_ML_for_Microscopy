"""Per-frame image features for the learned LAST policy (CPU, deterministic).

Channels 0-1 reproduce the upstream PPO/DAgger observation (steer_lmin_s2, polar_total).
Channels 2+ are directional additions: oriented Fourier sector energies in two bands and
structure-tensor terms. Every value is a function of one returned 388x388 uint8 frame only.
"""

from __future__ import annotations

import cv2
import numpy as np
from sem_fastgym.features import PolarConfig, fft_polar_features

POLAR = PolarConfig(
    band_edges=(6, 13, 29, 63),
    n_slices=4,
    use_power=False,
    window=True,
    share_normalize=False,
    include_total=True,
    median_ksize=7,
    log_polar=False,
    total_only=True,
    lmin_first=True,
)
_N = 388
_yy, _xx = np.mgrid[:_N, :_N] - _N // 2
_R = np.hypot(_yy, _xx)
_TH = np.mod(np.degrees(np.arctan2(_yy, _xx)), 180.0)
_HANN = np.outer(np.hanning(_N), np.hanning(_N)).astype(np.float32)
_BANDS = ((6, 29), (29, 90))
_SECT = (0, 45, 90, 135)
_MASKS = []
for lo, hi in _BANDS:
    for c in _SECT:
        d = np.abs(((_TH - c) + 90) % 180 - 90)
        _MASKS.append(((_R >= lo) & (_R < hi) & (d < 22.5)).ravel())
NAMES = (
    ["steer_lmin_s2", "polar_total"]
    + [f"fft_b{b}_a{a}" for b in range(len(_BANDS)) for a in _SECT]
    + [
        "tg_xx",
        "tg_yy",
        "tg_xy_corr",
        "tg_xx_s2",
        "tg_yy_s2",
        "tg_xy_corr_s2",
        "tenengrad",
    ]
)
PLAIN = [0, 1]


def features(frame: np.ndarray) -> np.ndarray:
    assert frame.shape == (_N, _N) and frame.dtype == np.uint8
    up = fft_polar_features(frame, polar=POLAR)  # [lmin, polar_total]
    f = frame.astype(np.float32)
    f = (f - f.mean()) * _HANN
    mag = np.abs(np.fft.fftshift(np.fft.fft2(f))).ravel()
    sect = [float(mag[m].mean()) for m in _MASKS]
    out = [float(up[0]), float(up[1])] + sect
    z = frame.astype(np.float32) / 255
    for s in (0, 2):
        src = cv2.GaussianBlur(z, (0, 0), s) if s else z
        gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
        gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
        a, c, b = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
        out += [
            a,
            c,
            b / (a + c + 1e-12) + 2.0,
        ]  # shift correlation to stay positive for logs
        if s == 0:
            ten = a + c
    out.append(ten)
    v = np.log(np.maximum(np.asarray(out, np.float64), 1e-12))
    return v


F = len(NAMES)
