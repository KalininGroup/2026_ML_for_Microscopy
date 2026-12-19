"""STM-like rendering, same image model as the challenge notebook (render_stm).

Each site is a Gaussian peak (amplitude 1.25 for Se, 0.70 for Te, times a 4 % random
factor), plus a slow sinusoidal background and white Gaussian noise; the image is then
min-max normalised.  Implemented as a delta lattice convolved with a truncated Gaussian
kernel (|r| <= 6 px, truncation error < 1e-5), which is identical to the notebook's
explicit sum of Gaussians to numerical precision but ~100x faster.
"""
import numpy as np
from scipy.signal import fftconvolve


def render_stm(spins, pitch=8, sigma=1.25, noise=0.12, background=0.12, rng=None,
               amp_se=1.25, amp_te=0.70, amp_jitter=0.04, amps=None):
    """amps: optional list of K peak amplitudes for labels 0..K-1 (overrides amp_te/amp_se)."""
    rng = np.random.default_rng() if rng is None else rng
    ny, nx = spins.shape
    h, w = ny * pitch, nx * pitch
    if amps is None:
        a = np.where(spins > 0, amp_se, amp_te)
    else:
        a = np.asarray(amps, float)[spins]
    amps = a * rng.normal(1.0, amp_jitter, spins.shape)
    deltas = np.zeros((h, w))
    off = pitch // 2
    deltas[off::pitch, off::pitch] = amps
    rad = int(np.ceil(4.8 * sigma))
    k = np.arange(-rad, rad + 1)
    ker = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / (2 * sigma ** 2))
    img = fftconvolve(deltas, ker, mode='same')
    yy, xx = np.mgrid[0:h, 0:w]
    slow = background * (np.sin(2 * np.pi * xx / w * 1.1) + 0.7 * np.cos(2 * np.pi * yy / h * 0.8))
    img = img + slow + rng.normal(0, noise, img.shape)
    img -= img.min()
    img /= img.max()
    return img
