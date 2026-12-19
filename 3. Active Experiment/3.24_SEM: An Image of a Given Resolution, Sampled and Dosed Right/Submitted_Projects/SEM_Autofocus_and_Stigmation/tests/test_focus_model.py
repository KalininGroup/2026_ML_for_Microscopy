"""The focus model recovers a known defocus and astigmatism from synthetic frames."""
import math
import unittest

import numpy as np

from sem_s1.analytical.model import Frames, fit, jinc

PX = 3e-9            # m per pixel (fine focus frames)
ALPHA = 8e-3         # rad
S0 = 0.6 * PX        # Gaussian source term, as in fit()


def specimen(rng, h=384, w=512):
    """Gold islands of 2-12 px on a carbon background, values ~ 1 (carbon) and 1.6 (gold)."""
    yy, xx = np.mgrid[:h, :w]
    im = np.ones((h, w))
    for _ in range(900):
        y, x, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(1, 6)
        im[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = 1.6
    return im


def blur(im, z, ax, ay):
    """Apply the model's probe (defocus z, astigmatism ax, ay in m) by FFT."""
    h, w = im.shape
    ky = np.fft.fftfreq(h)[:, None] / PX
    kx = np.fft.fftfreq(w)[None, :] / PX
    k = np.hypot(kx, ky)
    phi = np.arctan2(ky, kx)
    a = ax * np.cos(2 * phi) + ay * np.sin(2 * phi)
    rho = ALPHA * np.sqrt(np.maximum(z * z - 2 * z * a + ax * ax + ay * ay, 0.0))
    H = jinc(2 * math.pi * k * rho) * np.exp(-2 * math.pi ** 2 * S0 ** 2 * k ** 2)
    return np.real(np.fft.ifft2(np.fft.fft2(im) * H))


class TestFocusModel(unittest.TestCase):
    def test_recovers_defocus_and_astigmatism(self):
        rng = np.random.default_rng(3)
        truth_wd, ax, ay = 6.0e-3 + 0.15e-6, 0.30e-6, -0.20e-6
        im = specimen(rng)
        frames = Frames(PX, ALPHA)
        guess = 6.0e-3
        for wd in (guess - 0.6e-6, guess + 0.6e-6):
            clean = blur(im, wd - truth_wd, ax, ay)
            frames.add(rng.poisson(np.maximum(clean, 0) * 200.0).astype(float), wd)
        (wd, fx, fy), cov, _ = fit(frames, guess, 1.2e-6, n_grid=49)
        self.assertLess(abs(wd - truth_wd), 20e-9)
        self.assertLess(math.hypot(fx - ax, fy - ay), 0.06e-6)
        self.assertTrue(np.all(np.isfinite(np.diag(cov))))


if __name__ == "__main__":
    unittest.main()
