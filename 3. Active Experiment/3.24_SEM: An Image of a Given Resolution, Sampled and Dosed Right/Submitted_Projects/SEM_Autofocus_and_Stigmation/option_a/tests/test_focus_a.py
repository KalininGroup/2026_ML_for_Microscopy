"""Regression for the EDMORE Gaussian focus and astigmatism sign convention."""
import unittest
from unittest.mock import patch

import numpy as np

from sem_s1.focus_a import fit_gaussian


class GaussianFocusTest(unittest.TestCase):
    def test_recovers_large_directional_astigmatism_from_power_ratios(self):
        centre, pitch, alpha = 5.8e-3, 10e-9, 8e-3
        wanted = np.array([0.3, -2.7, 1.8]) * 1e-6
        shifts = np.array([-3.0, 0.0, 3.0]) * 1e-6
        frequency = np.geomspace(0.035, 0.13, 12)
        phi = np.arange(12) * np.pi / 12
        counts = np.full((len(frequency), len(phi)), 12.0)
        directional = wanted[1] * np.cos(2 * phi) + wanted[2] * np.sin(2 * phi)
        spectra = []
        for offset in shifts:
            defocus = offset - wanted[0]
            rho2 = defocus**2 + 2 * defocus * directional + np.sum(wanted[1:]**2)
            signal = np.exp(-(np.pi * alpha * frequency[:, None] / pitch)**2 * rho2)
            spectra.append((signal, 1e-9, frequency, phi, counts))
        frames = [(centre + offset, None) for offset in shifts]
        with patch("sem_s1.focus_a.polar_spectrum", side_effect=spectra):
            wd, residual, _ = fit_gaussian(frames, centre, pitch, alpha)
        np.testing.assert_allclose(np.r_[wd - centre, residual], wanted, atol=1e-12)
