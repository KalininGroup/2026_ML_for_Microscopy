import unittest

import numpy as np
from scipy.special import i1e

from inversion import invert_refined, integrate
import physics


class Refined(unittest.TestCase):
    def test_removes_sj_bias_on_analytic_exponential(self):
        z = np.linspace(0, 3e-9, 3001)
        f0, A, k = args = 28520.0, 40e-12, 2080.0
        L = 1e-10
        F = -1e-10 * np.exp(-z / L)
        df = f0 * F * i1e(A / L) / (k * A)          # independent analytic Δf
        rel = lambda a: np.linalg.norm(a - F) / np.linalg.norm(F)
        self.assertGreater(rel(physics.invert(z, df, *args)[0]), 0.04)
        self.assertLess(rel(invert_refined(z, df, *args)[0]), 1e-4)

    def test_integrate_matches_sj_energy_convention(self):
        z = np.linspace(0, 1e-9, 101)
        f = -np.exp(-z / 2e-10)
        u = integrate(z, f)
        self.assertEqual(u[-1], 0.0)
        np.testing.assert_allclose(u[0], -2e-10 * (1 - np.exp(-5)), rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
