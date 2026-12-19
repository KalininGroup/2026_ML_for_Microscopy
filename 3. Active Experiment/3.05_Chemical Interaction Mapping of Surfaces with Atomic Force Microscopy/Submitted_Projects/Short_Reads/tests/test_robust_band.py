import unittest

import numpy as np

from confidence import z_interp_floor


class RobustBand(unittest.TestCase):
    def test_z_floor_zero_for_linear_curves(self):
        z = np.linspace(0, 30, 301)
        h = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
        mean = (h - 30.0)[None, :] * np.ones((2, 1)) * 0.01     # linear in z: PCHIP == linear
        f = z_interp_floor(h, mean, (None, None, z), (28520.0, 40e-12, 2080.0))
        np.testing.assert_allclose(f, 0, atol=1e-9)

    def test_z_floor_positive_for_curved(self):
        z = np.linspace(0, 30, 301)
        h = np.array([0.0, 2.0, 6.0, 15.0, 30.0])
        mean = -np.exp(-h / 2)[None, :]
        f = z_interp_floor(h, mean, (None, None, z), (28520.0, 40e-12, 2080.0))
        self.assertGreater(f.max(), 0)


if __name__ == "__main__":
    unittest.main()
