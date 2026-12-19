import unittest

import numpy as np

from pipeline import reconstruct, potential_with_band


class EndToEndPieces(unittest.TestCase):
    def setUp(self):
        g = np.linspace(0, 19.9, 6)
        h = np.array([0.0, 1.0, 3.0, 8.0, 30.0])
        p = np.array(np.meshgrid(g, g, h, indexing="ij")).reshape(3, -1).T
        self.rows = np.zeros((len(p), 6))
        self.rows[:, :3] = p
        self.rows[:, 3] = -np.exp(-p[:, 2] / 2) * (1 + 0.1 * np.sin(p[:, 0] / 3))

    def test_reconstruct_shapes_and_sd(self):
        q = np.random.default_rng(0).uniform(0, 19.9, (7, 2))
        h, mean, sd = reconstruct(self.rows, q)
        self.assertEqual(mean.shape, (7, 5))
        self.assertTrue(np.all(sd >= 0))
        np.testing.assert_array_equal(h, [0, 1, 3, 8, 30])

    def test_band_zero_when_sd_zero(self):
        z = np.linspace(0, 30, 301)
        native = (None, None, z)
        h = np.array([0.0, 1.0, 3.0, 8.0, 30.0])
        mean = -np.exp(-h / 2)[None, :] * np.ones((3, 1))
        u, s = potential_with_band(h, mean, np.zeros_like(mean), native, (28520.0, 40e-12, 2080.0), n_mc=4)
        self.assertEqual(u.shape, (3, 301))
        np.testing.assert_allclose(s, 0, atol=1e-9)
        self.assertLess(u[0, 0], 0)


if __name__ == "__main__":
    unittest.main()
