import unittest

import numpy as np

from confidence import loo_correlation, band


def rows_with(common):
    g = np.linspace(0, 19.9, 7)
    h = np.array([0.0, 2.0, 5.0, 12.0, 30.0])
    p = np.array(np.meshgrid(g, g, h, indexing="ij")).reshape(3, -1).T
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(7, 7))
    rows = np.zeros((len(p), 6))
    rows[:, :3] = p
    iy = np.searchsorted(g, p[:, 0])
    ix = np.searchsorted(g, p[:, 1])
    rows[:, 3] = np.exp(-p[:, 2] / 3) * (np.sin(p[:, 0] / 4) + common * 0.3 * shared[iy, ix]
                                        + 0.3 * rng.normal(size=len(p)))
    return rows


class SelfCal(unittest.TestCase):
    def test_correlation_matrix_valid(self):
        R, loo = loo_correlation(rows_with(1.0))
        np.testing.assert_allclose(np.diag(R), 1, atol=1e-12)
        np.testing.assert_allclose(R, R.T, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(R) > 0))
        self.assertEqual(len(loo), 5)

    def test_shared_texture_raises_correlation(self):
        hi = loo_correlation(rows_with(3.0))[0]
        lo = loo_correlation(rows_with(0.0))[0]
        self.assertGreater(np.mean(np.diag(hi, 1)[:3]), np.mean(np.diag(lo, 1)[:3]))

    def test_band_shapes(self):
        z = np.linspace(0, 30, 121)
        h = np.array([0.0, 2.0, 5.0, 12.0, 30.0])
        mean = -np.exp(-h / 3)[None, :] * np.ones((4, 1))
        u, s, curve = band(h, mean, 0.01 * np.ones_like(mean), np.eye(5), (None, None, z),
                           (28520.0, 40e-12, 2080.0), n_mc=8)
        self.assertEqual(u.shape, (4, 121))
        self.assertTrue(np.all(s >= 0) and curve > 0)


if __name__ == "__main__":
    unittest.main()
