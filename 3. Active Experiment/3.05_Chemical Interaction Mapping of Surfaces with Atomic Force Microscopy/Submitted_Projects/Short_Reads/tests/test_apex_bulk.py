import unittest

import numpy as np

import apex_bulk as ab


class Separation(unittest.TestCase):
    def test_recovers_apex_with_tilt_and_corner_molecule(self):
        u, A, B, L, yy, xx, z = ab.synthetic("corner+tilt", n=32, z=np.linspace(0, 30, 61))
        m = ab.background_mask(L, 0.15)
        apex = ab.separate(u, yy, xx, m, ab.choose_order(u, yy, xx, m))[0]
        self.assertLess(np.sqrt(np.mean((apex - A) ** 2)), 0.05 * np.sqrt(np.mean(A[..., z <= 3] ** 2)))

    def test_cv_picks_quadratic_for_curved_bulk(self):
        u, A, B, L, yy, xx, z = ab.synthetic("centred+tilt+curved", n=32, z=np.linspace(0, 30, 61))
        self.assertEqual(ab.choose_order(u, yy, xx, ab.background_mask(L, 0.15)), 2)

    def test_bulk_plus_apex_is_total(self):
        u, A, B, L, yy, xx, z = ab.synthetic("edge+tilt+noise", n=24, z=np.linspace(0, 30, 31))
        apex, bulk, spread = ab.ensemble(u, yy, xx, L)
        np.testing.assert_allclose(apex + bulk, u)
        self.assertTrue(np.all(spread >= 0))

    def test_mask_fraction(self):
        L = np.random.default_rng(0).normal(size=(20, 20))
        self.assertAlmostEqual(ab.background_mask(L, 0.2).mean(), 0.2, delta=0.01)

    def test_decay_length_of_exponential(self):
        z = np.linspace(0, 5, 51)
        apex = np.ones((4, 4, 1)) * np.exp(-z / 1.3)
        self.assertAlmostEqual(ab.decay_length(z, apex)[0], 1.3, places=6)


if __name__ == "__main__":
    unittest.main()
