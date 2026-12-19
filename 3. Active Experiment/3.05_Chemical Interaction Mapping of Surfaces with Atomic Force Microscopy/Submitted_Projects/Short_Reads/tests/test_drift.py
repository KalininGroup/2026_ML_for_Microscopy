import unittest

import numpy as np

from drift_study import corrected_rows, gauge_sites


class Drift(unittest.TestCase):
    def test_corrected_rows_shift_each_layer_to_mean_actual_height(self):
        t = np.arange(8, dtype=float)
        rows = np.zeros((8, 6))
        rows[:, 2] = np.repeat([2.0, 1.0], 4)
        rows[:, 5] = t
        out = corrected_rows(rows, 0.1)
        np.testing.assert_allclose(out[:4, 2], 2.0 + 0.1 * t[:4].mean())
        np.testing.assert_allclose(out[4:, 2], 1.0 + 0.1 * t[4:].mean())
        np.testing.assert_array_equal(out[:, [0, 1, 3, 4, 5]], rows[:, [0, 1, 3, 4, 5]])

    def test_zero_drift_is_identity(self):
        rows = np.random.default_rng(0).random((10, 6))
        np.testing.assert_array_equal(corrected_rows(rows, 0.0)[:, 2], rows[:, 2])

    def test_gauge_sites_inside_scan(self):
        axes = (np.linspace(0, 19.9, 16), np.linspace(0, 19.9, 32))
        s = gauge_sites(axes)
        self.assertEqual(s.shape, (64, 2))
        self.assertTrue((s >= 1).all() and (s <= 18.9).all())


if __name__ == "__main__":
    unittest.main()
