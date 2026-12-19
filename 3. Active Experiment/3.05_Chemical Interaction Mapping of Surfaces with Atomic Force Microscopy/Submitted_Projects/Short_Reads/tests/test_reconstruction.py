import unittest
import numpy as np
from reconstruction import reconstruct, metrics


def measurements(y, x, z):
    y, x, z = (a.ravel() for a in np.meshgrid(y, x, z, indexing="ij"))
    return np.column_stack([y, x, z, y + 3*x - z, x + 7*z, 0*y])


class Reconstruction(unittest.TestCase):
    def test_grid(self):
        axes = (np.arange(4), np.arange(5), np.arange(6))
        rows = measurements(*axes)[::-1]
        for method in ("linear", "nearest", "cubic", "rbf"):
            df, current = reconstruct(rows, axes, method)
            self.assertEqual(df.shape, (4, 5, 6))
            np.testing.assert_allclose(df.ravel(), rows[::-1, 3], atol=1e-8)
            np.testing.assert_allclose(current.ravel(), rows[::-1, 4], atol=1e-8)
        for method in ("linear", "cubic"):
            df, current = reconstruct(rows, ([1.5], [2.5], [.25]), method)
            self.assertAlmostEqual(df.item(), 8.75)
            self.assertAlmostEqual(current.item(), 4.25)

    def test_scattered(self):
        rows = measurements(*([[0, 1]] * 3))[:-1]
        df, _ = reconstruct(rows, ([.25, -1], [.25], [.25]))
        np.testing.assert_allclose(df.ravel(), [.75, 0])
        with self.assertRaises(ValueError):
            reconstruct(rows, ([0], [0], [0]), "cubic")

    def test_duplicates_and_chunks(self):
        rows = measurements(*([[0, 1]] * 3))
        rows = np.vstack([rows, rows[0]])
        rows[-1, 3] = 6
        df, _ = reconstruct(rows, ([0], [0], np.linspace(0, 1, 65537)))
        self.assertEqual(df[0, 0, 0], 3)
        self.assertEqual(df[0, 0, -1], -1)
        self.assertEqual(metrics(df, df)["rmse"], 0)

    def test_metrics(self):
        result = metrics([1, 4], [1, 2])
        self.assertEqual(result["rmse"], 2**.5)
        self.assertEqual(result["mae"], 1)
        with self.assertRaises(ValueError):
            metrics([np.nan], [1])
