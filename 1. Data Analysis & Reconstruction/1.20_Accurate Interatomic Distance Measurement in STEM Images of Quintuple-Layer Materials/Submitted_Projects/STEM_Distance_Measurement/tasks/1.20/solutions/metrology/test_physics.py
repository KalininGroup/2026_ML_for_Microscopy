"""CPU-only physics refinement checks. No external images or network needed."""

import unittest

import numpy as np

from physics import refine

PX = 0.1


def scene(delta_pm):
    # Five inequivalent layers per block. The two outer spacings deliberately
    # differ by 19 pm. Re-render spots after moving the layers in real space.
    ds = np.array([1.27, 1.91, 1.78, 1.46, 2.64 + delta_pm / 100])
    i, j = np.indices((15, 6)).reshape(2, -1)
    y = (1.2 + np.r_[0, np.tile(ds, 3).cumsum()][i]) / PX
    x = (1.8 + (j + (i % 3) / 3) * 3.45) / PX
    p = np.column_stack([x, y])
    grid = np.arange(286)

    def gauss(q):
        return np.exp(-0.5 * ((grid[None, :] - q[:, None]) / 4.2) ** 2)

    image = (gauss(y) * np.array([1.0, 1.4, 1.1, 1.5, 1.0])[i % 5, None]).T @ gauss(x)
    return image, p


class TestPhysics(unittest.TestCase):
    def test_asymmetric_layer_spacing(self):
        image, p = scene(0)
        start = p + np.random.default_rng(42).normal(scale=0.4, size=p.shape)
        q = refine(image, start, PX)
        self.assertEqual(q.shape, p.shape)
        rows = q[:, 1].reshape(15, 6).mean(1)
        intervals = np.diff(rows) * 100 * PX
        np.testing.assert_allclose(intervals[::5], 127, atol=0.4)
        np.testing.assert_allclose(intervals[3::5], 146, atol=0.4)

    def test_signed_gap(self):
        q = []
        start = scene(0)[1]
        for amp in (-5, 5):
            image, _ = scene(amp)
            result = refine(image, start, PX)
            q.append(np.diff(result[:, 1].reshape(15, 6).mean(1))[4::5] * 100 * PX)
        np.testing.assert_allclose((q[1] - q[0]) / 2, 5, atol=0.2)

    def test_no_pooling_and_order(self):
        image, p = scene(0)
        start = p + np.array([0.7, -0.5])
        q = refine(image, start[::-1], PX, project=False)[::-1]
        self.assertLess(np.median(np.linalg.norm(q - p, axis=1)), 0.1)
        np.testing.assert_allclose(start, p + np.array([0.7, -0.5]))

    def test_guardrails(self):
        image = np.zeros((32, 32))
        self.assertEqual(refine(image, [], PX).shape, (0, 2))
        p = np.array([[10, 10], [20, 20], [-1, -1]])
        np.testing.assert_array_equal(refine(image, p, PX), p)
        with self.assertRaises(ValueError):
            refine(image, p, 0)
        with self.assertRaises(ValueError):
            refine(image, [[np.nan, 1]], PX)


if __name__ == "__main__":
    unittest.main()
