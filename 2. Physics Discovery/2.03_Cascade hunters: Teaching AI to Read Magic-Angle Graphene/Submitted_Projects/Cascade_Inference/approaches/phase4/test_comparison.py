"""Synthetic tests of QMC units, comparisons and solve-free disclosure."""
import unittest
import numpy as np

from .qmc import increments, rectangular, distribution, madrid
from .reveal import contrast


class Comparisons(unittest.TestCase):
    def test_occupation_and_signed_filling(self):
        raw = np.array([[13, 1, 4], [12, 1, 2], [12, -1, 1], [13, -1, 3]], float)
        nu, w, y = rectangular(raw, False)
        np.testing.assert_array_equal(nu, [0, 1])
        np.testing.assert_array_equal(w, [-1, 1])
        np.testing.assert_array_equal(y, [[1, 2], [3, 4]])
        raw[:, 0] -= 13
        np.testing.assert_array_equal(rectangular(raw, True)[0], [-1, 0])
        with self.assertRaises(ValueError):
            rectangular(raw[:-1], True)
        raw[-1] = raw[0]
        with self.assertRaises(ValueError):
            rectangular(raw, True)

    def test_madrid_repeated_coordinates(self):
        w = np.array([-1., -1. + 1.e-13, 1.])
        nu = np.array([-2., -2., 0.])
        data = np.array([[1., 1., 2.], [3., 3., 4.], [6., 6., 8.]])
        for second, expected in ((False, 1.), (True, 3.)):
            v, e, y = madrid(nu, w, data, second)
            np.testing.assert_array_equal(v, [-2., 0.])
            np.testing.assert_array_equal(e, [-1., 1.])
            self.assertEqual(y[0, 0], expected)
        data[0, 0] += 1.
        with self.assertRaises(ValueError):
            madrid(nu, w, data, False)

    def test_slopes_conditioned_on_material(self):
        points = [(1, 4, .8), (1, 6, .8), (1.02, 4, .8), (1, 4, .9)]
        obs = [dict(energy=k, width=None) for k in [2., 5., 8., 10.]]
        ans = increments(points, obs)
        self.assertEqual(ans["energy"]["n"], 1)
        self.assertEqual(ans["energy"]["median"], 1.5)
        self.assertEqual(ans["width"]["n"], 0)
        self.assertEqual(distribution([2., None, 4.])["median"], 3.)

    def test_signed_delta_loss_and_overlap(self):
        points = [(1, 8, .7), (1.04, 6, .8)]

        def profile(rhos):
            j = int(np.argmax(rhos))
            return dict(rho=rhos[j], point=points[j], material=[
                dict(point=p, rho=r) for p, r in zip(points, rhos)])
        out = contrast(profile([.44, .43]), profile([.41, .45]), [.005, .02, .05])
        self.assertEqual(out["overlap"], [0, 1, 2])
        self.assertAlmostEqual(out["loss_one_at_two"], .01)
        self.assertAlmostEqual(out["loss_two_at_one"], .04)
        np.testing.assert_allclose(out["delta"], [.04, -2., .1])
