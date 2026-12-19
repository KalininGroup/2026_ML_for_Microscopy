import unittest

import numpy as np
import pandas as pd
from extended.adaptive_pilot.adaptive import GRID, calibration, choose, features, route


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.cal = dict(L0=10, low=0.1, high=0.2)

    def test_constant(self):
        f = features(np.zeros((128, 128)))
        self.assertFalse(f["reliable"])
        self.assertEqual(choose(f, self.cal, "sigma"), "fixed")
        self.assertEqual(route(f, dict(cal=self.cal, fallback="A16"), "fixed"), "A16")

    def test_frequency(self):
        y, x = np.indices((192, 192))
        f = features(np.sin(x * np.pi / 8) + np.sin(y * np.pi / 8))
        self.assertAlmostEqual(f["frequency"], 1 / 16, places=3)

    def test_scale_response(self):
        from scipy.ndimage import gaussian_filter

        noise = np.random.default_rng(117).normal(size=(256, 256))
        s = [features(gaussian_filter(noise, k))["scale"] for k in (2, 4)]
        self.assertTrue(1.55 < s[1] / s[0] < 2.5)

    def test_rules(self):
        f = dict(scale=16, reliable=True, q=0.25, density=11)
        self.assertEqual(len(GRID), 11)
        self.assertEqual(
            [choose(f, self.cal, k) for k in ["sigma", "depth", "spacing"]],
            ["S2", "H2", "D9"],
        )
        rule = dict(cal=self.cal, A="A8", cut=10, router="q50", fallback="fixed")
        self.assertEqual(route(f, rule, "H2"), "A8")
        self.assertEqual(route(dict(f, density=9), rule, "H2"), "H2")
        self.assertEqual(route(dict(f, density=10), rule, "H2"), "fixed")

    def test_no_calibration(self):
        f = pd.DataFrame(dict(scale=[3, 4], reliable=[True, True], q=[0.1, 0.2]))
        self.assertIsNone(calibration(f)["L0"])


if __name__ == "__main__":
    unittest.main()
