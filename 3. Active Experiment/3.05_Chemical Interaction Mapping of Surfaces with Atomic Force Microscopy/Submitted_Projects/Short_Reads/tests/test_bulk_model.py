import unittest

import numpy as np

from bulk_model import models, fit


class BulkModels(unittest.TestCase):
    def test_all_models_zero_at_far_cut(self):
        for name, (fn, start, lo, hi) in models().items():
            self.assertAlmostEqual(float(fn(start, np.array([30.0]))[0]), 0.0, places=9, msg=name)

    def test_exponential_fit_recovers_parameters(self):
        fn, start, lo, hi = models()["exponential"]
        z = np.linspace(0, 30, 61)
        p = fit(fn, start, lo, hi, z, fn([500.0, 3.0], z))
        np.testing.assert_allclose(p, [500.0, 3.0], rtol=1e-6)


class TailInvert(unittest.TestCase):
    def test_tail_reduces_truncation_error(self):
        from bulk_model import tail_invert
        from active_eval import invert, MEV
        import physics
        params = (28520.0, 40e-12, 2080.0)
        z = np.linspace(0, 30, 301)
        zext = np.linspace(0, 60, 601)
        u_true = -800 * (np.exp(-zext / 5) - np.exp(-30 / 5))          # meV, zero at 30 Å
        force = -np.gradient(u_true * MEV, zext * 1e-10)
        df = physics.forward(zext * 1e-10, force, *params)[:301][None, :] * np.ones((3, 1))
        plain = invert(z * 1e-10, df, *params)[1] / MEV
        fixed, p = tail_invert(z, df, params)
        err = lambda u: np.sqrt(np.mean((u - u_true[:301]) ** 2))
        self.assertLess(err(fixed), 0.6 * err(plain))
        self.assertAlmostEqual(p[1], 5.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
