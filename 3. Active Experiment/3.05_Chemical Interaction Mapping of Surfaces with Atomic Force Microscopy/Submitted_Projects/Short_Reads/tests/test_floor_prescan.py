import math
import unittest

import numpy as np

from gp_xy import predict
from layered import reconstruct
from prescan import covariates, settle, BLUR_A


def plane(xy):
    return np.sin(xy[:, 0] / 4) + np.cos(xy[:, 1] / 5)


class WidePrior(unittest.TestCase):
    def test_wide_smooths_texture(self):
        g = np.linspace(0, 20, 12)
        xy = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
        q = np.random.default_rng(1).uniform(0, 20, (300, 2))
        signal = 0.01 * plane(xy)
        noisy = signal + np.random.default_rng(2).normal(0, 0.03, len(xy))
        err = {v: np.sqrt(np.mean((predict(xy, noisy[:, None], q, v)[0][:, 0] - 0.01 * plane(q)) ** 2))
               for v in ("iso", "wide")}
        self.assertLess(err["wide"], 0.7 * err["iso"])

    def test_wide_keeps_clean_planes(self):
        g = np.linspace(0, 20, 10)
        xy = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
        q = np.random.default_rng(3).uniform(1, 19, (200, 2))
        m = {v: predict(xy, plane(xy)[:, None], q, v)[0][:, 0] for v in ("iso", "wide")}
        np.testing.assert_allclose(m["wide"], m["iso"], atol=0.05)


class CurrentPrior(unittest.TestCase):
    def setUp(self):
        g = np.linspace(0, 20, 8)
        self.xy = np.array(np.meshgrid(g, g, [1.0], indexing="ij")).reshape(3, -1).T
        self.q = np.random.default_rng(4).uniform(0, 20, (50, 2))

    def rows(self, values):
        out = np.zeros((len(self.xy), 6))
        out[:, :3] = self.xy[:, [0, 1, 2]]
        out[:, 3] = values
        return out

    def test_informative_prior_selected(self):
        cov = lambda p: np.sin(p[:, 0] * 1.3) * np.cos(p[:, 1] * 0.9)
        reconstruct(self.rows(3 * cov(self.xy[:, :2]) + 1), self.q, covariate=[cov], variant="wide")
        self.assertEqual(reconstruct.last_choice, [0])

    def test_uninformative_prior_ignored(self):
        rng = np.random.default_rng(5)
        cov = lambda p: rng.normal(size=len(p))
        reconstruct(self.rows(plane(self.xy[:, :2])), self.q, covariate=[cov], variant="wide")
        self.assertEqual(reconstruct.last_choice, [-1])


class Prescan(unittest.TestCase):
    def test_settle_charges_wait(self):
        class Fake:
            def measure(self, x, y, z, t):
                self.t = t
                return t
        sim = Fake()
        _, wait = settle(sim, 0, 0, 30, 0, 0.015, 0.001)
        self.assertAlmostEqual(wait, 0.015 * math.log1p(30 / 0.001))
        self.assertEqual(sim.t, wait)

    def test_covariates_cover_blurs(self):
        g = np.linspace(0, 19.9, 16)
        data = dict(current=np.exp(-np.add.outer(g, g) / 5), gy=g, gx=g)
        cands = covariates(data)
        self.assertEqual(len(cands), len(BLUR_A))
        p = np.array([[3.0, 4.0]])
        self.assertAlmostEqual(float(cands[0](p)[0]), -7 / 5 + np.log1p(1e-6 * np.exp(7 / 5)), places=2)


if __name__ == "__main__":
    unittest.main()
