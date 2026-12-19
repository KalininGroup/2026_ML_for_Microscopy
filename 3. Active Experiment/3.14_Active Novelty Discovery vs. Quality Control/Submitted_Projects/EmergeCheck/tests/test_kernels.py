import unittest

import numpy as np

from micnovelty.agent import GaussianProcess, _matern
from micnovelty.kernels import BASELINE, KERNELS


class KernelTests(unittest.TestCase):
    def test_catalogue_has_unit_diagonal_and_psd(self):
        x = np.random.default_rng(19).normal(size=(24, 5))
        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                gram = kernel(x, x)
                np.testing.assert_allclose(np.diag(gram), 1.)
                np.testing.assert_allclose(gram, gram.T)
                self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -1e-12)
        np.testing.assert_array_equal(KERNELS[BASELINE](x[:4], x[4:]), _matern(x[:4], x[4:]))

    def test_incremental_gp_uses_the_same_nondefault_kernel_in_both_paths(self):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern

        x = np.random.default_rng(35).uniform(size=(12, 5))
        y = np.linspace(.10, .95, 8)
        gp = GaussianProcess(x, 8, kernel=KERNELS["m32_spatial"])
        for row, score in zip(x, y):
            gp.update(row, score)
        comparison = GaussianProcessRegressor(
            kernel=ConstantKernel(.30**2) * Matern(length_scale=[.55, .55, 1.8, 1.8, 1.8], nu=1.5),
            alpha=.12**2, optimizer=None,
        )
        comparison.fit(x[:8], y - gp.mean)
        expected_mean, expected_sd = comparison.predict(x[8:], return_std=True)
        mean, sd = gp.posterior(x[8:])
        np.testing.assert_allclose(mean, expected_mean + gp.mean)
        np.testing.assert_allclose(sd, expected_sd)
