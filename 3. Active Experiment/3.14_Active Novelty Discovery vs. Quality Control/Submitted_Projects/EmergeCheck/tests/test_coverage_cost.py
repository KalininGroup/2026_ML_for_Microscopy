import unittest

import numpy as np

from micnovelty.agent import GaussianProcess
from micnovelty.coverage_cost import GridGaussianProcess, KERNEL
from micnovelty.kernels import KERNELS


class GridGaussianProcessTests(unittest.TestCase):
    def test_cached_conditioning_matches_direct_posterior(self):
        rng = np.random.default_rng(41)
        grid = rng.normal(size=(40, 5))
        kernel = KERNELS[KERNEL]
        direct = GaussianProcess(grid, len(grid), kernel=kernel)
        cached = GridGaussianProcess(grid, len(grid), kernel=kernel)
        for idx, score in zip(rng.permutation(len(grid)), rng.uniform(size=len(grid)), strict=True):
            cached.update(grid[idx], score)
            direct.update(grid[idx], score)
            mean, sd = cached.posterior(grid)
            direct_mean, direct_sd = direct.posterior(grid)
            np.testing.assert_allclose(mean, direct_mean, atol=1e-12)
            np.testing.assert_allclose(sd, direct_sd, atol=1e-12)
