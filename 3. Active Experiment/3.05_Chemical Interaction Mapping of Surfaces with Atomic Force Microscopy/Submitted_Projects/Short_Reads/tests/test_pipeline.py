import unittest
import numpy as np
from run_experiment import grid_sd
from physics import invert
from reconstruction import reconstruct


class Integration(unittest.TestCase):
    def test_grid_noise_against_individual_perturbations(self):
        sample = tuple(np.linspace(0,1,n) for n in (2,2,3))
        target = tuple(np.linspace(0,1,n) for n in (3,3,11))
        params = (28520.,40e-12,2080.)
        sigma = np.array([.1,.2,.3])
        rows = np.zeros((12,6))
        rows[:,:3] = np.indices((2,2,3)).reshape(3,-1).T / [1,1,2]
        basis = []
        for i in range(len(rows)):
            rows[:,3] = 0
            rows[i,3] = sigma[i%3]
            df,_ = reconstruct(rows,target)
            basis.append(invert(target[2]*1e-10,df,*params))
        np.testing.assert_allclose(grid_sd(sample,target,sigma,params),
                                   np.linalg.norm(basis,axis=0),rtol=1e-8)
