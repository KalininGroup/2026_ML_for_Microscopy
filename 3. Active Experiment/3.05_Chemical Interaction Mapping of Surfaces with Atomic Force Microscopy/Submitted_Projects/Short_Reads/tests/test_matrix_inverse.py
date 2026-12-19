import unittest
import numpy as np
from scipy.special import i1e
from matrix_inverse import invert, kernel


class MatrixInverseTests(unittest.TestCase):
    params = (28520.,40e-12,2080.)

    def test_exponential(self):
        z = np.linspace(0,30,3001)*1e-10
        f0,A,k = self.params
        f = -1e-10*np.exp(-z/1e-10)
        df = f*i1e(A/1e-10)*f0/(k*A)
        pred,u = invert(z,df,*self.params)
        np.testing.assert_allclose(pred,f,atol=2e-15,rtol=0)
        np.testing.assert_allclose(u,f*1e-10,atol=1e-25,rtol=0)

    def test_ridge_against_dense(self):
        z = np.arange(31)*1.1e-11
        f0,A,k = self.params
        w = kernel(z[1],A,len(z))
        self.assertAlmostEqual(sum(w),1)
        df = np.random.default_rng(1).normal(size=(2,2,len(z)))
        matrix = np.zeros((30,30))
        for i,c in enumerate(w):
            matrix += c*np.eye(30,k=i)
        rhs = df[...,:-1].reshape(-1,30).T*(2*k*z[1]/f0)
        for ridge in (0.,.001):
            expected = np.linalg.solve(matrix.T@matrix+ridge*np.eye(30),matrix.T@rhs)
            f,u = invert(z,df,*self.params,ridge=ridge)
            np.testing.assert_allclose(-np.diff(f).reshape(-1,30).T,expected,atol=1e-21)
            self.assertFalse(f[...,-1].any() or u[...,-1].any())

    def test_invalid(self):
        for v in (-1,np.nan):
            with self.assertRaises(ValueError):
                invert([0.,1.],[0.,1.],*self.params,ridge=v)
