import unittest
import numpy as np
from scipy.integrate import cumulative_trapezoid
import physics

PARAMS = 28520., 40e-12, 2080.


class TestPhysics(unittest.TestCase):
    def test_exponential(self):
        metrics = physics.validate()
        self.assertLess(metrics["force_relative_l2"], .05)
        self.assertLess(metrics["energy_relative_l2"], .05)
        self.assertLess(metrics["forward_relative_l2"], .0001)

    def test_linear_df_exact_singular_integral(self):
        # df = a + b*(t-z), integrate powers analytically to finite endpoint.
        z = np.linspace(0,1e-9,23)
        b = 3e9
        a = 2 + z*b
        d = z[-1]-z
        f0,A,k = PARAMS
        f = 2*k/f0*(a*d+b*d**2/2 + np.sqrt(A/np.pi)/8*(
            2*a*np.sqrt(d)+2*b*d**1.5/3) - b*A**1.5*np.sqrt(2*d))
        energy = -cumulative_trapezoid(f[::-1],z[::-1],initial=0)[::-1]
        pred = physics.invert(z,a,*PARAMS)
        for value,expected in zip(pred,(f,energy)):
            np.testing.assert_allclose(value, expected, rtol=1e-10)

    def test_uncertainty(self):
        z = np.linspace(0,3e-9,40)
        sigma = np.linspace(.01,.03,len(z))
        basis = physics.invert(z,np.diag(sigma),*PARAMS)
        for std, matrix in zip(physics.uncertainty(z,sigma,*PARAMS),basis):
            np.testing.assert_allclose(std, np.linalg.norm(matrix,axis=0),rtol=1e-8)

    def test_separate(self):
        bulk = np.full((12,13,10), -2.)
        apex = np.zeros_like(bulk)
        apex[2:7,2:7] = 1.
        a,b = physics.separate(apex+bulk)
        np.testing.assert_array_equal(a,apex)
        np.testing.assert_array_equal(b,bulk)

    def test_grid(self):
        for z in ([0.,0.], [1.,0.], [0.,1.,3.]):
            with self.assertRaises(ValueError):
                physics.invert(z,z,*PARAMS)
