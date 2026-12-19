import unittest
import numpy as np
import physics
from tail_study import invert_tail, synthetic


class TailTests(unittest.TestCase):
    params = (28520.,40e-12,2080.)
    z = np.linspace(0,1e-9,101)

    def test_fallback(self):
        x = self.z/1e-10
        df = np.vstack([np.zeros_like(x),np.ones_like(x),x,np.sin(3*x)])
        for method in ("truncate","power","exponential"):
            np.testing.assert_array_equal(invert_tail(self.z,df,*self.params,method=method),
                                          physics.invert(self.z,df,*self.params))

    def test_exact_exponential_extension(self):
        z = np.linspace(0,3e-9,301)
        df = -np.exp(-z/2e-10)
        expected = physics.invert(z,df,*self.params)
        actual = invert_tail(self.z,np.stack([df[:101],np.ones(101)]),*self.params)
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(a[0],b[:101],rtol=1e-9)
        np.testing.assert_array_equal([a[1] for a in actual],
                                      physics.invert(self.z,np.ones(101),*self.params))

    def test_algebraic(self):
        rows = {r[2]:r[-1] for r in synthetic() if r[:2]==["algebraic",30]}
        self.assertLess(rows["power"],rows["exponential"])
        self.assertLess(rows["exponential"],rows["truncate"])
