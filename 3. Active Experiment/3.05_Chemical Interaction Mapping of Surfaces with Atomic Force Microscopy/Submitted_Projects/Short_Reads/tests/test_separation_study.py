import unittest
import numpy as np
from separation_study import METHODS, separate, synthetic


class SeparationTests(unittest.TestCase):
    def test_plane(self):
        y,x = np.mgrid[:40,:60]
        bg = 3 + (x+2*y)[...,None]*np.array([1.,3.])
        u = bg.copy()
        u[10:20,20:30] += 4
        for method in ("plane","perimeter"):
            a,b = separate(u,method)
            np.testing.assert_allclose(b,bg)
            np.testing.assert_allclose(a+b,u)

    def test_diagnostics(self):
        for _,u,_,_ in synthetic():
            for method in METHODS:
                a,b = separate(u,method)
                np.testing.assert_allclose(a+b,u)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            separate(np.ones((2,2,3)))
        with self.assertRaises(ValueError):
            separate(np.ones((5,5,3)), "unknown")
