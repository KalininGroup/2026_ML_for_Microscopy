import unittest
import numpy as np
from adaptive_z import choose_height,scan


class AdaptiveTest(unittest.TestCase):
    def test_known_curvature(self):
        x = np.arange(5.)
        self.assertEqual(choose_height(x,x**4),3.5)
        self.assertEqual(choose_height(x[::-1],(x[::-1])**4),3.5)
        self.assertEqual(choose_height(x,(4-x)**4),.5)
        self.assertEqual(choose_height([0,1,3],[1,1,1]),2.)
        with self.assertRaises(ValueError):
            choose_height([0,1,1],[1,1,1])

    def test_budget_and_replay(self):
        for mode in ["adaptive","quadratic","uniform"]:
            calls = []
            def f(h):
                calls.append(h)
                return [np.exp(-h),np.sin(h)]
            z,v = scan(f,(0,30),16,mode)
            np.testing.assert_array_equal(z,calls)
            self.assertEqual(len(set(calls)),16)
            self.assertEqual((min(calls),max(calls)),(0,30))
            if mode=="adaptive":
                for i in range(5,16):
                    self.assertEqual(choose_height(z[:i],v[:i]),z[i])

    def test_invalid(self):
        for mode,n in [("missing",6),("adaptive",4)]:
            with self.assertRaises(ValueError):
                scan(None,(0,30),n,mode)
