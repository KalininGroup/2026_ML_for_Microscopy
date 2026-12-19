import unittest
import numpy as np
from density_scan import schedule, TOL
from density_eval import queries


class BudgetTests(unittest.TestCase):
    def test_settling(self):
        heights = 30*np.linspace(1,0,16)**2
        tau = .015
        for n in (64,1024):
            waits,dwell = schedule(heights,tau,n,25.6,TOL)
            self.assertAlmostEqual(waits.sum()+dwell*16*n,25.6)
            self.assertEqual(waits[0],0)
            actual = heights[0]
            for z,t in zip(heights,waits):
                actual = z+(actual-z)*np.exp(-t/tau)
                self.assertLessEqual(abs(actual-z),TOL+1e-12)
                actual = z+(actual-z)*np.exp(-n*dwell/tau)

    def test_no_wait_and_short_budget(self):
        waits,dwell = schedule([30,0],.015,64,3.2,0)
        self.assertFalse(waits.any())
        self.assertAlmostEqual(dwell,.025)
        with self.assertRaises(ValueError):
            schedule([30,0],.015,64,.01,TOL)

    def test_shared_holdout(self):
        axis = np.arange(200)*.1
        ij,q,keep = queries((axis,axis))
        self.assertEqual(len(q),451)
        self.assertTrue(keep.any())
        np.testing.assert_allclose(ij*.1,q)
        for n in (8,16,32):
            near = abs(ij[keep,:,None]-np.linspace(0,199,n)).min(2)<=1
            self.assertFalse(near.all(1).any())
