import unittest
import numpy as np
from confidence_study import calibrate, evaluate, split_xy


class BandTests(unittest.TestCase):
    def test_corrected_rank(self):
        data = np.arange(1.,21.)[:,None]
        self.assertEqual(calibrate(data,0*data),20.)
        self.assertEqual(calibrate(data,0*data,.1),19.)

    def test_coverage(self):
        truth = np.zeros((2,2))
        scores = evaluate([[1.,-1.],[2.,0.]],truth,1.)
        self.assertEqual(scores,dict(profile_coverage=.5,point_coverage=.75,width=2.))

    def test_bad_calibration(self):
        for values in (np.zeros((1,2)),np.full((20,2),np.nan)):
            with self.assertRaises(ValueError):
                calibrate(values,values)

    def test_tiles(self):
        idx,cal,test = split_xy()
        tile = ((idx[:,None]//20)*10 + idx[None,:]//20).ravel()
        self.assertEqual(len(set(tile[cal]) & set(tile[test])),0)
        self.assertEqual((cal.sum(),test.sum()),(648,648))
        self.assertTrue(np.min(abs(idx[:,None]-np.linspace(0,199,8)))>1)
