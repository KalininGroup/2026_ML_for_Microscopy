import unittest
import numpy as np
from membrane.morphology import extract_features
class Test(unittest.TestCase):
    def test_scale(self):
        a=np.zeros((100,100),np.uint8)
        a[30:40,20:80]=255
        r=extract_features(a,10)
        self.assertAlmostEqual(r['area_um2'],.06)
        self.assertAlmostEqual(r['edt_median_nm'],100)
    def test_coverage(self):
        a=np.zeros((100,100),bool)
        a[20:40,20:80]=True
        v=np.ones_like(a)
        v[:,50:]=False
        self.assertEqual(extract_features(a,7,v)['positive_px'],600)
