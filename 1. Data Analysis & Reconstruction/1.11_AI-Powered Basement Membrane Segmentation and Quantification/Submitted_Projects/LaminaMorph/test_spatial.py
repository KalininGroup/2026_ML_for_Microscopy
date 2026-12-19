import unittest
from membrane.spatial import register,propagate
import numpy as np
class Spatial(unittest.TestCase):
    def test_move(self):
        a=np.random.default_rng(42).integers(0,256,(512,512),dtype=np.uint8)
        b=np.roll(a,4,axis=1)
        p=register([a,b],0)[2]
        self.assertAlmostEqual(p[0][0,2]-p[1][0,2],4,delta=.5)
        m=np.zeros_like(a);m[100:120,50:400]=1
        z,v=propagate([b,a,b],m,1)
        np.testing.assert_array_equal(z[1],m)
        self.assertLess(abs(z[0].sum().item()-m.sum().item()),100)
        self.assertTrue((z<=v).all())
