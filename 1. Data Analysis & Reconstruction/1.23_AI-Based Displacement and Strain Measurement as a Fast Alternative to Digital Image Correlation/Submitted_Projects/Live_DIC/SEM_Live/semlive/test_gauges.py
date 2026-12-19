import unittest
import numpy as np
from mechanics import slope
from .display import overlay
from .analysis import Monitor
from .demo import frames
from pipeline import cpu

class Gauges(unittest.TestCase):
    def test_linear_and_missing(self):
        y,x=np.mgrid[:23,:23].astype('f')*10
        field=np.stack([.01*x-.04*y,.05*x+.02*y],-1)
        valid=np.ones(x.shape,bool)
        valid[7,7]=False
        for r in (1,2,3,6):
            for shape in ('circle','square'):
                g,v=slope(field,valid,10,r,shape)
                self.assertFalse(v[7,7])
                self.assertFalse(v[0].any())
                self.assertEqual(v[7+r,7+r],shape=='circle')
                self.assertLess(np.max(abs(g[v]-[[.01,-.04],[.05,.02]])),1e-5)

    def test_radius_and_scale(self):
        cpu(4)
        (_,a),(key,b)=list(frames())[:2]
        _,f,_=Monitor(a).analyze(b,key)
        _,g,_=Monitor(a,strain_radius=3,strain_shape='circle').analyze(b,key)
        self.assertEqual(g['gauge_span_px'],60)
        np.testing.assert_array_equal(f['uv'],g['uv'])
        self.assertLess(g['strain_valid'].sum(),f['strain_valid'].sum())
        before=g['max_shear'].copy()
        default=overlay(a,g,0,.04,8,0)
        other=overlay(a,g,0,.04,8,0,bounds=(-.1,.1))
        self.assertFalse(np.array_equal(default,other))
        np.testing.assert_array_equal(before,g['max_shear'])

