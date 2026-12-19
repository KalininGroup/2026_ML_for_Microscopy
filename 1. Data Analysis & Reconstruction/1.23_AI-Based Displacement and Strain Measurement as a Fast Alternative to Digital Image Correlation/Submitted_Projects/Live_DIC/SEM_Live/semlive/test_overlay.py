import unittest
import numpy as np
from .display import overlay


class Overlay(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((401,110),90,'u1')
        flags=np.zeros((41,11),'u1')
        flags[38,1:6]=[1,2,4,7,8]
        score=np.ones_like(flags,dtype='f')
        score[38,6]=.1
        self.f=dict(flags=flags,strain_valid=flags!=8,strain_confidence=score,
                    max_shear=np.full_like(score,.025),reliable=flags==0)

    def test_select_independent_layers(self):
        gray=np.repeat(self.ref[...,None],3,axis=2)
        for bit,x in [(1,10),(2,20),(4,30),(8,60)]:
            out=overlay(self.ref,self.f,15,.04,8,bit)
            for i in [10,20,30,50,60]:
                self.assertEqual(bool(np.any(out[380,i]!=90)),i==x)
        np.testing.assert_array_equal(overlay(self.ref,self.f,0,.04,8,7,0,0),gray)
        np.testing.assert_array_equal(overlay(self.ref,self.f,15,.04,8,0),gray)

    def test_combined(self):
        out=overlay(self.ref,self.f,16,.04,8,7)
        # Colours remain visible across the chunk boundary and outside screened strain.
        self.assertGreaterEqual(len(np.unique(out[379:385,36:44].reshape(-1,3),axis=0)),3)
        self.assertTrue(np.all(out[380,50]==90))
        self.assertTrue(np.any(out[380,10]!=90))
        self.assertTrue(np.any(out[380,80]!=90))
        self.assertEqual(overlay(self.ref,self.f,0,.04,8,15,size=(50,180)).shape,(180,50,3))

class MapChoices(unittest.TestCase):
    def test_grouping(self):
        from .map_menu import GROUPS, REFERENCE, LAYERS, available
        modes = [i for _, sections in GROUPS for part in sections for i in part]
        self.assertEqual(sorted(modes + [REFERENCE]), list(range(len(LAYERS))))
        self.assertEqual(available(None), {REFERENCE})
        self.assertFalse(available({}).intersection(range(20,32)))

    def test_optional_results(self):
        from .map_menu import available
        x = np.ones((3,4))
        f = dict(dic_shear=x, dic_strain=np.stack([x]*3,-1), dic_score=x,
                 dic_uv=np.stack([x]*2,-1), dic_checked=x<0, dic_stable=x>0,
                 checked_confidence=x*np.nan, period_residual_shear=x*np.nan)
        self.assertEqual(available(f).intersection(range(20,32)),set(range(21,29)))
        f.update(dic_checked=x>0,dic_stable=x<0,s1_checked=x>0,
                 checked_confidence=x,period_residual_shear=x)
        self.assertEqual(available(f).intersection(range(20,32)),set(range(20,32))-{28})
