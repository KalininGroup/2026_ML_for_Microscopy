import unittest
from unittest.mock import patch
import numpy as np
from .visual import Visual
from .display import layer,overlay

class ImageTests(unittest.TestCase):
    def test_alignment_overlap_and_block(self):
        model=Visual()
        a=np.full((131,165),80,'u1')
        pred=np.zeros((66,83),'f')
        pred[15:48,35:37]=.95
        pred[30,17]=1
        y,x=np.indices((14,17),dtype='f')
        dst=np.stack([x*10+20,y*10],axis=-1)
        f=dict(valid=x>=0,candidate=(x==5),flags=np.zeros_like(x,'u1'),max_shear=x*0)
        with patch.object(model,'predict',return_value=pred):
            stats=model.measure(a,np.ones_like(a),dst,f,False)
            self.assertGreater(stats['agreement_sites'],0)
            self.assertTrue(layer(f,19)[6,5])
            self.assertFalse(layer(f,19)[6,7])
            self.assertFalse(f['visual_sites'][6,1])
            self.assertTrue((overlay(a,f,15,.04,8,16)[60,50]!=80).any())
            self.assertEqual(model.measure(a,np.ones_like(a),dst,f,True)['agreement_sites'],0)
            self.assertTrue(f['visual_sites'].any())
    def test_odd_tiles_and_old_session(self):
        image=np.full((129,1041),100,'u1')
        out=Visual().predict(image)
        self.assertEqual(out.shape,(65,521))
        self.assertTrue(np.isfinite(out).all())
        for mode in [18,19]:
            self.assertTrue(np.isnan(layer({'max_shear':out},mode)).all())

