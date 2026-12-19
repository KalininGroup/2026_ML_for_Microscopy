"""Large drift, tile boundaries, localized displacement and rejected matches."""
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from mechanics import mechanics,slope
from pipeline import cpu
from .analysis import Monitor,Uncertain
from .spatial import spatial
from .display import layer


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpu(4)

    def test_large_translation_and_band(self):
        rng=np.random.default_rng(349)
        a=cv.GaussianBlur(rng.normal(125,75,(1600,3000)).astype('f'),(7,7),1).clip(0,255).astype('u1')
        y,x=np.indices(a.shape,dtype='f')
        def ux(x,y):return 1050+.033*(x-920)+2*np.tanh((y-900)/16)
        def vy(y):return -64-.014*(y-760)
        Y=(y+64-.014*760)/.986
        X=(x-1050+.033*920-2*np.tanh((Y-900)/16))/1.033
        b=cv.remap(a,X,Y,cv.INTER_CUBIC)
        with patch("semlive.tiles.CACHE_PIXELS",0):
            m=Monitor(a,(13,100,1837,1363))
        info,f,_=m.analyze(b,'b')
        X,Y=m.xy.transpose(2,0,1)+np.float32([13,100])[:,None,None]
        truth=np.stack([ux(X,Y),vy(Y)],-1)
        error=np.linalg.norm(f['uv']-truth,axis=2)
        self.assertEqual(info['registration'],'spatial')
        self.assertEqual(info['state'],'TRACKING')
        self.assertGreater(info['usable'],.8)
        self.assertGreater(f['valid'].mean(),.88)
        self.assertLess(np.nanmean(error),.035)
        # Both directions cross a tile boundary at 900 px in ROI coordinates.
        for seam in [error[90,8:-8],error[8:-8,90]]:
            self.assertTrue(np.all(np.isfinite(seam)))
            self.assertLess(np.percentile(seam,95),.08)
        expected=mechanics(*slope(truth,f['valid'],10))['max_shear']
        profile=np.median(f['max_shear'][75:86,8:-8],axis=1)
        self.assertEqual(profile.argmax(),5)
        self.assertAlmostEqual(profile.max(),np.median(expected[80,8:-8]),delta=.004)
        self.assertTrue(np.isnan(layer(f,16)[~f['reliable']]).all())
        self.assertLess(np.nanmean(error),np.mean(np.linalg.norm(f['seed_px']-truth,axis=2)))

    def test_unrelated_and_masked(self):
        rng=np.random.default_rng(945)
        a,b=rng.integers(0,256,(2,512,512),dtype='u1')
        with self.assertRaises(Uncertain):
            spatial(a,b,(0,0),np.ones(a.shape,bool))
        with self.assertRaises(Uncertain):
            spatial(a,a,(0,0),np.zeros(a.shape,bool))

