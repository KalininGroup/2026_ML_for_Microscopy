"""Regression checks for the streaming reference and moment caches."""
import os
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from motion import moments,warp_grid
from pipeline import cpu
from .analysis import Monitor
from .demo import frames
from .tiles import TileCache
from s1.fast import variance,pooled
from s1.model import S1


class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpu(4)

    def test_grid_pooling(self):
        rng=np.random.default_rng(21)
        for h,w in ((96,96),(101,189),(256,320)):
            a,b=rng.standard_normal((2,h,w),dtype='f')
            uv=rng.standard_normal((*a[::10,::10].shape,2),dtype='f')
            warped=cv.remap(b,warp_grid(uv,a.shape,10),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            for size in (17,21,25,31):
                got=pooled(a,warped,size,variance(a,size))
                np.testing.assert_allclose(got,moments(a,b,uv,10,size),atol=2e-6,rtol=1e-6)

    def test_cached_and_tiled(self):
        frameset=list(frames())
        a=frameset[0][1]
        for limit,budget in [(1000000,0),(0,0),(0,32)]:
            with patch('semlive.tiles.CACHE_PIXELS',limit),patch.dict(os.environ,SEM_DIC_TILE_MIB=str(budget)):
                with patch('semlive.analysis.S1',lambda: S1(fast=False)):
                    old=Monitor(a)
                new=Monitor(a)
            for name,b in frameset[1:3]:
                i,f,_=old.analyze(b,name)
                j,g,_=new.analyze(b,name)
                self.assertEqual((i['state'],i['event']),(j['state'],j['event']))
                for key in ('valid','flags','strain_valid','reliable','visual_both'):
                    np.testing.assert_array_equal(f[key],g[key])
                for key in ('uv','strain','strain_confidence','vector_confidence','jump','blur','loss'):
                    np.testing.assert_allclose(f[key],g[key],atol=2e-6,rtol=1e-6)
            if limit==0:
                self.assertIsInstance(new.track,TileCache)
                self.assertLessEqual(new.track.reserved,new.track.limit)
                self.assertEqual(len(new.track.tiles),int(budget>0))

