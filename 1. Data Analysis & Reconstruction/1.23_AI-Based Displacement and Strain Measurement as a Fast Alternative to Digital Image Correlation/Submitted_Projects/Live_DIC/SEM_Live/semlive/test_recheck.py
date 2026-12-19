import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from pipeline import cpu
from .analysis import Monitor,register,Uncertain
from .display import layer,auto_limits,overlay,LAYERS
from .recheck import solve

class RecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpu(4)
        cls.a=cv.GaussianBlur(np.random.default_rng(3492).integers(0,256,(512,512),dtype='u1'),(5,5),.9)
    def test_expanded(self):
        image=cv.warpAffine(self.a,np.float32([[1,0,110],[0,1,-73]]),(512,512))
        with patch('semlive.analysis.spatial',side_effect=Uncertain('no descriptors')):
            info,f,_=Monitor(self.a).analyze(image,'shift')
        self.assertEqual(info['registration'],'expanded')
        np.testing.assert_allclose(np.nanmedian(f['uv'],axis=(0,1)),[110,-73],atol=.04)

    def test_unrelated(self):
        b=np.random.default_rng(550).integers(0,256,self.a.shape,dtype='u1')
        with self.assertRaises(Uncertain):
            register(self.a,b,(0,0),96,np.ones_like(self.a,bool))

    def test_affine(self):
        m=Monitor(self.a,pixel_um=.1)
        info,f,cur=m.analyze(np.roll(self.a,4,axis=1),'test')
        before={k:v.copy() for k,v in f.items() if isinstance(v,np.ndarray)}
        f['visual_sites'][20,20]=True
        solve(self.a,cur,f,m.window)
        for k,v in before.items():
            if k!='visual_sites':np.testing.assert_equal(f[k],v)
        self.assertFalse(f['dic_checked'][18:23,18:23].any())
        self.assertGreater(f['dic_checked'].sum(),1200)
        np.testing.assert_allclose(np.nanmedian(f['dic_uv_um'],axis=(0,1)),[.4,0],atol=.003)
        for i in range(20,len(LAYERS)):
            self.assertEqual(layer(f,i).shape,f['valid'].shape)
            self.assertTrue(np.isnan(layer(before,i)).all())
            self.assertEqual(overlay(self.a,f,i,.04,8).shape,(512,512,3))
        f['total_ok']=False
        solve(self.a,cur,f,m.window)
        self.assertFalse(f['dic_checked'].any())

    def test_band_preview_and_exclusions(self):
        from .localize import adaptive
        from mechanics import mechanics,slope
        y,x=np.mgrid[:60,:60]
        u=np.zeros((60,60,2),'f')
        u[...,0]=1.4*np.tanh((y-30)/1.5)
        v=np.ones_like(y,bool)
        f=dict(uv=u,valid=v,total_ok=True,scan_state='clear',flags=np.zeros_like(y,'u1'))
        limit=mechanics(*slope(u,v,10,2))['max_shear']
        z,weight=adaptive(f)
        self.assertGreater(z[30,30],limit[30,30])
        self.assertLess(weight[10,30],.01)
        f['flags'][30,30]=1
        self.assertTrue(np.isnan(adaptive(f)[0][28:33,28:33]).all())
        f['total_ok']=False
        self.assertFalse(np.isfinite(adaptive(f)[0]).any())

    def test_period_requires_material_and_image_evidence(self):
        from .periodic import diagnose
        rng=np.random.default_rng(42)
        image=rng.integers(30,200,(1024,1280),dtype='u1')
        y,x=np.mgrid[0:1024:10,0:1280:10]
        uv=np.stack([.09*np.cos(x*np.pi/64),0*x],-1).astype('f')
        f=dict(dic_uv=uv.copy(),dic_checked=np.ones_like(x,bool),dic_score=np.ones_like(x),
               strain_radius=2,strain_shape='square')
        self.assertEqual(diagnose(image,image,f)['period_x'],0)
        image[:,127::128]=0
        self.assertEqual(diagnose(image,image,f)['period_x'],128)
        np.testing.assert_array_equal(uv,f['dic_uv'])
        self.assertLess(np.nanmean(f['period_residual_shear']),1e-5)
