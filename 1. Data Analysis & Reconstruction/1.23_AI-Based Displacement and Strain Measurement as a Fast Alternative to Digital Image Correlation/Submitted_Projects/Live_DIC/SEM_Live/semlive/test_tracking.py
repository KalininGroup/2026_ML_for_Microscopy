import unittest
import numpy as np
import cv2 as cv
from motion import coords
from pipeline import cpu
from .analysis import Monitor
from .tracking import scan_rows
from .demo import frames
from .test_live import scratch
from .onset import score


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpu(4)
        cls.seq=list(frames())

    def test_blur_and_jump_freeze(self):
        m=Monitor(self.seq[0][1],incremental=True,check_every=3)
        anchors=[]
        for key,image in self.seq[1:]:
            info,f,_=m.analyze(image,key)
            anchors.append(m.anchor.key)
            self.assertTrue(np.all(np.isnan(f['uv'][~f['valid']])))
            self.assertTrue(np.isfinite(f['strain'][f['strain_valid']]).all())
        self.assertEqual(anchors[2],anchors[1])
        self.assertEqual(len(set(anchors[3:])),1)
        self.assertEqual(info['onset'],'05_frame')

    def test_composed_motion(self):
        a=self.seq[0][1]
        m=Monitor(a,incremental=True,check_every=30)
        grid=coords(a.shape)
        for i in range(1,9):
            scale=np.float32([1+.011*i,1-.003*i])
            translation=np.float32([-1.25,1.8])*i
            src=(grid-255.5-translation)/scale+255.5
            b=cv.remap(a,src,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
            info,f,cur=m.analyze(b,str(i))
        truth=(grid-255.5)*(scale-1)+translation
        v=f['valid']
        epe=np.linalg.norm((f['uv']-truth[::10,::10])[v],axis=1)
        self.assertGreater(v.sum(),1400)
        self.assertLess(float(epe.mean()),.05)
        self.assertEqual(info['anchor'],'7')
        self.assertEqual(info['depth'],8)
        self.assertEqual(info['tracking'],'composed')

    def test_large_stretch_and_history(self):
        a=self.seq[0][1]
        m=Monitor(a,incremental=True)
        p=coords(a.shape)
        for i in range(1,23):
            scale=np.float32([1-.005*i,1+.019*i])
            b=cv.remap(a,(p-255.5)/scale+255.5,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
            info,f,_=m.analyze(b,str(i))
            self.assertTrue(info['promoted'])
            # Even a poor historical score cannot veto a strong new link.
            if i==12:
                m.anchor.vector.fill(.08)
                m.anchor.strain.fill(.08)
        err=np.linalg.norm(f['uv']-(p[::10,::10]-255.5)*(scale-1),axis=2)
        self.assertGreater(info['step_conf'],.9)
        self.assertLess(info['vector_conf'],.1)
        self.assertFalse(info['total_ok'])
        self.assertFalse(f['reliable'].any())
        self.assertGreater(info['retained'],.65)
        self.assertLess(np.nanpercentile(err,95),.15)
        self.assertAlmostEqual(float(np.nanmedian(f['strain'][...,1])),.5*(scale[1]**2-1),delta=.002)

    def test_damaged_material_excluded_in_new_crop(self):
        from .tracking import promote
        a=self.seq[0][1]
        m=Monitor(a,incremental=True)
        _,f,cur=m.analyze(a,'first')
        f['flags'][20,20]=2
        f['uv'][20,20]=[30,10]
        key=promote(m,cur,np.ones_like(cur),'masked',f,1)
        self.assertFalse(key.valid[20,20])
        self.assertTrue(key.valid[20,25])
        self.assertFalse(key.mask[210,230])
        self.assertTrue(key.mask[200,200])

    def test_whole_frame_with_background(self):
        ref=np.full((840,920),9,'u1')
        ref[171:683,198:710]=self.seq[0][1]
        m=Monitor(ref,incremental=True)
        self.assertTrue(m.auto_mask)
        self.assertTrue(m.mask[410,450])
        self.assertFalse(m.mask[100,450])
        for i in range(1,4):
            info,f,_=m.analyze(np.roll(ref,i*7,axis=1),str(i))
            self.assertTrue(info['promoted'])
            self.assertEqual(info['depth'],i)
            self.assertFalse(f['valid'][10,45])
            np.testing.assert_allclose(f['uv'][41,45],[7*i,0],atol=.1)
        for kwargs in (dict(auto_texture=False),dict(mask=np.ones_like(ref))):
            m=Monitor(ref,incremental=True,**kwargs)
            self.assertFalse(m.auto_mask)
            self.assertTrue(m.mask.all())

    def test_row_jitter(self):
        a=self.seq[0][1]
        p=coords(a.shape)
        p[...,0]+=np.random.default_rng(59).normal(0,.6,len(a))[:,None]
        b=cv.remap(a,p,None,cv.INTER_CUBIC,borderMode=1)
        self.assertEqual(scan_rows(a,'flag')[3],'clear')
        m=Monitor(a,scan='flag',incremental=True)
        d,f,_=m.analyze(b,'distorted')
        self.assertEqual(d['event'],'INDETERMINATE')
        self.assertEqual(d['state'],'CHECK SCAN')
        self.assertIsNone(m.anchor)
        self.assertFalse(f['reliable'].any())
        corrected,delta,_,state=scan_rows(b,'correct')
        self.assertEqual(state,'corrected')
        self.assertLess(abs(corrected.astype('f')-a).mean(),abs(b.astype('f')-a).mean())
        np.testing.assert_array_equal(scan_rows(b,'off')[0],b)

    def test_review(self):
        with scratch() as folder:
            from pathlib import Path
            t=Path(folder)/'timeline.csv'
            r=Path(folder)/'review.csv'
            t.write_text('file,state,event,timestamp_s,event_x,event_y\na,REFERENCE,,0,,\nb,TRACKING,OPENING CANDIDATE,2,100,100\nc,TRACKING,POSSIBLE NEW CRACK,4,110,110\n')
            r.write_text('file,new_crack,x,y,radius\na,0,,,\nb,1,100,100,30\nc,1,100,100,30\n')
            self.assertEqual(score(t,r)['delay_s'],2.)
            r.write_text('file,new_crack\na,0\nb,?\nc,1\n')
            self.assertIsNone(score(t,r)['delay_frames'])
            r.write_text('file,new_crack\na,0\nb,0\nc,0\n')
            self.assertEqual(score(t,r)['false_alerts'],['c'])
