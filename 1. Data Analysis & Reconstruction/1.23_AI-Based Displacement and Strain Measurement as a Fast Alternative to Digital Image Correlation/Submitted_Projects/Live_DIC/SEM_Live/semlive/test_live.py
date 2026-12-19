from pathlib import Path
from threading import Event,Thread
from uuid import uuid4
from contextlib import contextmanager
import shutil
import unittest
import numpy as np
from PIL import Image
from pipeline import cpu
from .analysis import Events,Monitor,Uncertain
from .stream import Watch,run
from .demo import frames
from .display import LAYERS,overlay
from .__main__ import options


@contextmanager
def scratch():
    base=Path(__file__).resolve().parents[1]/'tmp'
    folder=base/('sem_test_'+uuid4().hex)
    folder.mkdir(parents=True)
    try:
        yield str(folder)
    finally:
        if folder.resolve().parent==base.resolve() and folder.name.startswith('sem_test_'):
            shutil.rmtree(folder)


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpu(4)
        cls.seq=list(frames())

    def test_arrival(self):
        # Exercise the actual polling loop, including a partially written TIFF.
        with scratch() as tmp:
            d=Path(tmp)
            out=d/'sessions'
            (d/'data.csv').write_text('file,timestamp_s,force_N,crosshead_mm\nframe2.tif,10,170,.4\n')
            opts=options([tmp,'--headless','--settle','.08','--output',str(out),'--csv',str(d/'data.csv'),
                          '--plane-strain','--pixel-um','.04'])
            ready,ref,end=Event(),Event(),Event()
            seen=[]
            def notify(info,f,a,b):
                seen.append(info)
                if info['state']=='WAITING':
                    ready.set()
                if info['state']=='REFERENCE':
                    ref.set()
                if info.get('file')=='frame2.tif':
                    end.set()
            t=Thread(target=run,args=(opts,notify,end),daemon=True)
            t.start()
            try:
                self.assertTrue(ready.wait(8))
                a,b=[z.astype('u2')*200 for _,z in self.seq[:2]]
                Image.fromarray(a).save(d/'frame1.tif')
                self.assertTrue(ref.wait(10))
                path=d/'frame2.tif'
                path.write_bytes(b'II*')
                self.assertFalse(end.wait(.25))
                Image.fromarray(b).save(path)
                self.assertTrue(end.wait(10))
            finally:
                end.set()
                t.join(10)
            self.assertEqual([z['state'] for z in seen],['WAITING','REFERENCE','TRACKING'])
            self.assertEqual(seen[-1]['force_N'],170)
            with np.load(seen[-1]['folder']/seen[-1]['archive']) as z:
                np.testing.assert_allclose(z['translation_px'],[7,-5],atol=.04)
                np.testing.assert_allclose(z['uv_um'],z['uv']*.04,equal_nan=True)
                self.assertIn('eq_plane_strain',z.files)
                self.assertFalse(z['aligned_support'][:5].any())

    def test_order_and_bad_frame(self):
        with scratch() as tmp:
            d=Path(tmp)
            for name in ['scan10.bmp','scan2.bmp','scan1.bmp','other.bmp']:
                Image.fromarray(self.seq[0][1]).save(d/name)
            (d/'scan4.bmp').write_bytes(b'bad')
            w=Watch(options([tmp,'--pattern','scan*','--settle','.1']))
            self.assertIsNone(w.poll(0))
            self.assertEqual(w.poll(.2)[0].name,'scan1.bmp')
            self.assertEqual(w.poll(.2)[0].name,'scan2.bmp')
            self.assertIsNone(w.poll(.2))
            self.assertTrue(w.poll(3)[3])
            self.assertEqual(w.poll(3)[0].name,'scan10.bmp')
            self.assertIsNone(w.poll(4))

    def test_opt_in_and_autoscale(self):
        from .display import auto_limits,graph_range,panel
        m=Monitor(self.seq[0][1])
        info,f,cur=m.analyze(self.seq[1][1],'frame')
        self.assertIsNone(m.feature)
        self.assertNotIn('feature_xyr',f)
        self.assertNotIn('feature_raw',info)
        self.assertEqual(panel(info,f,m.ref,cur,[info]).height,803)
        for mode in range(len(LAYERS)):
            lo,hi=auto_limits(f,mode,.04,8)
            self.assertTrue(np.isfinite([lo,hi]).all() and lo<hi)
        sample=dict(max_shear=np.array([[np.nan,1.05338]]))
        self.assertEqual(auto_limits(sample,0,.04,8),(0.,1.05338))
        sample['max_shear'][:]=np.nan
        self.assertEqual(auto_limits(sample,0,.04,8),(0,.04))
        hist=[dict(feature_raw=1.05338,step_conf=.91),dict(feature_shear='',step_conf=.8)]
        keys=('feature_raw','feature_shear')
        self.assertGreater(graph_range(hist,keys,(0,.04),True)[1],1.05338)
        self.assertEqual(graph_range(hist,keys,(0,.04),False),(0,.04))
        low,high=graph_range(hist,('step_conf',),(0,1),True)
        self.assertTrue(0<low<.8<.91<high<1)

    def test_focus_and_onset(self):
        model=Monitor(self.seq[0][1],feature=(256,256,80))
        results=[]
        for k,b in self.seq[1:]:
            info,f,cur=model.analyze(b,k)
            results.append(info)
            self.assertFalse(np.any(f['reliable']&f['warning_gauge']))
            if info['state']=='CHECK FOCUS':
                self.assertFalse(f['reliable'].any())
        self.assertEqual(results[2]['event'],'INDETERMINATE')
        self.assertEqual(results[3]['event'],'NO OPENING DETECTED')
        self.assertGreater(results[3]['hot_shear'],.02)
        self.assertGreater(results[3]['feature_shear'],.02)
        self.assertEqual(results[2]['feature_shear'],'')
        self.assertGreater(results[5]['feature_jump'],.8)
        self.assertEqual(results[4]['event'],'OPENING CANDIDATE')
        self.assertEqual(results[5]['event'],'POSSIBLE NEW CRACK')
        self.assertEqual(results[6]['onset'],self.seq[5][0])
        for i in range(len(LAYERS)):
            self.assertEqual(overlay(model.ref,f,i,.04,8).shape,(512,512,3))
        with self.assertRaises(Uncertain):
            model.analyze(np.zeros_like(cur),'blank')
        with self.assertRaises(Uncertain):
            model.analyze(cur[:-1],'size')

    def test_baseline_and_gap(self):
        a=np.full((256,256),144,'u1')
        a[98:103,40:200]=0
        events=Events(a)
        flag=np.zeros((26,26),'u1')
        flag[10,6:16]=1
        f=dict(flags=flag,valid=flag>=0)
        for i in range(2):
            self.assertIn('BASELINE',events.update(f,str(i),False)['event'])
        flag[19,6:13]=1
        self.assertEqual(events.update(f,'new',False)['event'],'OPENING CANDIDATE')
        self.assertEqual(events.update(f,'blur',True)['event'],'INDETERMINATE')
        self.assertEqual(events.update(f,'back',False)['event'],'OPENING CANDIDATE')

    def test_roi_and_follow(self):
        a=np.tile(self.seq[0][1],(2,2))
        mask=np.ones_like(a)
        mask[210:280,210:280]=0
        m=Monitor(a,(120,120,320,320),mask,search=45)
        for x in (28,56,84):
            d,f,_=m.analyze(np.roll(a,x,axis=1),str(x))
            self.assertEqual(d['dx'],x)
            self.assertFalse(f['valid'][12,12])
            self.assertTrue(np.isnan(f['strain'][12,12]).all())
