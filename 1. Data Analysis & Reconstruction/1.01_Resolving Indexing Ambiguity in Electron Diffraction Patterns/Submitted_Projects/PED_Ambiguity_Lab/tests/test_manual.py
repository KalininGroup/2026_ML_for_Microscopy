import unittest,tempfile,csv,json
from pathlib import Path
import numpy as np
from PIL import Image
from pedambiguity.peaks import filtered,manual_peak
from pedambiguity.pipeline import run,validated
from pedambiguity.manual import editor,revise
ROOT=Path(__file__).resolve().parents[1]
class ManualReviewTests(unittest.TestCase):
    def test_raw_fit_and_rejection(self):
        y,x=np.indices((90,90));im=np.full((90,90),15.)+100*np.exp(-((x-30.36)**2+(y-28.62)**2)/2/1.2**2)
        im=np.random.default_rng(1).poisson(im);im,f,n=filtered(im)
        a,_=manual_peak(im,f,n,30,29,(45,45))
        self.assertIsNotNone(a);self.assertLess(abs(a["x"]-30.36),.4);self.assertLess(abs(a["y"]-28.62),.4)
        flat=np.ones((90,90))*15;im,f,n=filtered(flat)
        self.assertIsNone(manual_peak(im,f,n,30,29,(45,45))[0])
        self.assertIsNone(manual_peak(im,f,n,45,45,(45,45))[0])
    def test_manual_revision_keeps_baseline(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);f=root/"image.tiff";y,x=np.indices((192,192))
            im=np.full(x.shape,12.);cx,cy=96.35,95.68
            im+=500*np.exp(-((x-cx)**2+(y-cy)**2)/4)
            from pedambiguity.crystal import Crystal
            cr=Crystal(ROOT/"examples/demo.cif")
            h=np.array([(i,j,0) for i in range(-3,4) for j in range(-3,4) if i or j])
            q=h@cr.B.T/.006;targets=[]
            for i,(dx,dy,_) in enumerate(q):
                a,b=cx+dx,cy-dy
                if 8<a<184 and 8<b<184:
                    im+=(60+10*i)*np.exp(-((x-a)**2+(y-b)**2)/2/1.2**2);targets.append((a,b))
            Image.fromarray(np.random.default_rng(13).poisson(im).astype(np.uint16)).save(f)
            config=validated(dict(calibration=.006,mode="geometry",center_x=cx,center_y=cy,max_spots=12))
            rows=[];cif=ROOT/"examples/demo.cif";out=root/"output"
            run([f],cif,out,config,lambda p:rows.append(p["row"]))
            original=(out/"observed_spots.csv").read_bytes();baseframes=(out/"frames.csv").read_bytes()
            job=dict(rows=rows,files=[f],cif=cif,dir=root,config=config)
            state=editor(job,1);self.assertEqual(state["width"],192);self.assertEqual(len(state["spots"]),12)
            first=state["spots"][0];missing=next((a,b) for a,b in targets if all(np.hypot(a-r["x"],b-r["y"])>8 for r in state["spots"]))
            rev=revise(job,1,dict(excluded=[first["spot"]],clicks=[list(map(float,missing)),[first["x"],first["y"]],[cx,cy]]))
            self.assertEqual(len(rev["accepted"]),1,rev["rejected"])
            self.assertEqual(len(rev["rejected"]),2)
            self.assertEqual(rev["revised"]["detected"],12)
            self.assertEqual((out/"observed_spots.csv").read_bytes(),original)
            self.assertEqual((out/"frames.csv").read_bytes(),baseframes)
            self.assertEqual(editor(job,1)["latest"]["revision"],rev["revision"])
            saved=out/"manual"/"000001"/rev["revision"]
            self.assertTrue((saved/"audit.json").is_file())
            with (saved/"spots.csv").open(encoding="utf-8") as stream:
                recs=list(csv.DictReader(stream))
            self.assertEqual(sum(r["origin"]=="manual" for r in recs),1)
            self.assertNotIn(first["spot"],[int(r["spot"]) for r in recs])
            with self.assertRaises(ValueError):revise(job,1,dict(excluded=[99999],clicks=[]))
