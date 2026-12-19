import unittest,tempfile,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from pedambiguity.io import patterns
from pedambiguity.crystal import Crystal,T
from pedambiguity.peaks import detect
from pedambiguity.index import wavelength
from pedambiguity.ambiguity import score,dynamic
from pedambiguity.pipeline import run,validated
ROOT=Path(__file__).resolve().parents[1]
class PrototypeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.cr=Crystal(ROOT/"examples/demo.cif")
    def tearDown(self):self.tmp.cleanup()
    def image(self):
        x,y=np.meshgrid(np.arange(192),np.arange(192));CX,CY=96.35,95.68;im=np.full(x.shape,12.)
        im+=600*np.exp(-.5*((x-CX)**2+(y-CY)**2)/1.4**2)
        h=np.array([(a,b,0) for a in range(-4,5) for b in range(-3,4) if a or b])
        from scipy.spatial.transform import Rotation
        rot=Rotation.from_euler("z",17,degrees=True).as_matrix()
        q=h@self.cr.B.T@rot.T/.006
        for dx,dy,_ in q:
            if 7<CX+dx<185 and 7<CY-dy<185:im+=130*np.exp(-.5*((x-CX-dx)**2+(y-CY+dy)**2)/1.2**2)
        return np.random.default_rng(8).poisson(im).astype(np.uint16)
    def test_metric(self):
        np.testing.assert_allclose(self.cr.D.T@self.cr.B,np.eye(3),atol=1e-10)
        np.testing.assert_array_equal(T@T,np.eye(3))
        self.assertAlmostEqual(wavelength(200),.02507934,places=7)
    def test_tiff_zip_and_subpixel(self):
        a=self.image();p=self.p/"frame.TIFF";Image.fromarray(a).save(p)
        z=self.p/"patterns.zip"
        with zipfile.ZipFile(z,"w") as f:f.write(p,"nested/frame.TIFF")
        np.testing.assert_array_equal(list(patterns([p]))[0][1],a)
        np.testing.assert_array_equal(list(patterns([z]))[0][1],a)
        _,pk=detect(a,(96.35,95.68));self.assertGreater(len(pk),20)
        self.assertTrue(any(abs(v["x"]-round(v["x"]))>.05 for v in pk))
    def test_blo_roundtrip(self):
        try:from rsciio.blockfile import file_writer
        except ImportError:self.skipTest("Install BLO extra")
        a=np.clip(self.image(),0,255).astype(np.uint8);data=np.stack([a,a]).reshape(1,2,*a.shape)
        axes=[dict(name=n,size=s,scale=1.,offset=0.,units=u,navigate=i<2,index_in_array=i) for i,(n,s,u) in enumerate(zip(["y","x","dy","dx"],data.shape,["nm","nm","cm","cm"]))]
        p=self.p/"fixture.blo";file_writer(str(p),dict(data=data,axes=axes,metadata={},original_metadata={},attributes={"_lazy":False}),navigator=None,show_progressbar=False)
        frames=list(patterns([p]));self.assertEqual(len(frames),2);np.testing.assert_array_equal(frames[0][1],a);np.testing.assert_array_equal(frames[1][1],a)
    def test_no_information_null(self):
        h=np.array([(i,j,0) for i in range(1,5) for j in range(1,4)])
        a=np.linspace(2,15,len(h));P=np.stack([a,a])[:,None,:]
        self.assertNotIn(score(self.cr,h,a,P)["verdict"],["A","B"])
    def test_dynamic_finite(self):
        h=np.array([[1,0,0],[0,1,0],[1,1,0]])
        p=dynamic(self.cr,h,np.eye(3),wavelength(200),200,1.,cap=24,azimuth=8)
        self.assertEqual(p.shape,(65,3));self.assertTrue(np.isfinite(p).all());self.assertTrue((p>=0).all())
    def test_end_to_end(self):
        p=self.p/"frame.tiff";Image.fromarray(self.image()).save(p)
        summary=run([p],ROOT/"examples/demo.cif",self.p/"output",dict(calibration=.006,voltage_kv=200,precession_deg=1,mode="geometry",center_x=96.35,center_y=95.68))
        self.assertEqual(summary["processed"],1);self.assertEqual(summary["candidate_indexed"],1);self.assertEqual(summary["errors"],0);self.assertEqual(summary["certified"],0)
        self.assertTrue((self.p/"output"/"previews/000001.png").exists())
    def test_invalid_settings(self):
        with self.assertRaises(ValueError):validated({"calibration":0})
        with self.assertRaises(ValueError):validated({"center_x":5})
if __name__=="__main__":unittest.main()
