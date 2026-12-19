import unittest
from io import BytesIO
import numpy as np
from PIL import Image
from pedambiguity.visual import DEFAULT_VIEW,validate_view,enhanced_pixels,view_png
from pedambiguity.pipeline import clean_image
from pedambiguity.peaks import filtered,manual_peak

class ViewTests(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((128,160));self.im=25.+.15*x+150*np.exp(-((x-72)**2+(y-64)**2)/120)+15*np.exp(-((x-118.35)**2+(y-90.65)**2)/2.5)
        self.im=np.random.default_rng(4).poisson(self.im).astype(float)
    def test_default_matches_clean_preview(self):
        np.testing.assert_array_equal(enhanced_pixels(self.im),np.asarray(clean_image(self.im))[:,:,0])
    def test_display_is_non_destructive(self):
        data=self.im.copy()
        for denoise in ("none","gaussian","median"):
            for scale in ("linear","log","asinh"):
                img=enhanced_pixels(self.im,dict(denoise=denoise,scale=scale,background=12,gamma=.7))
                self.assertEqual(img.shape,self.im.shape);self.assertEqual(img.dtype,np.uint8)
                self.assertFalse(np.array_equal(img,enhanced_pixels(self.im)))
        np.testing.assert_array_equal(self.im,data)
        # Original measured peak fitting sees the same values after viewer filtering.
        a,f,n=filtered(self.im);original=manual_peak(a,f,n,118,91,(72,64))
        view_png(self.im,dict(denoise="median",scale="asinh",background=32,gamma=.3))
        a,f,n=filtered(self.im);self.assertEqual(original,manual_peak(a,f,n,118,91,(72,64)))
    def test_png_and_constant(self):
        im=Image.open(BytesIO(view_png(self.im,dict(high=97,gamma=.45))))
        self.assertEqual(im.size,(160,128));self.assertEqual(im.mode,"L")
        self.assertTrue(np.all(enhanced_pixels(np.ones((40,60)))==0))
    def test_invalid_controls(self):
        for bad in ({"low":93},{"high":89},{"gamma":0},{"background":2},{"sigma":float("inf")},{"denoise":"fake"},{"foo":1}):
            with self.assertRaises(ValueError):validate_view(bad)
