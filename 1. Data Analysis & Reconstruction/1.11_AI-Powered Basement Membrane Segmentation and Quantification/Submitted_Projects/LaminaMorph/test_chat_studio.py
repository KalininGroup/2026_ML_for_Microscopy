import unittest,numpy as np
from membrane.chat_studio import routes,analyze
from membrane.studio import overlay
class ChatTests(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(routes('Segment and plot histogram with P90 map'),['mask','hist','map'])
        self.assertIn('regions',routes('Compara cuadrantes'))
    def test_overlay(self):
        img=np.full((2,2),100,np.uint8)
        colors=np.zeros((2,2,3),np.uint8)
        colors[0,0,1]=255
        out=overlay(img,colors)
        self.assertEqual(out[1,1].tolist(),[100]*3)
        self.assertGreater(out[0,0,1],out[0,0,0])
    def test_regions(self):
        m=np.zeros((128,128),np.uint8)
        m[55:65,10:118]=1
        r=analyze(m,m,5)
        self.assertEqual(sum(row['samples'] for row in r['regions']),r['metrics']['edt_samples'])
