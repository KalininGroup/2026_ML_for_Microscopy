import unittest,io,h5py,numpy as np
from membrane.annotation import read_field,write_copy,MASK
from membrane.studio import compare
def sample():
    b=io.BytesIO()
    with h5py.File(b,'w') as f:
        f[MASK.replace('event2','event1')]=np.arange(512*512,dtype=np.uint8).reshape(512,512)
        f.attrs['keep']=42
    return b.getvalue()
class StudioTests(unittest.TestCase):
    def test_roundtrip(self):
        blob=sample()
        x,m,exists=read_field(blob)
        self.assertFalse(exists)
        m[15:30]=1
        new=write_copy(blob,m)
        self.assertTrue(read_field(new)[2])
        m[19]=0
        out=write_copy(new,m)
        np.testing.assert_array_equal(read_field(out)[1],m)
        with h5py.File(io.BytesIO(out),'r') as f:self.assertEqual(f.attrs['keep'],42)
    def test_compare(self):
        p=np.array([[1,1,0]])
        s,c=compare(p,p[:,::-1])
        self.assertEqual(s['Dice'],.5)
        self.assertEqual(s['IoU'],1/3)
        self.assertIsNone(compare(p*0,p*0)[0]['Dice'])
