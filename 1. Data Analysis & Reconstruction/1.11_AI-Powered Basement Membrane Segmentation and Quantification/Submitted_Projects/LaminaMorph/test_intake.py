import unittest,io,h5py,numpy as np
from membrane.chat_studio import inspect_file,update,missing,prepare
from types import SimpleNamespace
def field(mask=False):
    b=io.BytesIO()
    with h5py.File(b,'w') as f:
        p='entry1/measurement/event1/image1/image_2d/real'
        f[p]=np.arange(512**2,dtype='uint8').reshape(512,512)
        if mask:
            m=np.zeros((512,512),dtype='uint8')
            if mask!='empty':m[200:215,50:400]=1
            f[p.replace('event1','event2')]=m
    return SimpleNamespace(name='sample.nxs',getvalue=b.getvalue)
class Intake(unittest.TestCase):
    def test_batch(self):
        a,b,c=[inspect_file(field(m)) for m in (False,True,'empty')]
        group=[a,b,c]
        update(group,'Predice en estas imágenes')
        self.assertEqual(missing(group),dict(mod=[1,2,3],scale=[1,2,3],action=[2]))
        update(group,'TEM 5,510343 nm/px para todas')
        self.assertEqual(missing(group),dict(action=[2]))
        update(group,'sí')
        self.assertEqual([x['action'] for x in group],['predict','validate','predict'])
    def test_individual(self):
        fs=[inspect_file(field()),inspect_file(field())]
        update(fs,'#1: TEM 5.51 nm/px')
        update(fs,'#2: SEM 7 nm/px')
        self.assertEqual([x['scale'] for x in fs],[5.51,7])
        self.assertFalse(missing(fs))
    def test_annotation(self):
        c=inspect_file(field(True))
        update([c],'Usa event2, TEM 5.51 nm/px')
        prepare(c)
        self.assertEqual(c['source'],'NeXus event2')
