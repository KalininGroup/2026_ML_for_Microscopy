import unittest,json
from twin_repair import ROOT,KNOBS,modify,grade,trial,improves
from check_kernel import check
from build_full import adapt
class FullTests(unittest.TestCase):
    def test_replay(self):
        for t in KNOBS:
            if t=='tem_autofocus':continue
            for d in sorted((ROOT/t).iterdir()):
                if not d.is_dir():continue
                src=(d/'proposal.txt').read_text()
                if (d/'failure.txt').exists():
                    with self.assertRaises(ValueError):check(t,src)
                else:
                    code,n=check(t,src)
                    self.assertEqual(n,json.loads((d/'checks.json').read_text())['passed'])
                    self.assertEqual(adapt(t,code),(ROOT/'merged'/(t+'.py')).read_text())
    def test_bounds(self):
        for t,knobs in KNOBS.items():
            src=(ROOT/'merged'/(t+'.py')).read_text()
            self.assertNotEqual(src,modify(src,t,[lo for _,_,lo,_ in knobs]))
            for invalid in (float('nan'),1e10,True,'import os'):
                with self.assertRaises(ValueError):modify(src,t,[invalid]*len(knobs))
    def test_exception(self):
        self.assertEqual(grade({'runs':[{'ok':True,'error':'bad'}],'score':1})[0],0)
    def test_holdout(self):
        for seed in (0,60,201,1001):
            with self.assertRaises(ValueError):trial(None,None,seed,2,[])

    def test_promotion(self):
        def run(passes,score):
            return {'tasks':{i:{'runs':[{'ok':v,'error':None}],'score':score} for i,v in enumerate(passes)}}
        original=run([True,False],.7)
        self.assertFalse(improves(original,run([True,False],.9)))
        self.assertFalse(improves(original,run([False,True],.9)))
        self.assertTrue(improves(original,run([True,True],.6)))
