import unittest
from xml.etree import ElementTree
if __package__:
    from .diagnose import grids, diagnose, placements, translated_ceiling, svg
else:
    from diagnose import grids, diagnose, placements, translated_ceiling, svg


class AuditTests(unittest.TestCase):
    def test_formula(self):
        for h in (3,4,5):
            out=diagnose(placements('translated',2*h+1))
            self.assertAlmostEqual(out['blind_stop'],float(translated_ceiling(h-1)))
            self.assertEqual(out['verdict'],'FAIL')

    def test_center(self):
        spec=dict(lower=[-4,-6,-2],upper=[4,6,2],step=[2,3,.5],target=[0]*3)
        out=diagnose(grids([spec]))
        self.assertEqual((out['centered_mass'],out['blind_stop'],out['unique_target_mass']),(1,1,1))
        ElementTree.fromstring(svg(out))
        with self.assertRaises(ValueError):list(grids([dict(spec,target=[1,0,0])]))

    def test_one_request_forces_initial_stop(self):
        spec=dict(lower=[0,0,0],upper=[1,0,0],step=[1,1,1],target=[1,0,0],starts=[[[0,0,0],1]])
        out=diagnose(grids([spec]),budget=1)
        for k in ('best_constant_guess','blind_stop','blind_visit'):
            self.assertEqual(out[k],0)
        self.assertEqual(out['unique_target_mass'],1)

    def test_arbitrary_start_probabilities(self):
        s=dict(lower=[0,0,0],upper=[1,0,0],target=[0,0,0],step=[1,1,1],
               starts=[[[0,0,0],3],[[1,0,0],1]])
        cases=[s,dict(s,target=[1,0,0],mass=3)]
        self.assertEqual(diagnose(grids(cases),budget=1)['blind_stop'],.375)
        self.assertEqual(diagnose(grids(cases),budget=2)['blind_stop'],.75)
        self.assertEqual(diagnose(placements('balanced',4))['verdict'],'PASS')

    def test_visible_step_leak(self):
        from itertools import product
        specs=[dict(lower=[0]*3,upper=[3*s]*3,step=[s]*3,target=[s*j for j in p])
               for s,p in enumerate(product(range(4),repeat=3),1)]
        hidden=diagnose(grids(specs,reveal_step=False))
        visible=diagnose(grids(specs))
        self.assertAlmostEqual(hidden['blind_stop'],1/64)
        self.assertEqual(visible['blind_stop'],1)
        self.assertEqual(visible['verdict'],'FAIL')
        self.assertAlmostEqual(diagnose(grids(specs),budget=1)['blind_stop'],1/64)
