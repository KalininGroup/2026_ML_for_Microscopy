"""Run with python -B -m unittest inside auditor."""
import csv
from pathlib import Path
from statistics import mean
import unittest

if __package__:
    from .geometry import audit, placements, ZERO
else:
    from geometry import audit, placements, ZERO


class GeometryTests(unittest.TestCase):
    def test_independent_start_and_target(self):
        for width in (4, 5):
            n = width**3
            a = audit(placements('balanced', width), 25)
            self.assertEqual(a['observations'], n)
            self.assertEqual(a['cases'], n**2)
            self.assertAlmostEqual(a['blind_stop'], 1/n)
            self.assertAlmostEqual(a['blind_visit'], 25/n)

    def test_one_wall(self):
        for width in (7, 9, 11):
            a = audit(placements('wall', width))
            self.assertEqual(a['support_mass'], {2: 1.0})
            self.assertEqual(a['blind_stop'], 0.5)
            self.assertEqual(a['blind_visit'], 1.0)

    def test_prior_is_weighted_and_start_costs_one(self):
        one = (0, 0, 1)
        cases = [(ZERO, one, one, '1/2'), (ZERO, one, one, '1/4'),
                 (ZERO, one, ZERO, '1/4')]
        self.assertEqual(audit(cases, 1)['blind_stop'], .25)
        self.assertEqual(audit(cases, 1)['blind_visit'], .25)
        self.assertEqual(audit(cases, 2)['blind_stop'], .75)
        self.assertEqual(audit(cases, 2)['blind_visit'], 1.)
        self.assertEqual(audit(cases[:1], 1)['blind_visit'], 0.)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            audit([])
        for target, mass, budget in [((1, 0, 0), 1, 1), (ZERO, 0, 1),
                                     (ZERO, 1, 0), ((.1, 0, 0), 1, 1)]:
            with self.assertRaises(ValueError):
                audit([(ZERO, ZERO, target, mass)], budget)

    def test_against_archived_80_geometry_counts(self):
        repo = Path(__file__).resolve().parents[1]
        with (repo/'control-study/volumes.csv').open(encoding='utf-8-sig', newline='') as f:
            vols = {r['volume_id']: r for r in csv.DictReader(f)}
        path = repo/'diagnostics/Window 325/results/candidate_audit.csv'
        with path.open(encoding='utf-8-sig', newline='') as f:
            records = list(csv.DictReader(f))
        self.assertEqual({(r['v'], r['kind']) for r in records},
                         {(v, k) for v in vols for k in ('translated','wall')})
        self.assertEqual(len(records), 80)
        lookup = {(k,w): audit(placements(k,w))
                  for w in (7,9,11) for k in ('wall','translated')}
        dates = {}
        for r in records:
            v = vols[r['v']]
            a = lookup[r['kind'], int(v['grid_size'])]
            self.assertEqual(int(r['n']), a['cases'])
            self.assertAlmostEqual(int(r['blind_hits'])/int(r['n']), a['blind_stop'])
            if r['kind']=='translated':
                dates.setdefault(v['acquired_date'],[]).append(a['blind_stop'])
        self.assertAlmostEqual(mean(mean(rates) for rates in dates.values()),.20860589244378307)


if __name__ == '__main__':
    unittest.main()
