"""Exercise the algorithm handoff without the released images or answer key."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from app import Viewer
from experiments import freeze, make_template


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / 'team'
        ids = ['one', 'two']
        (self.root / 'data.csv').write_text('image_id,image,label_A,label_B,label_C,label_D\n'
                                            + ''.join(f'{i},batch_01/raw,A,B,C,D\n' for i in ids))
        with (self.root / 'ranking.csv').open('w', newline='') as f:
            out = csv.writer(f)
            out.writerow('image_id batch bits rank label score peer edge shape contrast starter lamella_px defect_px'.split())
            for ident in ids:
                for k, slot in enumerate('ABCD'):
                    out.writerow([ident, 'batch_01', 8, k+1, slot, .75-k/4, .5,
                                  k/4, .25, .25, .5, 18, 2])
        (self.root / 'priority.csv').write_text(
            'image_id,gap,mean_disagreement,no_lamella_in_any\none,0.25,0.2,False\ntwo,0.25,0.1,False\n')
        self.base = Viewer(self.root, self.root)
        make_template(self.base.catalog, self.bundle)
        self.spec = self.bundle / 'methods.json'
        self.values = self.bundle / 'loss.csv'
        self.rows = [[i, s, value] for i, scores in [('two', [3, -2, -2, 5]), ('one', [5, 2, -3, 1])]
                     for s, value in zip('ABCD', scores)]
        self.config = {'schema': 1, 'base_run_id': self.base.catalog['run_id'], 'signals': [
            dict(id='loss', kind='method', name='Loss', direction='lower',
                 file='loss.csv', version='v1'),
            dict(id='width', kind='feature', name='Width', unit='px',
                 file='width.csv', version='v2')]}
        self.write_file(self.bundle / 'width.csv', [[i,s,ord(s)] for i,s,_ in reversed(self.rows)])

    def write_file(self, path, rows):
        with path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image_id','label','value'])
            writer.writerows(rows)

    def load(self):
        self.spec.write_text(json.dumps(self.config))
        self.write_file(self.values, self.rows)
        return Viewer(self.root, self.root, self.bundle)

    def test_builtins_and_handoff(self):
        self.assertEqual(set(self.base.runs), {'score','contrast','peer','edge','shape','starter'})
        with self.assertRaises(ValueError):
            Viewer(self.root, self.root, self.bundle)  # unfilled template
        app = self.load()
        self.assertEqual([case['id'] for case in app.runs['loss']], ['two','one'])
        tied, other = app.runs['loss']
        self.assertEqual([r['label'] for r in tied['rows'] if r['tied_first']], ['B','C'])
        self.assertEqual(other['gap'], 4)
        self.assertEqual(other['rows'][0]['method_score'], -3)
        self.assertEqual(other['rows'][0]['label'], 'C')
        self.assertEqual(other['rows'][0]['feature_width'], ord('C'))
        self.assertEqual(app.runs['score'][0]['rows'][0]['feature_width'], ord('A'))
        self.assertNotIn('width', app.runs)
        self.assertNotIn('loss.csv', json.dumps(app.catalog))
        self.assertEqual(app.catalog['run_id'], self.load().catalog['run_id'])
        self.rows[-1][2] = 17
        self.assertNotEqual(app.catalog['run_id'], self.load().catalog['run_id'])

    def test_bad_signal_files(self):
        good = self.rows
        for rows in [good[:-1],good + [good[0]], [['unknown','A',1]]+good[1:],
                     [['two','E',1]]+good[1:], [['two','A','nan']]+good[1:],
                     [['two','A','inf']]+good[1:]]:
            self.rows = rows
            with self.assertRaises(ValueError):
                self.load()

    def test_invalid_configuration(self):
        signal = self.config['signals'][0]
        for key, bad in [('id','score'),('id','width'),('direction','maybe'),
                         ('file','../key.csv'),('version','')]:
            old = signal[key]
            signal[key] = bad
            with self.assertRaises(ValueError):
                self.load()
            signal[key] = old
        self.config['base_run_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'base_run_id'):
            self.load()

    def test_priority_validation(self):
        self.config['signals'][0]['priority'] = 'queue.csv'
        q = self.bundle / 'queue.csv'
        header = 'image_id,gap,mean_disagreement,no_lamella_in_any\n'
        q.write_text(header+'two,0,.1,False\none,4,.2,False\n')
        self.load()
        for rows in ['one,4,.2,False\ntwo,0,.1,False\n','two,0,.1,False\none,3,.2,False\n']:
            q.write_text(header+rows)
            with self.assertRaisesRegex(ValueError,'queue'):
                self.load()

    def test_freeze(self):
        app = self.load()
        out = self.root / 'snapshot'
        freeze(app.catalog, out)
        info = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(info['run_id'], app.catalog['run_id'])
        self.assertIn('loss/ranking.csv', info['outputs'])
        with (out / 'loss/ranking.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]['method'], 'loss')
        self.assertEqual(float(rows[0]['method_score']), -2.)
        with self.assertRaises(FileExistsError):
            freeze(app.catalog, out)

    def test_optional_ranks_and_blind_columns(self):
        self.load()
        def write(positions, column='rank'):
            with self.values.open('w', newline='') as stream:
                out = csv.writer(stream)
                out.writerow(['image_id', 'label', 'value', column])
                for row, rank in zip(self.rows, positions):
                    out.writerow([*row, rank])
            return Viewer(self.root, self.root, self.bundle)

        positions = [3, 2, 1, 4, 4, 3, 1, 2]
        first = write(positions).runs['loss'][0]
        self.assertEqual([r['label'] for r in first['rows'] if r['tied_first']], ['C', 'B'])
        with self.assertRaisesRegex(ValueError, 'rank'):
            write([1, 2, 3, 4, 4, 3, 1, 2])
        with self.assertRaisesRegex(ValueError, 'image_id'):
            write(positions, 'origin')

    def test_batch_must_match_manifest(self):
        path = self.root / 'data.csv'
        path.write_text(path.read_text().replace('batch_01', 'batch_02'))
        with self.assertRaisesRegex(ValueError, 'batch'):
            Viewer(self.root, self.root)

    def test_negative_gap_cannot_pass_tolerance(self):
        self.config['signals'][0]['priority'] = 'queue.csv'
        (self.bundle / 'queue.csv').write_text(
            'image_id,gap,mean_disagreement,no_lamella_in_any\ntwo,-1e-12,.1,False\none,4,.2,False\n')
        with self.assertRaisesRegex(ValueError, 'queue'):
            self.load()

    def test_roundoff_in_the_eleven_dataset3_cases(self):
        from math import nextafter
        from viewer_data import ranked_case
        # The first two scores are one floating-point step apart, except for image 71.
        cases = {
            'score': [(53, .75), (102, .6458333333333334), (21, .7291666666666666),
                      (6, .6458333333333334), (75, .6458333333333334)],
            'contrast': [(167, .3244047619047619), (64, .29411764705882354),
                         (119, .3076923076923077), (100, .5), (79, .22564102564102567),
                         (71, .24874371859296487)]}
        for method, examples in cases.items():
            for num, best in examples:
                second = nextafter(best, 0)
                if num == 71:
                    second = nextafter(nextafter(second, 0), 0)
                scores = [best, second, second if num == 71 else .1, 0.]
                rows = [dict(label=s, lamella_px=10, **{method:v}) for s,v in zip('ABCD', scores)]
                case = ranked_case(f'img_{num:04}', rows, method, .1)
                self.assertEqual(case['gap'], best-second)
                self.assertEqual(sum(r['tied_first'] for r in case['rows']), 3 if num==71 else 2)

    def test_tolerance_is_absolute_and_only_applies_at_the_top(self):
        from viewer_data import ranked_case
        for method in ('contrast','score','peer','method_score'):
            values = [0., -1e-12, -1.1e-12, -.1]
            rows = [dict(lamella_px=10, **{method:v}) for v in values]
            case = ranked_case('a', rows, method, .02)
            self.assertEqual([r['tied_first'] for r in case['rows']],
                             [True, True, False, False] if method in ('score','contrast')
                             else [False]*4)

    def test_handoff_accepts_only_auxiliary_roundoff(self):
        from ranking_handoff import check_row

        # Largest observed edge drift and a starter discrepancy from run01.
        expected = dict(edge=.46181109805773723, starter=.8020246491313077)
        check_row(dict(edge='0.461811098057737', starter='0.8020246491313074'),
                  expected, 'run01')
        for key in ('edge', 'starter'):
            for sign in (-1, 1):
                value = .75
                check_row({key: str(value + sign * 4 * math.ulp(value))}, {key: value}, key)
                for bad in (value + sign * 5 * math.ulp(value), float('inf'), float('nan')):
                    with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                        check_row({key: str(bad)}, {key: value}, key)

    def test_handoff_rejects_even_one_step_of_drift_elsewhere(self):
        from ranking_handoff import check_row

        for key in ('method_score', 'score', 'contrast', 'gap', 'mean_disagreement',
                    'peer', 'shape', 'coverage', 'continuity'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_row({key: str(math.nextafter(.5, 1.))}, {key: .5}, 'strict')

    def test_team_handoff_is_verified_and_never_duplicates_methods(self):
        def write_csv(path, rows):
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        from ranking_handoff import METHODS, check_folder

        # Complete the small base fixture with the remaining quality.py features.
        base = self.root/'ranking.csv'
        with base.open() as stream:
            records = [dict(r, coverage=.5, continuity=1., components=1) for r in csv.DictReader(stream)]
        write_csv(base, records)
        viewer = Viewer(self.root, self.root)
        dirs, sample, priorities = [], [], []
        for method, key in METHODS.items():
            folder = self.root/method
            folder.mkdir()
            dirs.append(folder)
            ranking, queue = [], []
            for case in viewer.runs[key]:
                for r in case['rows']:
                    row = dict(r, image_id=case['id'], method=method)
                    row.pop('tie_atol')
                    ranking.append(row)
                first = case['rows'][0]
                queue.append(dict(image_id=case['id'], method=method, gap=case['gap'],
                                  mean_disagreement=case['mean'], no_lamella_in_any=False,
                                  top_label=first['label'], tied_first=first['tied_first']))
            sample.extend(ranking[:4])
            priorities.append(queue[0])
            # Both handoffs may carry harmless rounding from another platform.
            for field in ('edge', 'starter'):
                ranking[0][field] = math.nextafter(ranking[0][field], 1.)
            write_csv(folder/'ranking.csv', list(reversed(ranking)))
            write_csv(folder/'priority.csv', queue)
        checked = Viewer(self.root, self.root, ranking_runs=dirs)
        self.assertEqual(checked.runs, viewer.runs)
        self.assertEqual(len(checked.runs), 6)
        meta = checked.catalog['experiment']
        self.assertIn('handoff/combined/ranking.csv', meta['inputs'])
        self.assertEqual(meta['candidate_groups']['any_class3']['ties'], 2)
        self.assertEqual(meta['candidate_groups']['no_class3']['cases'], 0)
        with self.assertRaises(ValueError):
            Viewer(self.root, self.root, ranking_runs=dirs[::-1])
        write_csv(dirs[1]/'priority.csv', list(reversed(queue)))
        with self.assertRaisesRegex(ValueError, 'priority'):
            Viewer(self.root, self.root, ranking_runs=dirs)

        folder = self.root/'sample'
        folder.mkdir()
        write_csv(folder/'priority.csv', priorities)
        write_csv(folder/'ranking.csv', sample)
        self.assertEqual(check_folder(viewer.runs, folder), 1)
        for broken in (sample[:-1], sample+[sample[0]],
                       [dict(sample[0], method_score='nan'), *sample[1:]],
                       [dict(sample[0], defect_px=1), dict(sample[1], defect_px=3), *sample[2:]],
                       [dict(sample[0], tied_first=True), *sample[1:]]):
            write_csv(folder/'ranking.csv', broken)
            with self.assertRaises(ValueError):
                check_folder(viewer.runs, folder)
