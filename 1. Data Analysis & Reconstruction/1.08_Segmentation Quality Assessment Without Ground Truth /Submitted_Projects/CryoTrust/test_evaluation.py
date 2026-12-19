"""Offline-only regression cases. Synthetic examples and published source aggregates."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import evaluate
from app import Viewer
from experiments import freeze


class SourceResultsTests(unittest.TestCase):
    def test_pinned_selector_and_verified_baseline(self):
        import evaluation_report as report
        meta = dict(cases=169, candidates=676, pixels_sha256=report.BASELINE_PIXELS)
        result = report.source_benchmark(meta, report.BASELINE_REFERENCE)
        self.assertEqual(result['revision'], 'd371c7383ceb2413d28bbc74fb20a463df89bcc5')
        for fold, expected in [('20', (156, 128, 582)), ('10', (156, 131, 587))]:
            row = result['folds'][fold]
            self.assertEqual((row['proofread'], row['exact'], row['correct']), expected)
        self.assertEqual(result['folds']['20']['matrix'][3][0], 8)
        self.assertEqual(result['folds']['20']['matrix'][0][3], 3)
        self.assertEqual(result['folds']['20']['top2'], 169)
        self.assertEqual(result['folds']['10']['top2'], 168)
        self.assertEqual(result['quality']['best'], 108)
        self.assertEqual(result['quality']['within_one_point'], 161)
        self.assertIsNone(report.source_benchmark(meta, 'other-reference'))
        for change in (dict(cases=3), dict(candidates=4), dict(pixels_sha256='wrong')):
            self.assertIsNone(report.source_benchmark(meta | change, report.BASELINE_REFERENCE))

    def test_inconsistent_supervised_summaries_are_rejected(self):
        import evaluation_report as report
        for key, field, value in [('20', 'ranks', [155, 14, 0, 0]),
                                  ('10', 'ranks', [156, 13, 1, 0]),
                                  ('10', 'quality', {'within_one_point': 107}),
                                  ('10', 'quality', {'oracle_iou': .94})]:
            saved = json.loads((report.ROOT / 'source_benchmark.json').read_text())
            if field == 'quality':
                saved[key][field].update(value)
            else:
                saved[key][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                report.selector_summary(saved, 169)

    def test_refuses_modified_selector(self):
        import evaluation_report as report
        from unittest.mock import patch
        meta = dict(cases=169, candidates=676, pixels_sha256=report.BASELINE_PIXELS)
        with patch.object(report, 'BENCHMARK_SHA256', 'wrong'), self.assertRaisesRegex(ValueError, 'pinned'):
            report.source_benchmark(meta, report.BASELINE_REFERENCE)

    def test_exact_frames_require_consistent_error_counts(self):
        from evaluation_report import source_summary
        # A correct human choice can coexist with a swap between M1 and M2.
        matrix = [[2,0,0,0], [0,1,1,0], [0,1,1,0], [0,0,0,2]]
        result = source_summary(matrix, [1,0,1,0,0], 2)
        self.assertEqual((result['proofread'], result['exact'], result['correct']), (2,1,6))
        for errors in ([2,0,0,0,0], [0,2,0,0,0], [1,0,1], [1,0,-1,2,0]):
            with self.assertRaises(ValueError):
                source_summary(matrix, errors, 2)
        matrix[1] = [1,1,0,0]
        with self.assertRaises(ValueError):
            source_summary(matrix, [1,0,1,0,0], 2)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ranking = self.root / 'ranking.csv'
        self.key = self.root / 'answers.csv'
        self.key.write_text('image_id,A,B,C,D\nimg_0014,x,proofread,y,z\n')
        self.ranking.write_text(
            'image_id,label,score,method,method_score,direction,rank\n'
            'img_0014,D,.70833,contrast,.28348,higher,2\n'
            'img_0014,A,.3,contrast,.10,higher,4\n'
            'img_0014,B,.50,contrast,.29082,higher,1\n'
            'img_0014,C,.4,contrast,.22,higher,3\n')

    def test_uses_selected_score_instead_of_combined(self):
        self.assertEqual(evaluate.evaluate(self.ranking, self.key), (1, 0, 1))

    def test_invalid_ranking_rejected(self):
        good = self.ranking.read_text()
        for old, new in [('method_score', 'wrong'), ('higher,1', 'lower,1'),
                         ('.29082', 'nan'), ('higher,1', 'higher,3'),
                         ('D,.70833', 'B,.70833'), ('contrast,.22', 'other,.22')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.ranking.write_text(good.replace(old, new))
                evaluate.evaluate(self.ranking, self.key)

    def test_one_unique_proofread_per_key_row(self):
        for rows in ['img_0014,x,x,x,x', 'img_0014,x,proofread,x,proofread',
                     'img_0014,x,proofread,x,x\nimg_0014,x,proofread,x,x']:
            self.key.write_text('image_id,A,B,C,D\n'+rows+'\n')
            with self.assertRaises(ValueError):
                evaluate.evaluate(self.ranking, self.key)

    def snapshot(self):
        ids = ['example1', 'example2', 'example3']
        (self.root / 'data.csv').write_text('image_id,image,label_A,label_B,label_C,label_D\n' +
                ''.join(f'{i},raw,A,B,C,D\n' for i in ids))
        self.key.write_text('image_id,A,B,C,D\n'+''.join(f'{i},x,proofread,y,z\n' for i in ids))
        with self.ranking.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow('image_id batch bits rank label score peer contrast lamella_px defect_px'.split())
            for i in ids:
                for rank, label in enumerate('ABCD', 1):
                    w.writerow([i, 'batch_01', 8 if i == ids[0] else 16, rank, label,
                                1-rank/4, .4, rank/5, 5, 0])
        (self.root/'priority.csv').write_text('image_id,gap,mean_disagreement,no_lamella_in_any\n' +
                ''.join(f'{i},0.25,0.1,False\n' for i in ids))
        run = Viewer(self.root, self.root)
        team = self.root/'team'
        team.mkdir()
        (team/'methods.json').write_text(json.dumps(dict(schema=1, base_run_id=run.catalog['run_id'],
            signals=[dict(id='loss', kind='method', direction='lower', version='one',
                          file='loss.csv', name='Test loss') ])))
        with (team/'loss.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id','label','value'])
            for i, scores in zip(ids, [[1,-2,2,3], [1,1,3,4], [1,4,2,3]]):
                for s, value in zip('ABCD', scores):
                    w.writerow([i, s, value])
        snapshot = self.root/'frozen'
        freeze(Viewer(self.root, self.root, team).catalog, snapshot)
        return snapshot

    def test_report_handles_negative_scores_ties_and_review_budget(self):
        from evaluation_report import build
        frozen = self.snapshot()
        self.assertEqual(evaluate.evaluate(frozen/'loss/ranking.csv', self.key), (1,1,3))
        out = self.root/'report'
        build(frozen, self.key, out, .2)
        with (out/'metrics.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['method']=='loss']
        top = next(r for r in rows if r['group']=='all')
        self.assertEqual([int(top[k]) for k in ('n','hits','ties','top2','reviewed','flagged')], [3,1,1,2,1,1])
        self.assertAlmostEqual(float(top['mrr']), (1+.75+.25)/3)
        self.assertAlmostEqual(float(top['expected_top1']), .5)
        self.assertTrue(float(top['ci_low']) < 1/3 < float(top['ci_high']))
        self.assertEqual({r['value'] for r in rows if r['group']=='bits'}, {'8','16'})
        self.assertEqual((top['misses_reviewed'], top['ties_reviewed']), ('0','1'))
        with (out/'private/highlights.csv').open() as f:
            examples = {(r['method'], r['reason']):r['image_id'] for r in csv.DictReader(f)}
        self.assertEqual(examples['loss','largest_gap_miss'], 'example3')
        self.assertEqual(examples['loss','tie'], 'example2')
        self.assertNotIn('example1', (out/'dashboard.html').read_text())
        self.assertIn('example1', (out/'private/cases.csv').read_text())
        with self.assertRaises(FileExistsError):
            build(frozen, self.key, out, .2)

    def test_tamper_or_incomplete_key_cannot_publish_report(self):
        from evaluation_report import build
        frozen = self.snapshot()
        out = self.root/'report'
        path = frozen/'loss/ranking.csv'
        original = path.read_bytes()
        path.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError, 'ranking.csv'):
            build(frozen, self.key, out, .2)
        path.write_bytes(original)
        self.key.write_text('image_id,A,B,C,D\nexample1,x,proofread,y,z\n')
        with self.assertRaises(ValueError):
            build(frozen, self.key, out, .2)
        self.assertFalse(out.exists())

    def test_paired_results_join_by_image_even_when_queue_order_differs(self):
        from evaluation_report import build
        out = self.root/'paired'
        build(self.snapshot(), self.key, out)
        self.assertTrue((out/'paired.csv').exists())
        with (out/'paired.csv').open() as stream:
            rows = [r for r in csv.DictReader(stream)
                    if r['baseline']=='score' and r['alternative']=='loss']
        groups = {r['value']:r for r in rows}
        self.assertEqual(set(groups), {'all','8','16','batch_01'})
        self.assertEqual([int(groups['all'][k]) for k in
                          ('n','gains','losses','miss_hit','miss_miss','miss_tie')], [3,1,0,1,1,1])
        self.assertEqual(groups['16']['gains'], '0')
        self.assertNotIn('example1', (out/'paired.csv').read_text())
        self.assertNotIn('example1', (out/'dashboard.html').read_text())


    def test_companion_includes_only_frozen_predictions_and_aggregate_data(self):
        from zipfile import ZipFile
        from evaluation_report import build
        frozen = self.snapshot()
        out = self.root/'out'
        build(frozen, self.key, out)
        from package_evaluation import package
        target = self.root/'companion.zip'
        package(frozen, out, target)
        with ZipFile(target) as z:
            self.assertEqual(z.read('evaluation/paired.csv'), (out/'paired.csv').read_bytes())
            self.assertIn('snapshot/loss/ranking.csv', z.namelist())
            self.assertEqual(z.read('source_benchmark.json'), (Path(__file__).parent/'source_benchmark.json').read_bytes())
            guide = z.read('EVALUATION.md').decode('utf-8')
            self.assertNotIn('](INTEGRATION.md)', guide)
            self.assertIn('blob/a9c35bb79c05076666242804ea33b6dcff3e15a0/INTEGRATION.md)', guide)
            self.assertFalse(any('private/' in p or 'key.csv' in p for p in z.namelist()))
        (out/'paired.csv').write_bytes(b'wrong data')
        with self.assertRaises(ValueError):
            package(frozen, out, self.root/'other.zip')
        self.assertFalse((self.root/'other.zip').exists())

    def test_numerical_leaders_and_legacy_exact_snapshot(self):
        from evaluation_report import observations, summaries
        def write_csv(path, rows):
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        raw = [0.25, 0.25-1e-16, 0.25-1e-16, 0.]
        rows = [dict(image_id='x', label=s, direction='higher', method='contrast',
                     method_score=v, tie_atol=1e-12, tied_first=i<3, batch='batch_01',
                     mean_disagreement=.1, bits=8, lamella_px=1)
                for i,(s,v) in enumerate(zip('ABCD',raw))]
        write_csv(self.ranking, rows)
        groups = evaluate.read_ranking(self.ranking)
        for s in 'ABC':
            r = evaluate.outcome(groups['x'], s)
            self.assertEqual((r['hit'],r['tie'],r['top2'],r['first'],r['last']), (0,1,0,1,3))
            self.assertAlmostEqual(r['expected_top1'], 1/3)
            self.assertGreater(r['gap'], 0)
        data = list(observations('contrast', groups, {'x':'B'}))
        self.assertEqual([v['value'] for v in summaries(data, .2) if v['group']=='gap'], ['Tied lead'])
        rows[0]['tied_first'] = False
        write_csv(self.ranking, rows)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            evaluate.read_ranking(self.ranking)
        for row in rows:
            row.pop('tie_atol')
            row['tied_first'] = False
        write_csv(self.ranking, rows)
        self.assertEqual(evaluate.outcome(evaluate.read_ranking(self.ranking)['x'],'A')['hit'], 1)
