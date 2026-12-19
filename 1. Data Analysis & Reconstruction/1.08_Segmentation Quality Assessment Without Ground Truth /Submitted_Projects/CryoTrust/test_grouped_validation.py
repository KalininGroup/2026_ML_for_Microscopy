"""Regression checks for reference-relative ties and retrospective group validation."""
import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

from evaluate import outcome
from viewer_data import ranked_case


class TiePolicyTests(unittest.TestCase):
    def test_rank_inspection_counts_numerical_leads_and_second_place_ties(self):
        from inspect_ranks import report
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            key = path/'references.csv'
            key.write_text('image_id,A,B,C,D\nx,proofread,a,b,c\ny,a,proofread,b,c\n')
            ranking = path/'ranking.csv'
            ranking.write_text('image_id,label,batch,bits,score,peer,starter,tie_policy\n' +
                               ''.join(f'{i},{s},b,8,{v},0,0,reference-v1\n'
                                       for i, values in [('x',[1,1-1e-13,.3,.2]), ('y',[1,.5,.5-1e-13,.2])]
                                       for s,v in zip('ABCD',values)))
            summary = next(r for r in report(ranking,key,.2) if r['method']=='score')
            self.assertEqual(summary['first_place_ties'], 1)
            self.assertEqual(summary['top_two_guaranteed_hits'], 1)
            self.assertEqual(summary['top_one_expected_hits'], .5)

    def test_second_and_third_share_credit_only_in_new_policy(self):
        scores = [1., .5, .5 - 1e-16, 0.]
        rows = [dict(label=s, _utility=v, tie_atol=1e-12) for s, v in zip('ABCD', scores)]
        self.assertEqual(outcome(rows, 'B')['top2'], 1)  # 10.7.2
        for r in rows:
            r['tie_policy'] = 'reference-v1'
        for slot in 'BC':
            result = outcome(rows, slot)
            self.assertEqual((result['first'], result['last'], result['tie']), (2, 3, 0))
            self.assertEqual((result['top2'], result['expected_top2']), (0, .5))
            self.assertAlmostEqual(result['rr'], (1/2 + 1/3)/2)

    def test_lead_does_not_chain_through_second(self):
        rows = [dict(label=s, _utility=v, tie_atol=1e-12, tie_policy='reference-v1')
                for s, v in zip('ABCD', [0., -1e-12, -1.1e-12, -1.])]
        self.assertEqual(outcome(rows, 'A')['last'], 2)
        self.assertEqual(outcome(rows, 'B')['last'], 3)
        self.assertEqual(outcome(rows, 'C')['first'], 2)

    def test_imported_research_leaders_use_method_and_keep_raw_gap(self):
        rows = [dict(method_score=v, lamella_px=1) for v in (0., -1e-12, -1.1e-12, -.2)]
        for name in ('boundary_blend', 'chelsea_three_way'):
            case = ranked_case('x', rows, 'method_score', .1, method_id=name)
            self.assertEqual(case['gap'], 1e-12)
            self.assertEqual([r['tied_first'] for r in case['rows']], [True, True, False, False])


class LeaveOneGroupOutTests(unittest.TestCase):
    def setUp(self):
        # Unequal groups, including a mixed-depth group and a singleton.
        self.split = {i: dict(group=g, bits=b) for i, g, b in
                      [('a','0','16'), ('b','0','8'), ('c','0','16'), ('d','3','16')]}
        self.rows = [dict(method='demo', image_id=i, bits=r['bits'], hit=int(i!='d'),
                          top2=1, tie=int(i=='d'), rr=.75 if i=='d' else 1.)
                     for i, r in self.split.items()]

    def test_equal_group_weight_and_depth_slices(self):
        from evaluation_report import leave_one_group_out
        folds, summary = leave_one_group_out(self.split, self.rows)
        self.assertEqual([(r['group'],r['n'],r['other_n']) for r in folds],
                         [('0',3,1), ('3',1,3)])
        all_rows, eight, sixteen = summary
        self.assertEqual((all_rows['hits'],all_rows['n'],all_rows['groups']), (3,4,2))
        self.assertEqual((all_rows['accuracy'],all_rows['macro_accuracy']), (.75,.5))
        self.assertEqual((all_rows['ties'], all_rows['macro_tie_rate']), (1,.5))
        self.assertEqual((all_rows['top2'], all_rows['macro_mrr']), (4,.875))
        self.assertEqual((eight['bits'],eight['n'],eight['groups']), ('8',1,1))
        self.assertEqual((sixteen['bits'],sixteen['n'],sixteen['groups']), ('16',3,2))
        self.assertEqual(sixteen['macro_accuracy'],.5)
        self.assertEqual((folds,summary),leave_one_group_out(self.split,self.rows[::-1]))

    def test_fold_is_independent_of_outcomes_elsewhere(self):
        from evaluation_report import leave_one_group_out
        before = leave_one_group_out(self.split, self.rows)[0]
        self.rows[-1].update(hit=1, tie=0, rr=1.)
        after = leave_one_group_out(self.split, self.rows)[0]
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])

    def test_reject_incomplete_duplicate_or_incompatible_folds(self):
        from evaluation_report import leave_one_group_out
        for rows in [self.rows[:-1],self.rows+[self.rows[0]],self.rows[::-1]+self.rows[:1],
                     [dict(self.rows[0],bits='8'),*self.rows[1:]]]:
            with self.assertRaises(ValueError):
                leave_one_group_out(self.split, rows)
        with self.assertRaises(ValueError):
            leave_one_group_out({i:dict(r,group='0') for i,r in self.split.items()},self.rows)


class ComponentTests(unittest.TestCase):
    def test_frozen_terms_and_inconsistent_trial(self):
        from evaluation_report import component_scores
        from grouped_validation import RULES
        from research_ranking import combine
        trials = combine([1, 0, 0, 0], [4, 1, 3, 4], [1, 1, 1, 1], areas=[1]*4)
        scores = {('x', s): [trials[k][j] for k in RULES] for j, s in enumerate('ABCD')}
        parts = component_scores(scores)
        for j, s in enumerate('ABCD'):
            row = parts['x', s]
            self.assertEqual(row['full'], trials['three_way'][j])
            self.assertAlmostEqual(row['without_peer'], row['full'])
            self.assertAlmostEqual(row['without_vacuum'], .5*row['boundary'])
        self.assertGreater(parts['x','B']['vacuum'], parts['x','A']['vacuum'])
        scores['x','A'][RULES.index('equal')] += .001
        with self.assertRaisesRegex(ValueError, 'component'):
            component_scores(scores)

    def test_paired_changes_and_ties(self):
        from evaluation_report import component_summary
        split = {i:dict(split='validation',bits='16') for i in 'xyz'}
        parts = {(i,s): dict(full=f, boundary=b)
                 for i in split for s,f,b in zip('ABCD', [1,0,0,0], [0,1,0,0])}
        parts['z','A']['boundary'] = 1-5e-13
        rows = list(component_summary(split, parts, dict(x='A', y='B', z='B')))
        row, = [r for r in rows if r['variant']=='boundary' and r['group']=='split_bits']
        self.assertEqual(row, dict(variant='boundary', group='split_bits', value='validation 16-bit',
                                   n=3, hits=1, top2=2, ties=1, changed=3, gains=1, losses=1))


class GroupTests(unittest.TestCase):
    def test_blind_freeze_then_offline_report_and_tamper_rejection(self):
        from app import Viewer
        from evaluation_report import build
        from experiments import freeze, sha
        from prepare import prepare_run
        from research_ranking import make_bundle
        from viewer_data import records
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [f'i{j:03}' for j in range(169)]
            rng = np.random.default_rng(12)
            manifest = ['image_id,image,label_A,label_B,label_C,label_D']
            mask = np.full((12, 16), 4, dtype=np.uint8)
            mask[:, 8:] = 2
            for j, i in enumerate(ids):
                names = [i+s+'.tif' for s in 'XABCD']
                manifest.append(','.join([i, *names]))
                image = rng.integers(256, size=mask.shape, dtype=np.uint16 if j < 28 else np.uint8)
                Image.fromarray(image).save(root/names[0])
                for name in names[1:]:
                    Image.fromarray(mask).save(root/name)
            (root/'data.csv').write_text('\n'.join(manifest)+'\n')
            run = prepare_run(root, root/'cache')
            make_bundle(root, Viewer(root,run).catalog, root/'bundle')
            viewer = Viewer(root,run,root/'bundle')
            viewer.verify_images(grouped=True)
            snap, out = root/'snapshot', root/'report'
            freeze(viewer.catalog, snap)
            key = root/'reference.csv'
            key.write_text('image_id,A,B,C,D\n'+''.join(f'{i},proofread,x,y,z\n' for i in ids))
            build(snap, key, out)
            selection = records(out/'selection.csv')
            self.assertEqual(len(selection), 12)
            self.assertEqual([r['n'] for r in selection if r['selected']=='True'], ['118','51'])
            self.assertTrue(all(r['hits']==r['top2']=='0' for r in selection))
            self.assertIn('validation 16-bit', (out/'metrics.csv').read_text())
            self.assertNotIn('i000', (out/'dashboard.html').read_text())
            parts = records(out/'components.csv')
            self.assertEqual(len(parts), 9*7)
            self.assertTrue(all(r['ties']==r['n'] and r['changed']==r['hits']=='0' for r in parts))
            self.assertNotIn('image_id', parts[0])
            folds = records(out/'private/logo_folds.csv')
            logo = records(out/'logo.csv')
            self.assertEqual(len(logo), 8*3)
            self.assertEqual(len(folds), 8*len({r['group'] for r in records(snap/'split.csv')}))
            self.assertTrue(all(int(r['n']) + int(r['other_n']) == 169 for r in folds))
            self.assertTrue(all(r['ties']==r['n'] and float(r['macro_accuracy'])==0 for r in logo))
            from package_evaluation import package
            from zipfile import ZipFile
            package(snap,out,root/'evaluation.zip')
            with ZipFile(root/'evaluation.zip') as z:
                self.assertEqual(z.read('evaluation/components.csv'), (out/'components.csv').read_bytes())
                self.assertEqual(z.read('evaluation/logo.csv'), (out/'logo.csv').read_bytes())
                self.assertFalse(any('private/' in name or 'logo_folds' in name for name in z.namelist()))
            split = snap/'split.csv'
            split.write_text(split.read_text().replace('validation', 'development', 1))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                build(snap, root/'absent.csv', root/'bad')
            info = json.loads((snap/'manifest.json').read_text())
            info['outputs']['split.csv'] = sha(split)
            (snap/'manifest.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, 'partition'):
                build(snap, root/'absent.csv', root/'bad')
            self.assertFalse((root/'bad').exists())

    def test_shifted_frames_group_but_constant_image_does_not(self):
        from grouped_validation import similarity, components
        raw = np.random.default_rng(8).normal(size=(64, 96))
        shifted = np.roll(raw, (3, -4), axis=(0, 1))
        sim = similarity(np.stack([raw, shifted, np.ones_like(raw)]))
        self.assertAlmostEqual(sim[0, 1], 1.)
        self.assertEqual(sim[2, 0], 0.)
        self.assertEqual(components(sim).tolist(), [0, 0, 2])

    def test_connected_components_and_whole_group_allocation(self):
        from grouped_validation import components, partition
        sim = np.eye(6)
        sim[0, 1] = sim[1, 2] = .93
        sim[3, 4] = .98
        groups = components(sim)
        self.assertEqual(groups.tolist(), [0, 0, 0, 3, 3, 5])
        bits = np.array([8, 8, 8, 8, 16, 8])
        self.assertEqual(partition(groups, bits, 2, 1).tolist(), [False]*3+[True, True, False])
        with self.assertRaises(ValueError):
            partition(groups, bits, 1, 1)

    def test_validation_outcomes_cannot_pick_the_rule(self):
        from evaluation_report import select_rule
        results = {'first': [1, 3, 3, 3], 'second': [2, 1, 3, 3], 'third': [2, 2, 1, 1]}
        dev = [True, True, False, False]
        self.assertEqual(select_rule(results, dev), 'second')
        results['first'][2:] = [1, 1]
        self.assertEqual(select_rule(results, dev), 'second')

    def test_split_rejects_contamination_and_wrong_metadata(self):
        from grouped_validation import validate_split
        ids = [f'case{i:03}' for i in range(169)]
        bits = dict(zip(ids, [16]*28 + [8]*141))
        split = {i: dict(image_id=i, bits=str(bits[i]), group='0', split='development') for i in ids}
        for i in ids[:8]+ids[28:71]:
            split[i].update(group='1', split='validation')
        validate_split(split, bits)
        for field, bad in [('group','0'), ('bits','8'), ('split','test'), ('split','development')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_split({**split,ids[0]:dict(split[ids[0]], **{field:bad})}, bits)
