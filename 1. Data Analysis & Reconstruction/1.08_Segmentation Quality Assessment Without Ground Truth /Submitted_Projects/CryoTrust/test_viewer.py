import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import viewer_data as viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = np.arange(120, dtype=np.uint16).reshape(10, 12) * 500
        Image.fromarray(self.raw).save(self.root / 'raw.tif')
        for i, slot in enumerate("ABCD"):
            mask = np.zeros(self.raw.shape, dtype=np.uint8)
            mask[2:7, i:7] = 2
            Image.fromarray(mask).save(self.root / f'{slot}.tif')
        self.header = "image_id,image,label_A,label_B,label_C,label_D\n"
        self.entry = "case,raw.tif,A.tif,B.tif,C.tif,D.tif\n"
        (self.root / 'data.csv').write_text(self.header + self.entry)
        self.index = viewer.manifest(self.root)
        self.ranks = [
            ['case', 'batch_01', 16, i, slot, score, contrast, 0.75, 12, 0]
            for i, (slot, score, contrast) in enumerate([
                ('B', .8, .1), ('A', .8, .5), ('D', .2, .3), ('C', .1, .2)
            ], 1)
        ]
        self.queue = [['case', 0, .05, 'False']]

    def run_files(self):
        for file, header, rows in [
            ('ranking', 'image_id,batch,bits,rank,label,score,contrast,peer,lamella_px,defect_px', self.ranks),
            ('priority', 'image_id,gap,mean_disagreement,no_lamella_in_any', self.queue)
        ]:
            with (self.root / f'{file}.csv').open('w', newline='') as f:
                if file == 'ranking' and len(rows[0]) == 11:
                    header += ',origin'
                f.write(header + '\n')
                csv.writer(f).writerows(rows)
        return viewer.saved_runs(self.root, self.index)

    def test_structural_export_matches_ranked_viewer(self):
        from app import Viewer
        from structural_diagnostics import export
        target = self.root / 'structure.csv'
        self.assertEqual(export(self.root, target), 4)
        with target.open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['label'] for r in rows], list('ABCD'))
        data = Viewer(self.root).case('case')['structure']
        for row in rows:
            self.assertEqual(row.pop('image_id'), 'case')
            self.assertEqual(row.pop('bits'), '16')
            slot = row.pop('label')
            self.assertEqual(row, {k: '' if v is None else str(v) for k, v in data[slot].items()})

    def test_structure_is_only_in_ranked_case(self):
        from app import Viewer
        app = Viewer(self.root)
        case = app.case('case')
        self.assertEqual(list(case['structure']), list('ABCD'))
        self.assertIsNone(case['structure']['A']['defect_um2'])
        self.assertEqual(set(app.independent('overlays', 'case')), {'masks', 'vacuum'})
        self.assertNotIn('structure', app.independent('raw', 'case'))

    def test_blind_load_keeps_original_pixels_and_letters(self):
        image, masks = viewer.load_case(self.root, self.index['case'])
        np.testing.assert_array_equal(image, self.raw)
        self.assertEqual([int(masks[s][2, 1]) for s in 'ABCD'], [2, 2, 0, 0])
        self.assertEqual(viewer.display_image(image).dtype, np.uint8)
        self.assertGreater(int(viewer.display_image(image)[-1, -1]), 245)
        np.testing.assert_array_equal(image, self.raw)

    def test_vacuum_uses_original_pixels_and_preserves_missing_values(self):
        image = self.raw.copy()
        image[4, 4:6] = [20000, 20001]  # same display gray, distinct TIFF values
        masks = {s: np.zeros_like(image) for s in 'ABCD'}
        masks['A'][4, 4:6] = 4
        masks['B'][4, 4] = 4
        masks['C'].fill(4)
        stats = viewer.vacuum_statistics(image, masks)
        low, high = np.percentile(image, [1, 99])
        self.assertAlmostEqual(stats['A']['sd'], .5/(high-low))
        self.assertEqual(stats['B']['sd'], 0)
        self.assertEqual(stats['C']['pixels'], image.size)
        self.assertEqual(stats['D'], dict(pixels=0, mean=None, sd=None))
        self.assertEqual(viewer.display_image(image)[4,4], viewer.display_image(image)[4,5])
        for dtype in (np.uint8, np.uint16):
            flat = np.full_like(image, 42, dtype=dtype)
            self.assertEqual(viewer.vacuum_statistics(flat, masks)['C']['sd'], 0)

    def test_vacuum_shared_by_ranked_and_blind_overlays_only(self):
        from app import Viewer
        mask = np.full_like(self.raw, 4, dtype=np.uint8)
        Image.fromarray(mask).save(self.root / 'B.tif')
        app = Viewer(self.root)
        self.assertEqual(set(app.independent('raw','case')), {'image','bits'})
        overlays = app.independent('overlays','case')
        self.assertEqual(set(overlays), {'masks','vacuum'})
        self.assertEqual(overlays['vacuum'], app.case('case')['vacuum'])
        self.assertEqual(overlays['vacuum']['B']['pixels'], self.raw.size)

    def test_duplicate_manifest_fails(self):
        (self.root / 'data.csv').write_text(self.header + self.entry * 2)
        with self.assertRaises(ValueError):
            viewer.manifest(self.root)

    def test_missing_and_misaligned_slots_are_named(self):
        (self.root / 'C.tif').unlink()
        with self.assertRaisesRegex(ValueError, 'case.*C'):
            viewer.load_case(self.root, self.index['case'])
        Image.new("L", (3, 3)).save(self.root / "C.tif")
        with self.assertRaisesRegex(ValueError, 'case.*C'):
            viewer.load_case(self.root, self.index['case'])

    def test_ties_and_contrast_reordering_preserve_slots(self):
        runs = self.run_files()
        combined, contrast = (runs[m][0] for m in ('score', 'contrast'))
        self.assertEqual([r['label'] for r in combined['rows'] if r['tied_first']], ['B', 'A'])
        self.assertEqual([r['label'] for r in contrast['rows']], list('ADCB'))
        self.assertEqual(contrast['rows'][0]['score'], .8)
        self.assertEqual(contrast['rows'][0]['method_score'], .5)
        self.assertAlmostEqual(contrast['gap'], .2)
        self.assertFalse(contrast['missing'])

    def test_gaps_ids_slots_and_nonfinite_values(self):
        for row, key, bad in [(self.queue[0], 1, .1), (self.queue[0], 0, 'other'),
                              (self.ranks[0], 4, 'A'), (self.ranks[1], 6, 'nan')]:
            with self.subTest(bad=bad):
                old = row[key]
                row[key] = bad
                with self.assertRaises(ValueError):
                    self.run_files()
                row[key] = old

    def test_ignore_extra_columns_from_annotated_files(self):
        self.ranks = [r + ['proofread'] for r in self.ranks]
        rows = self.run_files()['score'][0]['rows']
        for row in rows:
            self.assertNotIn('origin', row)

    def test_preview_needs_no_saved_files_or_answer_key(self):
        from app import Viewer
        data = Viewer(self.root).case('case')
        self.assertEqual(data['bits'], 16)
        self.assertEqual(set(data['masks']), set('ABCD'))
        self.assertEqual(set(data['local']), {'score', 'contrast'})
        self.assertEqual(len(data['local']['score']['rows']), 4)

    def test_saved_measurements_must_match_displayed_images(self):
        from app import Viewer
        self.run_files()
        with self.assertRaisesRegex(ValueError, 'case'):
            Viewer(self.root, self.root).case('case')

    def test_missing_lamella_flag(self):
        for r in self.ranks:
            r[5], r[8] = -1, 0
        self.queue[0][-1] = 'True'
        self.assertTrue(self.run_files()['score'][0]['missing'])

    def test_queue_changes_with_method(self):
        self.index['extra'] = dict(self.index['case'], image_id='extra')
        self.ranks += [['extra', *r[1:]] for r in self.ranks]
        self.ranks[4][5] = .9
        self.ranks[4][6] = .5
        self.queue.append(['extra', .1, .02, 'False'])
        runs = self.run_files()
        self.assertEqual(runs['score'][0]['id'], 'case')
        self.assertEqual(runs['contrast'][0]['id'], 'extra')

    def test_saved_defect_counts_follow_slots(self):
        from app import Viewer
        from review import review
        image, masks = viewer.load_case(self.root, self.index['case'])
        self.queue[0][2] = float(review(image, list(masks.values()))[1].mean())
        for row in self.ranks:
            row[1] = ''
            row[8] = int((masks[row[4]] == 2).sum())
        self.run_files()
        self.assertIsNone(Viewer(self.root, self.root).case('case')['local'])
        self.ranks[0][9] += 1
        self.run_files()
        with self.assertRaisesRegex(ValueError, 'case'):
            Viewer(self.root, self.root).case('case')

    def test_baseline_csv_has_actionable_error(self):
        self.run_files()
        (self.root / 'priority.csv').write_text('image_id,top_two_gap\ncase,0\n')
        with self.assertRaisesRegex(ValueError, 'quality.py'):
            viewer.saved_runs(self.root, self.index)
