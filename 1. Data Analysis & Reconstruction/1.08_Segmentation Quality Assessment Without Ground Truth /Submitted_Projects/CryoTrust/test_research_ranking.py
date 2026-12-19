"""Blind research methods on synthetic SEMs with no reference key."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from app import Viewer
from experiments import freeze
from prepare import prepare_run


class ResearchScoring(unittest.TestCase):
    def test_alignment_requires_stable_endpoints_in_both_axes(self):
        from research_ranking import alignment
        mask = np.zeros((9, 8), dtype=np.uint8)
        mask[:, 4:] = 2
        image = np.zeros_like(mask, dtype=float)
        image[:, 4:] = .25
        image[0, 4:] = 1
        mask[0, 7] = 3  # Reject the strongest jump at this unstable endpoint.
        self.assertEqual(alignment(image, mask), .25)
        self.assertEqual(alignment(image.T, mask.T), .25)
        self.assertIsNone(alignment(image[:, :7], mask[:, :7]))

    def test_weighting_is_centered_and_inverts_vacuum_spread(self):
        from research_ranking import combine
        b, score = combine([0, .5, .5, 1], [.2, .2, .4, .4], [1, 0, 1, 0])
        np.testing.assert_allclose(b, [-.5, 0, 0, .5])
        np.testing.assert_allclose(score, [0, .15, -.15, 0], atol=1e-15)
        b, score = combine([.3]*4, [.1]*4, [.7]*4)
        np.testing.assert_array_equal(b, np.zeros(4))
        np.testing.assert_array_equal(score, np.zeros(4))

    def test_blend_uses_contrast_only_when_alignment_unavailable(self):
        from research_ranking import score_case
        raw = np.zeros((8, 8), dtype=np.uint16)
        raw[:, 4:] = 40000
        masks = {s: np.full_like(raw, 4) for s in 'DCBA'}
        masks['A'][:, 4:] = 2
        masks['B'][:, :4] = 2
        rows = [dict(label=s, contrast=c, peer=.5)
                for s, c in zip('DBAC', [.75, 0, .5, .25])]
        # A=.75, B=.5, C=.25, D=.75. Each individual vacuum is uniform
        # or split equally between dark and bright pixels.
        b, score = score_case(raw, masks, rows)
        np.testing.assert_allclose(b, [.375, -.125, -.625, .375])
        np.testing.assert_allclose(score, [.3875, .1375, -.5125, -.0125])


class ResearchBundle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.bundle = self.data/'extra'
        (self.data/'data.csv').write_text(
            'image_id,image,label_A,label_B,label_C,label_D\n'
            'example,image.tif,A.tif,B.tif,C.tif,D.tif\n')
        mask = np.full((18, 18), 4, dtype=np.uint8)
        mask[:, 8:] = 2
        Image.fromarray((mask == 2).astype(np.uint16)*40000).save(self.data/'image.tif')
        for s in 'ABCD':
            Image.fromarray(mask).save(self.data/f'{s}.tif')

    def test_opt_in_bundle_preserves_base_and_round_trips(self):
        from research_ranking import make_bundle
        run = prepare_run(self.data, self.data/'cache')
        base = Viewer(self.data, run)
        make_bundle(self.data, base.catalog, self.bundle)
        catalog = Viewer(self.data, run, self.bundle).catalog
        self.assertEqual(len(base.runs), 6)
        self.assertNotEqual(catalog['run_id'], base.catalog['run_id'])
        self.assertEqual(set(catalog['runs']) - set(base.runs),
                         {'boundary_blend', 'chelsea_three_way'})
        for name, queue in base.runs.items():
            self.assertEqual(catalog['runs'][name], queue)
        freeze(catalog, self.data/'snapshot')
        for name in ('boundary_blend', 'chelsea_three_way'):
            with (self.bundle/f'{name}.csv').open() as f:
                self.assertEqual(next(csv.reader(f)), ['image_id', 'label', 'value'])
            with (self.data/'snapshot'/name/'ranking.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['label'] for r in rows], list('ABCD'))
            self.assertTrue(all(r['tied_first']=='True' and float(r['method_score'])==0
                                for r in rows))
        with self.assertRaises(FileExistsError):
            make_bundle(self.data, base.catalog, self.bundle)

    def test_missing_vacuum_is_not_perfect_evidence(self):
        from research_ranking import make_bundle
        Image.new('L', (18, 18), 2).save(self.data/'C.tif')
        run = prepare_run(self.data, self.data/'cache')
        with self.assertRaisesRegex(ValueError, 'example.*C.*vacuum'):
            make_bundle(self.data, Viewer(self.data, run).catalog, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_rejects_stale_scores_before_writing(self):
        from research_ranking import make_bundle
        run = prepare_run(self.data, self.data/'cache')
        base = Viewer(self.data, run)
        base.runs['score'][0]['rows'][0]['peer'] = .1
        with self.assertRaisesRegex(ValueError, 'example.*peer'):
            make_bundle(self.data, base.catalog, self.bundle)
        self.assertFalse(self.bundle.exists())
