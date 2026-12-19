"""Regression tests for Nuh's blind 16-bit diagnostics, using synthetic TIFFs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import bit16_validation as audit
from experiments import write_csv
from grouped_validation import partition
from viewer_data import ATOL, records


class RankTests(unittest.TestCase):
    def test_display_order_and_gap(self):
        ranks, gap, relative, tied = audit.rank_method([-.5, .25, .5, 0.])
        self.assertEqual([ranks[i] for i in range(4)], [4, 2, 1, 3])
        self.assertEqual((gap, relative, tied), (.25, .25, False))
        self.assertEqual(audit.rank_method([1.] * 4), (dict(enumerate(range(1, 5))), 0, 0, True))

    def test_tie_threshold_preserves_raw_gap(self):
        _, gap, relative, tied = audit.rank_method([-ATOL, 0., -.25, -.5])
        self.assertEqual((gap, relative, tied), (ATOL, 2 * ATOL, True))
        self.assertFalse(audit.rank_method([0., -1.01 * ATOL, -.25, -.5])[3])
        self.assertEqual(audit.rank_method([0, 0, ATOL / 2, 0])[2], 0.)

    def test_invalid_scores(self):
        for scores in ([1, 2, 3], [0, 1, 2, np.nan], [0, 1, 2, np.inf]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                audit.rank_method(scores)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.details = self.root / 'details.csv'
        self.gaps = self.root / 'summary' / 'gaps.csv'
        self.split = self.root / 'split.csv'
        # Use the real release quotas and split logic. Reuse small TIFFs, and
        # give development images nonexistent paths to catch accidental reads.
        groups = np.arange(169)
        bits = np.where(groups < 28, 16, 8)
        val = partition(groups, bits)
        self.rows = []
        manifest = []
        for i, depth, held in zip(groups, bits, val):
            ident = f'img_{i+1:04d}'
            self.rows.append(dict(image_id=ident, group=i, bits=depth,
                                  split='validation' if held else 'development'))
            manifest.append(dict(image_id=ident, image=f'{depth}.tif' if held else 'unused.tif',
                                 **{f'label_{s}': f'{s}.tif' for s in 'ABCD'}))
        write_csv(self.root / 'data.csv', manifest)
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[6:22, 10:36] = 2
        mask[22:24, 10:36] = 1
        mask[24:, :] = 4
        for offset, s in enumerate('ABCD'):
            Image.fromarray(np.roll(mask, offset, axis=0)).save(self.root / f'{s}.tif')
        for depth in (8, 16):
            raw = ((mask == 2) * 160 + (mask == 1) * 200 + np.indices(mask.shape)[0])
            Image.fromarray((raw * (1 if depth == 8 else 257)).astype(f'uint{depth}')).save(
                self.root / f'{depth}.tif')

    def run_audit(self, *opts):
        write_csv(self.split, self.rows)
        return audit.main([str(self.root), str(self.split), str(self.details), *opts])

    def test_key_free_validation_and_exports(self):
        ids, scored = self.run_audit('--gaps_csv', str(self.gaps))
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(scored), 51)
        details, gaps = records(self.details), records(self.gaps)
        methods = ('contrast', 'boundary_blend', 'chelsea_50_40_10', 'combined')
        self.assertEqual([(r['image_id'], r['method'], r['label']) for r in details],
                         [(i, m, s) for i in ids for m in methods for s in 'ABCD'])
        self.assertEqual([(r['image_id'], r['method']) for r in gaps],
                         [(i, m) for i in sorted(scored) for m in methods])
        for r in details:
            self.assertEqual(r['bits'], '16')
            if r['method'] == 'chelsea_50_40_10':
                total = sum(float(r[k + '_pts']) for k in ('boundary', 'vacuum', 'peer'))
                self.assertAlmostEqual(total, float(r['score']), delta=ATOL)
        for i in range(0, len(details), 4):
            block = details[i:i+4]
            self.assertEqual(sorted(int(r['rank']) for r in block), [1, 2, 3, 4])
            scores = sorted((float(r['score']) for r in block), reverse=True)
            self.assertAlmostEqual(float(block[0]['gap']), scores[0] - scores[1])

    def test_duplicate_id_rejected_before_scoring(self):
        self.rows.append(self.rows[0])
        with patch.object(audit, 'score_image') as score, self.assertRaisesRegex(ValueError, 'unique'):
            self.run_audit()
        score.assert_not_called()
        self.assertFalse(self.details.exists())

    def test_wrong_partition_rejected(self):
        self.rows[0]['split'] = 'unexpected'
        with self.assertRaisesRegex(ValueError, 'partition'):
            self.run_audit()
        self.assertFalse(self.details.exists())

    def test_swapped_partition_with_unchanged_quotas_is_rejected(self):
        # Exchanging two 16-bit frames preserves both counts but breaks the seeded split.
        def frame(partition_name):
            return next(r for r in self.rows if r["bits"] == 16 and r["split"] == partition_name)

        dev, val = frame("development"), frame("validation")
        dev["split"], val["split"] = val["split"], dev["split"]
        with patch.object(audit, "score_image") as score, self.assertRaisesRegex(ValueError, "partition"):
            self.run_audit()
        score.assert_not_called()
        self.assertFalse(self.details.exists())

    def test_bit_depth_checked_against_tiff(self):
        Image.fromarray(np.zeros((32, 48), dtype=np.uint8)).save(self.root / '16.tif')
        with self.assertRaisesRegex(ValueError, 'bit depth'):
            self.run_audit()
        self.assertFalse(self.details.exists())

    def test_no_overwrite_or_partial_output(self):
        with self.assertRaises(FileExistsError):
            self.run_audit('--gaps_csv', str(self.root / 'data.csv'))
        self.assertFalse(self.details.exists())

    def test_output_paths_cannot_alias(self):
        with self.assertRaisesRegex(ValueError, 'separate paths'):
            self.run_audit('--gaps-csv', str(self.details))
        self.assertFalse(self.details.exists())

    def test_missing_image_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.run_audit()
        self.assertFalse(self.details.exists())

    def test_component_drift_rejected(self):
        with patch.object(audit.rr, 'score_case', return_value=(np.zeros(4), np.ones(4))):
            with self.assertRaisesRegex(ValueError, 'component mismatch'):
                self.run_audit()
        self.assertFalse(self.details.exists())

    def test_old_cli_and_optional_gaps(self):
        write_csv(self.split, self.rows)
        audit.main([str(Path(audit.__file__).parent), str(self.root), str(self.split),
                    str(self.details)])
        self.assertEqual(len(records(self.details)), 128)
        self.assertFalse(self.gaps.exists())
