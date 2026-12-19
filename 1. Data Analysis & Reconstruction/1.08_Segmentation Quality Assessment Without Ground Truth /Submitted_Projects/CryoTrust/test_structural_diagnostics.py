"""Structural evidence must be independent of candidate order and ranking."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from structural_diagnostics import diagnostics, pixel_size, export


class StructuralTests(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((28, 32), dtype=np.uint8)
        self.m[2:18, 4:28] = 2
        self.m[18:23, 4:28] = 1
        self.m[23:] = 4
        self.image = (self.m == 2).astype(np.uint16) * 60000

    def case(self, a, spacing=(.1, .05)):
        return diagnostics(self.image, dict(A=a, B=self.m, C=self.m, D=self.m), spacing)['A']

    def test_hole_edge_and_exposure(self):
        a = self.m.copy()
        a[5:8, 6:10] = 3
        a[12:18, 14:16] = 3
        a[18:23, 14:18] = 4
        row = self.case(a)
        self.assertEqual((row['edge_cols'], row['supported_cols'], row['exposed_cols']), (2, 2, 2))
        self.assertEqual((row['span_cols'], row['low_cols']), (24, 4))
        self.assertAlmostEqual(row['defect_um2'], .12)
        self.assertEqual(row['gis'], 1)
        self.assertIsNone(self.case(self.m)['gis'])

    def test_contiguous_film_only_and_clipped_columns(self):
        a = self.m.copy()
        a[17, 8:11] = 3
        a[20, 8] = 0  # two attached pixels, then a break
        a[17:, 9] = 3
        a[18, 4] = 0  # disconnected film before the span
        row = self.case(a)
        self.assertEqual((row['span_cols'], row['low_cols']), (22, 1))
        self.assertEqual((row['edge_cols'], row['supported_cols']), (2, 1))
        self.assertEqual(row['gis'], .5)
        self.assertEqual(self.case(np.zeros_like(a))['span_cols'], 0)

    def test_signed_native_intensity_both_axes(self):
        a = self.m.copy()
        a[8, 8] = 3
        self.image.fill(40000)
        self.image[8, 8] = 40001
        row = self.case(a)
        # Each crossing has another unit jump at the opposite edge of this one pixel.
        self.assertEqual((row['samples'], row['local']), (4, .5))
        self.image[8, 8] = 40000
        self.image[8, 6] = 40001
        self.assertEqual(self.case(a)['local'], -.125)
        self.assertIsNone(self.case(self.m)['local'])

    def test_outlier_invariance_and_insufficient_peers(self):
        a = self.m.copy()
        a[:, 4:14] = 0
        row = self.case(a)
        self.assertEqual((row['lam_flag'], row['gis_flag']), (1, 1))
        self.assertEqual(row['gis_peers'], 1)
        masks = dict(D=a, C=self.m, B=self.m, A=self.m)
        self.assertEqual(diagnostics(self.image, masks, (.1, .05))['D'], row)
        masks['B'] = masks['C'] = np.zeros_like(a)
        result = diagnostics(self.image, masks, None)['D']
        self.assertIsNone(result['lam_flag'])
        self.assertIsNone(result['gis_own'])
        self.assertEqual(self.case(masks['B'])['lam_flag'], 1)

    def test_bad_or_missing_calibration_preserves_pixel_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.tif'
            for value in ('bad', '{}', 'null', *[
                    json.dumps({'pixel_size': {'x': x, 'y': 1e-7}})
                    for x in (0, -1, True, None, float('inf'))]):
                Image.fromarray(self.image).save(path, tiffinfo={270: value})
                self.assertIsNone(pixel_size(path))
            Image.fromarray(self.image).save(path, tiffinfo={270: '{"pixel_size":{"x":1e-7,"y":5e-8}}'})
            np.testing.assert_allclose(pixel_size(path), (.1, .05))
            with self.assertRaises(FileExistsError):
                export(Path(tmp), path)
        row = self.case(self.m, None)
        self.assertEqual(row['span_cols'], 24)
        for field in ('defect_um2', 'low_cols', 'supported_cols', 'gis'):
            self.assertIsNone(row[field])
