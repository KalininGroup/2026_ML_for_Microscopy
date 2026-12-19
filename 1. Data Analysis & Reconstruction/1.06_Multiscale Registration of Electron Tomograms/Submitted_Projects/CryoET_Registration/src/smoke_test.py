"""Small offline checks for data selection, contour search and transform conventions."""

import hashlib
import io
import lzma
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import contours
import numpy as np
import zstandard
from prepare import extract

from float_search import matrix


class Checks(unittest.TestCase):
    def test_selective_extraction(self):
        buf = io.BytesIO()
        payload = b"test data"
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name in ["skip", "path/target", "skip2"]:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for suffix, compress in [
                ("zst", zstandard.ZstdCompressor().compress),
                ("xz", lzma.compress),
            ]:
                archive = folder / ("test.tar." + suffix)
                archive.write_bytes(compress(buf.getvalue()))
                rec = {
                    "filename": "verified." + suffix,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                extract(archive, {"path/target": rec}, folder)
                self.assertEqual((folder / rec["filename"]).read_bytes(), payload)
                self.assertFalse((folder / "skip").exists())
                self.assertFalse((folder / "skip2").exists())

    def test_matrix(self):
        T = matrix({"x": 450, "y": 525, "z": 12, "angle": -1.1})
        np.testing.assert_allclose(contours.xyz(T), [450, 525, 12], atol=1e-10)
        contours.check("test", T)

    def test_distinct_levels(self):
        bracket = contours.fine_scales([{"f": 1.2}, {"f": 1.2}, {"f": 1.1}])
        self.assertEqual(bracket, [i / 100 for i in range(110, 121)])

    def test_translation_and_depth(self):
        rng = np.random.default_rng(100)
        medium = np.zeros((150, 445, 445), dtype=bool)
        template = rng.random((15, 15)) < 0.3
        y, x = contours.RAD + 3, contours.RAD - 9
        medium[28, y - 7 : y + 8, x - 7 : x + 8] = template
        _, dy, dx, dice, kappa = contours.scan(medium, template)
        z = np.argmax(kappa)
        self.assertEqual((z, dy[z], dx[z]), (28, 3, -9))
        self.assertAlmostEqual(dice[z], 1)
        self.assertAlmostEqual(kappa[z], 1)


if __name__ == "__main__":
    unittest.main()
