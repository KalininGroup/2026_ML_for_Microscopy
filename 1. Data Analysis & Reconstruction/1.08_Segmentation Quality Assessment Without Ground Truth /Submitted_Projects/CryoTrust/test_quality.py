import csv
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmark import benchmark
from quality import rank_masks, run


class QualityTest(unittest.TestCase):
    def setUp(self):
        m = np.zeros((96, 128), dtype=np.uint8)
        m[12:70, 32:96] = 2
        m[70:75, 32:96] = 1
        self.image = (m > 0).astype(np.uint8) * 200
        self.masks = [m, np.roll(m, 2, 0), np.roll(m, 4, 1), m.copy()]
        self.masks[3][35:, 35:90] = 0

    def test_cutout_and_permutation(self):
        rows, heat = rank_masks(self.image, self.masks)
        self.assertEqual(rows[-1]["label"], "D")
        self.assertEqual(heat[46, 60], .25)
        reverse, _ = rank_masks(self.image, self.masks[::-1])
        self.assertEqual([r["score"] for r in rows], [r["score"] for r in reverse])
        self.assertEqual(reverse[-1]["label"], "A")

    def test_constant_and_invalid(self):
        blank = np.zeros_like(self.image)
        rows, _ = rank_masks(blank, [blank]*4)
        self.assertTrue(all(r["score"] == -1 for r in rows))
        with self.assertRaises(ValueError):
            rank_masks(blank, [blank]*3 + [blank+5])

    def test_bit_depth(self):
        a, _ = rank_masks(self.image, self.masks)
        b, _ = rank_masks(self.image.astype(np.uint16)*257, self.masks)
        self.assertEqual([r["score"] for r in a], [r["score"] for r in b])

    def test_archive_without_key_then_tied_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"data.csv").write_text("image_id,image,label_A,label_B,label_C,label_D\n"
                                         "img_0001,data/batch_01/raw,A,B,C,D\n")
            with ZipFile(root/"data.zip", "w") as archive:
                for name in ["data/batch_01/raw", *"ABCD"]:
                    buffer = BytesIO()
                    Image.fromarray(self.image if name.endswith("raw") else self.masks[0]).save(
                        buffer, format="TIFF")
                    archive.writestr(name, buffer.getvalue())
            run(root, root/"out")
            rank = root/"out"/"ranking.csv"
            with rank.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)
            key = root/"key.csv"
            key.write_text("image_id,A,B,C,D\nimg_0001,proofread,x,y,z\n")
            output = StringIO()
            with redirect_stdout(output):
                benchmark(rank, key)
            self.assertIn("score 0 0 1 1", output.getvalue())
