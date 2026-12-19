import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from dataset3 import rank
from evaluate import evaluate


class BatchTest(unittest.TestCase):
    def test_blind_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.csv").write_text(
                "image_id,image,label_A,label_B,label_C,label_D\n"
                "img_0001,raw,A,B,C,D\n")
            buffer = BytesIO()
            Image.new("L", (10, 10)).save(buffer, format="TIFF")
            with ZipFile(root / "data.zip", "w") as z:
                for name in ["raw", *"ABCD"]:
                    z.writestr(name, buffer.getvalue())
            out = root / "out"
            rank(root, out)
            self.assertTrue((out / "img_0001.png").exists())
            key = root / "key.csv"
            key.write_text("image_id,A,B,C,D\nimg_0001,proofread,x,y,z\n")
            self.assertEqual(evaluate(out / "ranking.csv", key), (0, 1, 1))
