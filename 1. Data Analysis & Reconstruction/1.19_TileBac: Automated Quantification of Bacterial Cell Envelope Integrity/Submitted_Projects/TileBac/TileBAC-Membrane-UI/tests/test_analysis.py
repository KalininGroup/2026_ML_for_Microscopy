import unittest
from download_model import DEMO
from src.segmentation import decode, segment, load_model
from src.membrane_analysis import assess
import numpy as np


class TestAnalysis(unittest.TestCase):
    def test_missing(self):
        g = np.zeros((1024, 1024), np.uint8)
        self.assertEqual(assess(g, [g, g], "empty")[0], "Inconclusive")

    def test_demo(self):
        color, gray = decode(DEMO.read_bytes())
        masks = segment(load_model(), color)
        status, cells, events, skipped = assess(gray, masks, "demo")
        print(status, cells, len(events), skipped)
        self.assertTrue(cells)
        self.assertTrue(any(e["accepted"] for e in events))
