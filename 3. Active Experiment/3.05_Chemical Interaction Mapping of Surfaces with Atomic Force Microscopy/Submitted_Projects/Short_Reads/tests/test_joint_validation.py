import unittest
import csv
import numpy as np
from joint_validation import curves, split, OUT
from acquisition import plan


class JointTests(unittest.TestCase):
    def test_partition(self):
        idx = np.arange(2,200,5)
        masks = split(idx)
        self.assertEqual([m.sum() for m in masks],[528,465,451])
        used = set()
        for mask in masks:
            y,x = np.nonzero(mask)
            tiles = set((idx[y]//25)*8+idx[x]//25)
            self.assertFalse(used.intersection(tiles))
            used.update(tiles)
            for coord in (y,x):
                self.assertGreater(np.min(abs(idx[coord,None]-np.linspace(0,199,8))),1)

    def test_height_revisit_order(self):
        axes = (np.arange(8),np.arange(8),np.arange(8))
        points = plan(axes)
        rows = np.column_stack((points,points@[100,10,1]))
        np.random.default_rng(42).shuffle(rows)
        for method in ("akima","pchip"):
            got = curves(rows,axes[2],method)
            np.testing.assert_allclose(got.ravel(),np.sort(rows[:,3]))

    def test_selection(self):
        with (OUT/"selection.csv").open() as f:
            choices=list(csv.DictReader(f))
        with (OUT/"test.csv").open() as f:
            cases=list(csv.DictReader(f))
        self.assertEqual((len(choices),len(cases)),(36,9))
        for row in cases:
            self.assertEqual(float(row["budget_s"])*1000,int(row["points"])*float(row["dwell_ms"]))
            if row["role"]=="selected":
                options=[float(c["validation_meV"]) for c in choices if c["budget_s"]==row["budget_s"]]
                self.assertEqual(float(row["validation_meV"]),min(options))
