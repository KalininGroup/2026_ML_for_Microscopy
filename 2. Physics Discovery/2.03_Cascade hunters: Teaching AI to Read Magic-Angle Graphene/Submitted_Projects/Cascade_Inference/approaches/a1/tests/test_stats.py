"""Small synthetic fixtures for the training and selection bookkeeping."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from approaches.a1.stats import metrics, transitions

with patch.dict(os.environ, A1_OUTPUT="scratch"):
    from approaches.a1.train import contrast, paired_indices, select


class Statistics(unittest.TestCase):
    def test_paired(self):
        labels = [dict(theta=1., eps=6., w0w1=.8, level=level)
                  for level in ("easy", "medium", "hard") for _ in range(16)]
        ok = [dict(theta=1.02, eps=7., w0w1=.8)] * 48
        failed = ok[:32] + [dict(theta=1., eps=6., w0w1=.7)] * 16
        sc, ref, _ = metrics(failed, labels)
        _, alt, _ = metrics(ok, labels)
        self.assertEqual(sc["overall"], .5)
        self.assertEqual(transitions(ref, alt)["near"], {"rescue": 16, "loss": 0})
        np.testing.assert_array_equal(contrast(alt, ref, paired_indices(labels))["interval_pp"],
                                      [50., 50.])

    def test_eligibility_and_ties(self):
        arms = ("affine", "reg1", "reg2", "reg3", "curve", "bias", "tip", "joint")
        rows = {a: dict(metrics={"overall": .5}, exact=14) for a in arms}
        pilot = {a: dict(total=1., projected240=90.) for a in arms}
        self.assertIsNone(select(rows, pilot)["extension"])
        self.assertEqual(select(rows, pilot)["shrink"], "reg1")
        rows["reg2"]["exact"] = 15
        for a in ("joint", "bias", "tip"):
            rows[a]["metrics"]["overall"] = .6
        self.assertEqual(select(rows, pilot)["shrink"], "reg2")
        self.assertEqual(select(rows, pilot)["extension"], "bias")
        pilot["tip"]["total"] = .7
        self.assertEqual(select(rows, pilot)["extension"], "tip")
