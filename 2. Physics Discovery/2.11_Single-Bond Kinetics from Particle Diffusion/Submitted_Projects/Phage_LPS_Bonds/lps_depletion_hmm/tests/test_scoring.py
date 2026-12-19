"""Checks of bondkin.scoring: the organisers' score.py runs as a subprocess and is parsed right.

    scripts/py -m unittest tests.test_scoring -v

Uses a tiny synthetic truth so the expected scores are known by hand.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bondkin.scoring import SCORE_PY, parse_bonds_output, parse_params_output, run_score_py


@unittest.skipUnless(SCORE_PY.exists(), "score.py not found; run scripts/download_data.sh")
class TestScorePy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bonds(self):
        truth = self.dir / "truth"
        sub = self.dir / "sub"
        truth.mkdir()
        sub.mkdir()
        t = pd.DataFrame({"track_id": [1, 1, 1, 1], "frame": [1, 2, 3, 4], "bonds": [1, 2, 3, 3]})
        t.to_parquet(truth / "MOVIE1.parquet", index=False)
        t.to_parquet(truth / "MOVIE2.parquet", index=False)
        # MOVIE1: 3 of 4 right (one off by 2); MOVIE2: not answered
        t.assign(bonds=[1, 2, 1, 3]).to_csv(sub / "MOVIE1.csv", index=False)
        out, cmd = run_score_py("bonds", truth, sub)
        per, overall = parse_bonds_output(out)
        self.assertIn("score.py bonds", cmd)
        row = per.set_index("movie_id").loc["MOVIE1"]
        self.assertAlmostEqual(row["share_exact"], 0.75)
        self.assertAlmostEqual(row["mean_abs_err"], 0.5)
        self.assertEqual(per.set_index("movie_id").loc["MOVIE2", "answered"], 0)
        self.assertAlmostEqual(overall["all"]["share_exact"], 3 / 8)
        self.assertEqual(overall["all"]["positions"], 8)

    def test_params(self):
        ans = pd.DataFrame({"movie_id": ["A", "B"], "kon": [0.01, 0.02], "koff": [0.005, 0.01],
                            "kdig": [0.0, 0.002], "D_anchor": [0.5, 0.4]})
        sub = ans.copy()
        sub["kon"] = [0.02, 0.02]          # factor 2 off in A: error log10(2)/2 on average
        sub["kdig"] = [0.0, 0.002]
        ans.to_csv(self.dir / "ans.csv", index=False)
        sub.to_csv(self.dir / "sub.csv", index=False)
        out, _ = run_score_py("params", self.dir / "ans.csv", self.dir / "sub.csv")
        tab = parse_params_output(out)
        row = tab[tab["group"] == "all"].iloc[0]
        expected = np.log10((0.02 + 1e-4) / (0.01 + 1e-4)) / 2
        self.assertAlmostEqual(row["kon_mean_abs_log10_err"], expected, places=5)
        self.assertAlmostEqual(row["kdig_mean_abs_log10_err"], 0.0, places=9)
        self.assertEqual(row["D_anchor_answered"], 2)


if __name__ == "__main__":
    unittest.main()
