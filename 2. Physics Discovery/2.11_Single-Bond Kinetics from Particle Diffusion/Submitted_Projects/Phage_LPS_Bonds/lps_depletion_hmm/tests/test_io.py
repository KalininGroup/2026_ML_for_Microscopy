"""Checks of the dataset readers and of the verified data facts in docs/02-dataset.md.

    scripts/py -m unittest discover -s tests -v

Skipped when the dataset is not extracted (run scripts/download_data.sh first).
"""

from __future__ import annotations

import unittest

import numpy as np

import bondkin
from bondkin import load_conditions, load_kinetics_truth, load_movies, load_tracks

HAVE_DATA = (bondkin.DATA_ROOT / "conditions.csv").exists()


@unittest.skipUnless(HAVE_DATA, "dataset not extracted; run scripts/download_data.sh")
class TestReaders(unittest.TestCase):
    def test_conditions(self):
        c = load_conditions()
        self.assertEqual(len(c), 15)
        self.assertEqual(set(c["max_multivalency"]), {6, 18})
        self.assertEqual(sorted(c.index[c["max_multivalency"] == 18]), ["C01", "C03"])

    def test_movie_counts(self):
        expected = {"data": 75, "test": 75, "examples_bonds": 3, "examples_kinetics": 3}
        for subset, n in expected.items():
            with self.subTest(subset=subset):
                m = load_movies(subset)
                self.assertEqual(len(m), n)
                self.assertTrue(m["movie_id"].is_unique)
        self.assertNotIn("condition_id", load_movies("test").columns)
        per_condition = load_movies("data").groupby("condition_id").size()
        self.assertTrue((per_condition == 5).all())

    def test_tracks_schema_and_time(self):
        m = load_movies("examples_bonds").iloc[0]
        t = load_tracks("examples_bonds", m.movie_id)
        for col in bondkin.TRACK_COLUMNS + (bondkin.BOND_COLUMN,):
            self.assertIn(col, t.columns)
        self.assertEqual(t["track_id"].nunique(), m.n_tracks)
        np.testing.assert_allclose(t["t_s"], t["frame"] * m.dt_s, atol=1e-9)
        self.assertGreater(t["frame"].min(), 0)  # no track starts at frame 0
        self.assertFalse(t.duplicated(["track_id", "frame"]).any())
        n_max = load_conditions().loc[m.condition_id, "max_multivalency"]
        self.assertTrue(t["bonds"].between(1, n_max).all())

    def test_kinetics_truth(self):
        k = load_kinetics_truth()
        self.assertEqual(list(k.columns), ["movie_id", *bondkin.PARAMS])
        self.assertEqual(len(k), 3)
        self.assertTrue((k[list(bondkin.PARAMS)] >= 0).all().all())


if __name__ == "__main__":
    unittest.main()
