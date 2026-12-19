"""Checks of bondkin.prep: step bookkeeping across gaps, tracks, censoring and row order.

    scripts/py -m unittest tests.test_prep -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import bondkin
from bondkin.prep import prepare_movie, steps_from_tracks

HAVE_DATA = (bondkin.DATA_ROOT / "conditions.csv").exists()


def _toy() -> pd.DataFrame:
    """Two tracks, rows shuffled; track 7 has a 2-frame gap, track 3 ends at the last frame."""
    rows = [
        # track_id, frame, x_um, y_um
        (7, 2, 0.0, 0.0),
        (7, 3, 1.0, 0.0),
        (7, 6, 1.0, 2.0),   # gap: frames 4 and 5 missing -> dframe 3
        (7, 7, 4.0, 6.0),
        (3, 5, 10.0, 10.0),
        (3, 6, 10.5, 10.0),
        (3, 7, 10.5, 9.0),
        (3, 8, 10.5, 9.0),
        (3, 9, 11.0, 9.0),
    ]
    df = pd.DataFrame(rows, columns=["track_id", "frame", "x_um", "y_um"])
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)  # seed 0: row shuffle only
    df["t_s"] = df["frame"] * 0.5
    return df


class TestStepsFromTracks(unittest.TestCase):
    def setUp(self):
        self.raw = _toy()
        self.s = steps_from_tracks(self.raw, dt_s=0.5, n_frames=10, movie_id="TOY")

    def test_sorted_and_offsets(self):
        s = self.s
        self.assertEqual(s.n_positions, 9)
        self.assertEqual(s.n_tracks, 2)
        self.assertEqual(s.n_steps, 7)
        np.testing.assert_array_equal(s.track_ids, [3, 7])
        np.testing.assert_array_equal(s.track_start, [0, 5, 9])
        np.testing.assert_array_equal(s.n_pos, [5, 4])
        np.testing.assert_array_equal(s.frame, [5, 6, 7, 8, 9, 2, 3, 6, 7])

    def test_no_step_across_tracks(self):
        s = self.s
        starts = s.track_start[:-1]
        self.assertFalse(s.is_step[starts].any())
        for arr in (s.dframe, s.dt_step_s, s.dx_um, s.dy_um, s.r2_um2):
            self.assertTrue(np.all(arr[starts] == 0))
        self.assertEqual(int(s.is_step.sum()), s.n_steps)

    def test_gap_uses_frames_and_dt(self):
        s = self.s
        np.testing.assert_array_equal(s.dframe, [0, 1, 1, 1, 1, 0, 1, 3, 1])
        np.testing.assert_allclose(s.dt_step_s, s.dframe * 0.5)
        i = 7  # the step across the gap of track 7: (1, 0) -> (1, 2)
        self.assertAlmostEqual(s.dt_step_s[i], 1.5)
        self.assertAlmostEqual(s.r2_um2[i], 4.0)
        self.assertAlmostEqual(s.r2_um2[8], 9.0 + 16.0)

    def test_censoring_and_end(self):
        s = self.s
        np.testing.assert_array_equal(s.last_frame, [9, 7])
        np.testing.assert_array_equal(s.censored, [True, False])
        np.testing.assert_array_equal(s.frames_after_end, [0, 2])
        np.testing.assert_array_equal(s.first_frame, [5, 2])

    def test_row_index_round_trip(self):
        s = self.s
        back = s.to_file_order(s.frame)
        np.testing.assert_array_equal(back, self.raw["frame"].to_numpy())
        np.testing.assert_array_equal(s.to_file_order(s.track_id), self.raw["track_id"].to_numpy())

    def test_track_index(self):
        np.testing.assert_array_equal(self.s.track_index, [0] * 5 + [1] * 4)

    def test_rejects_bad_input(self):
        dup = pd.concat([self.raw, self.raw.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            steps_from_tracks(dup, dt_s=0.5, n_frames=10)
        with self.assertRaises(ValueError):
            steps_from_tracks(self.raw, dt_s=0.5, n_frames=9)  # frame 9 > n_frames - 1
        bad_t = self.raw.assign(t_s=self.raw["frame"] * 1.0)
        with self.assertRaises(ValueError):
            steps_from_tracks(bad_t, dt_s=0.5, n_frames=10)


@unittest.skipUnless(HAVE_DATA, "dataset not extracted; run scripts/download_data.sh")
class TestPrepareMovie(unittest.TestCase):
    def test_example_movie(self):
        m = bondkin.load_movies("examples_bonds").iloc[0]
        s = prepare_movie("examples_bonds", m.movie_id)
        raw = pd.read_parquet(bondkin.tracks_path("examples_bonds", m.movie_id))
        self.assertEqual(s.n_positions, len(raw))
        self.assertEqual(s.n_tracks, m.n_tracks)
        self.assertEqual(s.n_sites, 6)
        self.assertEqual(s.dt_s, m.dt_s)
        self.assertIsNotNone(s.bonds)
        np.testing.assert_array_equal(s.to_file_order(s.bonds), raw["bonds"].to_numpy())
        self.assertTrue(np.all(s.n_pos >= 5))
        self.assertTrue(np.all(s.dt_step_s[s.is_step] >= m.dt_s - 1e-12))

    def test_test_movie_has_no_n(self):
        m = bondkin.load_movies("test").iloc[0]
        s = prepare_movie("test", m.movie_id)
        self.assertIsNone(s.n_sites)
        self.assertIsNone(s.condition_id)
        self.assertIsNone(s.bonds)


if __name__ == "__main__":
    unittest.main()
