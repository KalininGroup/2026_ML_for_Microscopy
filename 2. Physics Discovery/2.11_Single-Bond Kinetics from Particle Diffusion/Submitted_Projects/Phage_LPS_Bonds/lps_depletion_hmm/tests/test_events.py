"""Checks of bondkin.events (07 § 10)."""

import unittest

import numpy as np

from bondkin.events import change_events, event_metrics, match_events


class TestEvents(unittest.TestCase):
    def test_change_events(self):
        tid = np.array([1, 1, 1, 1, 2, 2])
        fr = np.array([0, 1, 3, 4, 0, 1])
        k = np.array([1, 3, 3, 2, 2, 1])
        ev = change_events(tid, fr, k)
        # +2 at frame 1 (two events), −1 at frame 4; the track border is not an event
        self.assertEqual(ev.sign.tolist(), [1, 1, -1, -1])
        self.assertEqual(ev.frame.tolist(), [1, 1, 4, 1])
        self.assertEqual(ev.track_id.tolist(), [1, 1, 1, 2])

    def test_match(self):
        tid = np.ones(8, int)
        fr = np.arange(8)
        kt = np.array([1, 1, 2, 2, 2, 1, 1, 1])
        kp = np.array([1, 2, 2, 2, 2, 2, 2, 1])
        m = event_metrics(tid, fr, kt, kp, tol=3)
        allm = m[0]
        self.assertEqual((allm["n_true"], allm["n_pred"], allm["n_match"]), (2, 2, 2))
        self.assertAlmostEqual(allm["timing_bias_frames"], (-1 + 2) / 2)
        # outside the tolerance: no match
        m1 = event_metrics(tid, fr, kt, kp, tol=1)[0]
        self.assertEqual(m1["n_match"], 1)
        self.assertAlmostEqual(m1["precision"], 0.5)

    def test_one_to_one(self):
        # two predicted events near one true event: one match, one false positive
        t = change_events(np.ones(4, int), np.arange(4), np.array([1, 2, 2, 2]))
        p = change_events(np.ones(4, int), np.arange(4), np.array([1, 2, 1, 2]))
        r = match_events(t[t.sign == 1], p[p.sign == 1], tol=3)
        self.assertEqual((r["n_true"], r["n_pred"], r["n_match"]), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()
