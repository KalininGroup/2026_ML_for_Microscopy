"""Run with python -m unittest test_beacon after setting up the playground."""
import os
import unittest

import numpy as np

import beacon
from serve import find_data


class BeaconTest(unittest.TestCase):
    def test_upstream_episode(self):
        data = find_data(os.environ.get("SEM_DATA"))
        optimizer = beacon.controller(data)
        from baselines.episode import Episode
        from baselines.tables import scalar_measures

        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.assertAlmostEqual(beacon.normvar(image), scalar_measures(image)["normvar"])
        for seed in (1, 2, 3):
            scores = np.random.default_rng(seed).random((5, 5, 5))
            table = dict(grid_shape=(1, 1, 1), margin=2, measure__normvar=scores)
            ref = Episode(table, (0, 0, 0), 25, accounting="steps")
            target = optimizer(ref, beacon.PARAMS, np.random.default_rng(beacon.SEED))
            trace, final = beacon.search(optimizer, lambda pos: scores[tuple(np.add(pos, 2))])
            self.assertEqual(final, target)
            self.assertEqual(len(trace), ref.steps)
            self.assertEqual({pos for pos, _ in trace}, ref.seen)
            self.assertLessEqual(len(trace) + (final != trace[-1][0]), beacon.CAP)

    def test_playback(self):
        os.environ["SEM_DATA"] = str(find_data(os.environ.get("SEM_DATA")))
        import methods
        for start in ((0, 0, 0), (3, 3, 3)):
            run = methods.run("vol_01", start, "beacon")
            self.assertEqual(run["steps"][0]["at"], start)
            self.assertEqual(run["steps"][-1]["at"], run["final"])
            self.assertIn(run["images"], (23, 24))
            self.assertTrue(all(s["inside"] for s in run["steps"]))
            self.assertEqual(run, methods.run("vol_01", start, "beacon"))
