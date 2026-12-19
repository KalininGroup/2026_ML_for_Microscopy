import unittest

import numpy as np

import allocate as al


class Planner(unittest.TestCase):
    def test_mean_term_rewards_more_points_when_noise_dominates(self):
        few = al.unit_variance(6, 3.0, 100.0)
        many = al.unit_variance(24, 3.0, 100.0)
        self.assertLess(many, 0.5 * few)

    def test_plan_respects_budget(self):
        heights = np.array([0.0, 1.0, 3.0, 10.0, 30.0])
        W = np.abs(np.random.default_rng(0).normal(size=(30, 5))) + 0.1
        profs = [dict(signal=1.0, texture=0.1, read=0.01, length=3.0, t_ref=3e-3) for _ in heights]
        choice, obj, spent = al.plan(heights, profs, W, 2.0)
        self.assertLessEqual(spent, 2.0 + 1e-12)
        self.assertAlmostEqual(spent, sum(n * n * t for n, t in choice))
        self.assertEqual(len(choice), 5)

    def test_profiles_interpolate_between_coarse_heights(self):
        est = {1.0: dict(signal=1.0, texture=0.1, read=0.01, length=2.0, t_ref=3e-3),
               3.0: dict(signal=0.01, texture=0.1, read=0.01, length=8.0, t_ref=3e-3)}
        p = al.profiles(est, [2.0])[0]
        self.assertAlmostEqual(p["signal"], 0.1, places=6)
        self.assertAlmostEqual(p["length"], 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
