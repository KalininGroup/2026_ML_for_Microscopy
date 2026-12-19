"""Tests of the decision layer (bondkin.decide) against the scorer's cost table
(docs/06-submission.md) and brute force.

    scripts/py -m unittest tests.test_decide -v

Seed: 21 (random posteriors for the brute-force check).
"""

from __future__ import annotations

import unittest

import numpy as np

from bondkin.decide import (decide_pair, interval, log_err, median_answer, pair_loss,
                            weighted_quantile)


class TestCostTable(unittest.TestCase):
    def test_table(self):
        # rows of the cost table in docs/06-submission.md
        self.assertAlmostEqual(float(log_err(0.0134, 0.0112)), 0.08, delta=0.006)
        self.assertAlmostEqual(float(log_err(0.003, 0.0112)), 0.56, delta=0.006)
        self.assertAlmostEqual(float(log_err(0.0001, 0.0)), 0.30, delta=0.006)
        self.assertAlmostEqual(float(log_err(0.001, 0.0)), 1.04, delta=0.006)
        self.assertAlmostEqual(float(log_err(0.0, 0.001)), 1.04, delta=0.006)
        self.assertAlmostEqual(float(log_err(0.0, 0.0112)), 2.05, delta=0.006)
        self.assertAlmostEqual(float(log_err(-1.0, 0.0)), 0.0)   # negatives clipped to 0


class TestMedian(unittest.TestCase):
    def test_median_minimises(self):
        rng = np.random.default_rng(21)
        v = np.r_[np.zeros(30), rng.lognormal(np.log(0.005), 1.0, 70)]
        w = rng.uniform(0.5, 1.5, v.size)
        ans = median_answer(v, w)
        cand = np.r_[0.0, np.logspace(-5, -1, 2000), ans]
        loss = np.array([(log_err(c, v) * w).sum() for c in cand])
        self.assertLessEqual((log_err(ans, v) * w).sum(), loss.min() + 1e-9)

    def test_quantile_interval(self):
        v = np.arange(1, 101, dtype=float)
        self.assertEqual(weighted_quantile(v, np.ones(100), 0.5), 50.0)
        lo, hi = interval(v, np.ones(100), 0.90)
        self.assertEqual((lo, hi), (5.0, 95.0))


class TestPair(unittest.TestCase):
    f = np.round(np.arange(0, 1.00001, 0.005), 4)

    def test_certain_zero_and_certain_value(self):
        p0 = (self.f == 0).astype(float)
        self.assertEqual(decide_pair(p0, self.f, 0.01)[0], 0.0)
        p5 = (self.f == 0.5).astype(float)
        self.assertEqual(decide_pair(p5, self.f, 0.01)[0], 0.5)

    def test_zero_needs_evidence(self):
        # half the mass at f = 0, half at f = 0.55 with kloss = 0.02: hedging beats an exact 0
        p = np.where(self.f == 0, 0.5, 0.0) + np.where(self.f == 0.55, 0.5, 0.0)
        fs, el = decide_pair(p, self.f, 0.02)
        self.assertGreater(fs, 0.0)
        el0 = float((pair_loss([0.0], self.f, 0.02) @ (p / p.sum()))[0])
        self.assertLess(el, el0)
        # with 95 % at zero the exact 0 (or a value at the floor) wins
        p = np.where(self.f == 0, 0.95, 0.0) + np.where(self.f == 0.55, 0.05, 0.0)
        self.assertLessEqual(decide_pair(p, self.f, 0.02)[0] * 0.02, 1e-4)

    def test_brute_force(self):
        rng = np.random.default_rng(21)
        for _ in range(5):
            p = rng.dirichlet(np.full(self.f.size, 0.3))
            fs, el = decide_pair(p, self.f, 0.015)
            brute = float((pair_loss(self.f, self.f, 0.015) @ p).min())
            self.assertAlmostEqual(el, brute, places=12)


if __name__ == "__main__":
    unittest.main()
