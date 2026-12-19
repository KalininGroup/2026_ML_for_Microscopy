import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from acquisition import acquire, plan, Simulator
from test_probe_dynamics import fixture


class AcquisitionTests(unittest.TestCase):
    axes = ([0, 24], [0, 10, 20], [0, 6])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = fixture(Path(tmp.name) / "test.h5")

    def test_coverage(self):
        p = plan(self.axes)
        self.assertEqual(len(np.unique(p, axis=0)), 12)
        self.assertTrue((np.count_nonzero(np.diff(p, axis=0), axis=1) == 1).all())
        np.testing.assert_array_equal(p[0], [0, 0, 6])
        p = plan(self.axes, "stratified")
        cells = np.floor(p / [24, 20, 6] * [2, 3, 2])
        self.assertEqual(len(np.unique(cells, axis=0)), 12)

    def test_analytic_signals(self):
        for strategy in ("grid", "random", "stratified"):
            rows = acquire(self.path, self.axes, .05, "equilibrium", strategy, 42)
            np.testing.assert_array_equal(rows[:, :3], plan(self.axes, strategy, 42))
            y, x, z, df, current, elapsed = rows.T
            np.testing.assert_allclose(df, -12+.1*x+.05*y+2*z, atol=1e-10)
            np.testing.assert_allclose(current, 1+.02*x+.01*y-.1*z)
            np.testing.assert_allclose(elapsed, np.arange(1, 13)*.05)

    def test_dynamic(self):
        with patch.object(Simulator, "get_diagnostics", side_effect=AssertionError):
            rows = acquire(self.path, self.axes, .05, budget_s=.6)
        self.assertEqual(rows.shape, (12, 6))
        np.testing.assert_allclose(rows[:, -1], np.arange(1, 13)*.05)
        self.assertAlmostEqual(rows[0, 3], 0)
        self.assertNotAlmostEqual(rows[-1, 3], -12)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            acquire(self.path, self.axes, .05, budget_s=.59)
        with self.assertRaises(ValueError):
            acquire(self.path, ([0], [0], [7]), .05, "equilibrium")
        with self.assertRaises(ValueError):
            plan(([0], [0], [1, 1]))


if __name__ == "__main__":
    unittest.main()
