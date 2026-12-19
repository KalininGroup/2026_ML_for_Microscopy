"""Synthetic fixtures only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .prepare import KEYS, stripped


class Custody(unittest.TestCase):
    def test_allowlist_and_sort(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "canary.npz"
            d = np.arange(6).reshape(2, 3)
            np.savez(p, bias=[2, -1], gate=[2, 1, 3], didv=d,
                     twist_angle_deg=999, meta=np.array([object()]), current=d, source="canary")
            s = stripped(p)
            self.assertEqual(tuple(s), KEYS)
            self.assertTrue(all(x.dtype == np.float64 and x.flags.c_contiguous for x in s.values()))
            np.testing.assert_array_equal(s["didv"], [[4, 3, 5], [1, 0, 2]])
            np.testing.assert_array_equal(s["gate"], [1, 2, 3])

    def test_reject_malformed(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "canary.npz"
            for changes in [dict(bias=[1, 1]), dict(gate=[1, np.nan]), dict(didv=np.ones((2, 3))),
                            dict(didv=np.array([object()]))]:
                sample = dict(bias=[0, 1], gate=[0, 1], didv=np.eye(2))
                np.savez(p, **(sample | changes))
                with self.assertRaises(ValueError):
                    stripped(p)
