"""No external data needed."""
import unittest

import numpy as np

from .paired import METRICS, paired, sampled


class PairedTests(unittest.TestCase):
    def test_matched_geometry_and_common_support(self):
        def row(v, ok=True):
            return dict(dict.fromkeys(METRICS, v), sampled=ok)

        rows = [((1., 6., .7), row(8.)), ((1., 10., .7), row(5.)),
                ((1., 6., .8), row(4., False)), ((1., 10., .8), row(6.)),
                ((1.02, 10., .8), row(3.))]
        rows[0][1]["W1"] = None
        out = paired(rows)
        self.assertEqual(out["n_unpaired"], 1)
        self.assertEqual(out["all"]["n"], 2)
        self.assertEqual(out["all"]["J1"]["median"], -.5)
        self.assertEqual(out["all"]["W1"]["n"], 1)
        self.assertEqual(out["well_sampled"]["J1"]["median"], -3.)
        self.assertEqual(out["well_sampled"]["W1"]["n"], 0)
        with self.assertRaises(ValueError):
            paired([*rows, rows[0]])

    def test_gaps_outside_vs_inside_landmark(self):
        nu = np.arange(31) / 10
        self.assertTrue(sampled(nu[nu != .6]))
        self.assertFalse(sampled(nu[nu != 1.5]))

    def test_mirror_alignment(self):
        from .paired import mirror_check
        from .observables import NU, nearest
        data = np.ones((len(NU), 3))
        self.assertEqual(mirror_check(NU, data), 0)
        data[1, 0] = 7
        with self.assertRaises(ValueError):
            mirror_check(NU, data)
        sparse = NU[abs(NU) != .5]
        y = np.repeat(sparse[nearest(sparse, NU), None] ** 2, 3, axis=1)
        self.assertEqual(mirror_check(sparse, y), 1)
