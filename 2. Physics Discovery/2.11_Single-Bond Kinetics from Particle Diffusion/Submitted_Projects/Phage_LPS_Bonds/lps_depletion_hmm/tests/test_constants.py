"""Checks of bondkin.constants: the TOML writer round-trips, and the project file has what the
pipeline reads.

    scripts/py -m unittest tests.test_constants -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bondkin.constants import load_constants, write_constants


class TestConstants(unittest.TestCase):
    def test_round_trip(self):
        c = {"ladder": {"law": "k_plus_delta", "delta": 0.226101, "delta_se": 6.4e-05,
                        "flag": True, "grid": [-1.2, 1.2, 961], "note": 'a "quoted" text',
                        "delta_by_particle": {"9NA": 0.2624, "P22": 0.1844}},
             "baseline": {"half_window_frames": 10}}
        with tempfile.TemporaryDirectory() as d:
            p = write_constants(c, Path(d) / "c.toml")
            back = load_constants(p)
        self.assertEqual(back["ladder"]["delta_by_particle"], {"9NA": 0.2624, "P22": 0.1844})
        self.assertEqual(back["ladder"]["grid"], [-1.2, 1.2, 961])
        self.assertAlmostEqual(back["ladder"]["delta_se"], 6.4e-05)
        self.assertEqual(back["ladder"]["note"], 'a "quoted" text')
        self.assertIs(back["ladder"]["flag"], True)
        self.assertEqual(back["baseline"]["half_window_frames"], 10)

    def test_project_file(self):
        c = load_constants()
        for table, key in (("ladder", "delta"), ("first_step", "ratio_to_D_anchor"),
                           ("baseline", "half_window_frames"), ("decision", "kdig_share_placeholder"),
                           ("scale", "tau_D"), ("rate_spread", "tau_on")):
            with self.subTest(table=table, key=key):
                self.assertIn(key, c[table])
        self.assertEqual(set(c["ladder"]["delta_by_particle"]), {"9NA", "P22"})


if __name__ == "__main__":
    unittest.main()
