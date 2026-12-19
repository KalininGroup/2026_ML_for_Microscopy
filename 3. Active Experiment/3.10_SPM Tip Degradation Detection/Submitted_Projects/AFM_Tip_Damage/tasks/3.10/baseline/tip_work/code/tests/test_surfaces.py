"""Run directly, with optional --break-seed, or via unittest discovery."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import surfaces


class SurfaceTests(unittest.TestCase):
    def test_frozen_grids(self):
        for kind in surfaces.SURFACE_KINDS:
            for pitch in (1, 5):
                with self.subTest(kind=kind, pitch=pitch):
                    z = surfaces.generate_surface(kind, seed=481, pixel_size_nm=pitch)
                    self.assertEqual(z.shape, (1024, 1024))
                    self.assertEqual(z.dtype, np.float32)
                    self.assertTrue(np.isfinite(z).all())
                    if kind == "pores":
                        self.assertLess(z.min(), 0)
                        self.assertEqual(z.max(), 0)
                    else:
                        self.assertEqual(z.min(), 0)
                        self.assertGreater(z.max(), 0)

    def test_seed_replay_and_variation(self):
        for kind in surfaces.SURFACE_KINDS:
            with self.subTest(kind=kind):
                kwargs = dict(kind=kind, shape=(401, 607))
                first = surfaces.generate_surface(seed=12, **kwargs)
                second = surfaces.generate_surface(seed=13, **kwargs)
                replay = surfaces.generate_surface(seed=12, **kwargs)
                np.testing.assert_array_equal(replay, first)
                self.assertFalse(np.array_equal(first, second), "seed change had no effect")

    def test_common_physical_coordinates_agree_across_pitches(self):
        for kind in surfaces.SURFACE_KINDS:
            with self.subTest(kind=kind):
                fine = surfaces.generate_surface(kind, seed=107, shape=(400, 650))
                coarse = surfaces.generate_surface(kind, seed=107, shape=(80, 130),
                                                   pixel_size_nm=5)
                self.assertGreater(np.ptp(coarse), 0)
                np.testing.assert_array_equal(coarse, fine[::5, ::5])

    def test_bead_hemisphere_clipping_and_overlap(self):
        z = np.zeros((17, 27), np.float32)
        surfaces._stamp(z, "beads", 1, (1, 8), 5, 0, 5, 0)
        self.assertEqual(z[8, 1], 5)
        self.assertEqual(z[8, 4], 4)  # 3-4-5 right triangle
        self.assertEqual(z[12, 1], 3)
        self.assertEqual(z[8, 6], 0)
        self.assertEqual(z[8, -1], 0)
        first = z.copy()
        surfaces._stamp(z, "beads", 1, (1, 8), 3, 0, 3, 0)
        np.testing.assert_array_equal(z, first)

    def test_etched_depth_and_overlap(self):
        z = np.zeros((21, 31), np.float32)
        surfaces._stamp(z, "pores", 2, (24, 16), 8, 0, 12, 0)
        self.assertEqual(z[8, 12], -12)
        self.assertEqual(z[8, 14], -9)
        self.assertEqual(z[12, 12], 0)
        first = z.copy()
        surfaces._stamp(z, "pores", 2, (24, 16), 8, 0, 6, 0)
        np.testing.assert_array_equal(z, first)

    def test_open_fiber_and_rod_have_rounded_ends(self):
        for kind in ("linear_fibers", "bacteria"):
            with self.subTest(kind=kind):
                z = np.zeros((45, 41), np.float32)
                surfaces._stamp(z, kind, 1, (16, 20), 5, 8, 10, np.pi / 2)
                np.testing.assert_array_equal(z[12:29, 16], 10)
                self.assertAlmostEqual(z[31, 16], 8)
                self.assertAlmostEqual(z[20, 19], 8)
                self.assertEqual(z[34, 16], 0)
                self.assertEqual(z[20, 22], 0)

    def test_circular_fiber_has_closed_ridge_and_empty_interior(self):
        z = np.zeros((45, 51), np.float32)
        surfaces._stamp(z, "circular_fibers", 1, (25, 20), 3, 10, 2, 0)
        self.assertEqual(z[20, 25], 0)
        for dx, dy in ((10, 0), (-10, 0), (0, 10), (0, -10), (6, 8), (-8, -6)):
            self.assertEqual(z[20 + dy, 25 + dx], 2)
        self.assertEqual(z[20, 38], 0)
        self.assertEqual(z[20, 32], 0)

    def test_grating_step_geometry(self):
        z = surfaces.generate_surface("grating", seed=61, shape=(23, 1024))
        np.testing.assert_array_equal(z, np.broadcast_to(z[0], z.shape))
        levels = np.unique(z)
        self.assertEqual(len(levels), 2)
        self.assertEqual(levels[0], 0)
        self.assertTrue(10 <= levels[1] <= 40)
        transitions = np.flatnonzero(np.diff(z[0]))
        widths = np.diff(transitions)
        self.assertGreater(len(widths), 8)
        self.assertTrue(np.all((40 <= widths) & (widths <= 80)))
        self.assertLessEqual(np.ptp(widths), 1)

    def test_invalid_inputs(self):
        for key, values in {
            "seed": [-1, None, True, 0.2],
            "pixel_size_nm": [0, -1, np.inf, np.nan, True],
            "shape": [(), (0, 2), (3, 2.5), (1, True), 3],
            "kind": ["unknown"],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    kwargs = dict(kind="beads", seed=42)
                    kwargs[key] = value
                    surfaces.generate_surface(**kwargs)


if __name__ == "__main__":
    if "--break-seed" in sys.argv:
        sys.argv.remove("--break-seed")
        original = surfaces.generate_surface

        def ignore_seed(kind, *, seed, **kwargs):
            return original(kind, seed=0, **kwargs)

        with patch.object(surfaces, "generate_surface", ignore_seed):
            unittest.main()
    else:
        unittest.main()
