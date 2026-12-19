"""Tests for the Phase 4 reconstruction code (tipdet/reconstruct.py).

    .\\py.cmd -m unittest discover -s tests -v

Every test builds a small scene with a known answer using the organizers' simulator.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths  # noqa: F401  (puts the organizers' code on sys.path)
from tipdet.reconstruct import blind_tip, erode_rows, fit_radius_curve, flatten
from simulator.surfaces import generate_surface
from simulator.tips import TipState, tip_kernel
from simulator.twin import dilate_rows

PIXEL = 5.0


def bead_scene(lines=160):
    return generate_surface("beads", seed=11, shape=(lines, 512), pixel_size_nm=PIXEL).astype(np.float64)


class ReconstructionTests(unittest.TestCase):
    def test_radius_curve_recovers_a_step_and_a_ramp(self):
        rng = np.random.default_rng(0)
        lines = np.arange(1024)
        step = np.where(lines >= 400, 20.0, 2.0)
        ramp = np.clip(2.0 + 0.1 * (lines - 300), 2.0, 18.0)
        for name, truth, alarm in (("step", step, 401), ("ramp", ramp, 380)):
            with self.subTest(curve=name):
                noisy = np.log(truth) + 0.15 * rng.standard_normal(1024)
                fitted = fit_radius_curve(noisy, alarm, 103)
                self.assertLess(np.sqrt(np.mean((fitted - truth) ** 2)), 1.5)
                self.assertTrue(np.all(fitted[:103] == 2.0))
        self.assertTrue(np.all(fit_radius_curve(np.log(step), None, 103) == 2.0))   # no alarm: nominal

    def test_flatten_removes_offsets_tilt_and_bow(self):
        rng = np.random.default_rng(1)
        scene = bead_scene()
        across = np.linspace(-1, 1, scene.shape[1])
        offsets = np.cumsum(0.05 * rng.standard_normal(scene.shape[0]))[:, None]
        measured = scene + offsets + 1.5 * across + 2.0 * across ** 2 + 0.05 * rng.standard_normal(scene.shape)
        error = flatten(measured) - scene
        self.assertLess(np.std(error - error.mean()), 0.15)
        raw = measured - scene
        self.assertGreater(np.std(raw - raw.mean()), 0.5)

    def test_erosion_undoes_a_blunt_tip(self):
        scene = bead_scene()
        blunt = TipState(radius_nm=20.0)
        image = dilate_rows(scene, [blunt] * scene.shape[0], PIXEL).astype(np.float64)
        restored = erode_rows(image, np.full(scene.shape[0], 20.0), PIXEL).astype(np.float64)
        self.assertTrue(np.all(restored <= image + 1e-4))            # erosion only removes material
        self.assertTrue(np.all(restored >= scene - 1e-3))            # ... and never cuts into the true surface
        self.assertLess(np.sqrt(np.mean((restored - scene) ** 2)), 0.5 * np.sqrt(np.mean((image - scene) ** 2)))

    def test_blind_tip_is_an_outer_bound_and_sees_blunting(self):
        scene = bead_scene()
        half = 6
        shapes = {}
        for name, state in (("sharp", TipState()), ("blunt", TipState(radius_nm=25.0))):
            image = dilate_rows(scene, [state] * scene.shape[0], PIXEL).astype(np.float64)
            shapes[name] = blind_tip(image, half, threshold=0.05)
            truth = tip_kernel(state, PIXEL, half).astype(np.float64)
            self.assertTrue(np.all(shapes[name] >= truth - 0.2), name)     # never sharper than the true tip
        self.assertGreater(shapes["blunt"][half, half + 2], shapes["sharp"][half, half + 2] + 2.0)


if __name__ == "__main__":
    unittest.main()
