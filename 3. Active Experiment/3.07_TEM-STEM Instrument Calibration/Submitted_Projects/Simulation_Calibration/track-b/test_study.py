import unittest
import numpy as np
from study import RADII, peaks, angular, read, polar, AU, Q, TWIN_LENGTH


class Calibration(unittest.TestCase):
    def test_isolated_peak(self):
        for radius in (68.1, 70.6):
            y = 0.4 + 0.003 * RADII + np.exp(-0.5 * ((RADII - radius) / 2.3) ** 2)
            center, sigma = peaks(y, 1)
            self.assertAlmostEqual(center[0], radius, places=5)
            self.assertAlmostEqual(sigma, 2.3, places=5)
        with self.assertRaises(ValueError):
            peaks(np.ones_like(RADII), 1)

    def test_uniform(self):
        for n in (18, 36, 72):
            self.assertAlmostEqual(angular(np.ones((720, len(RADII))), 69, 2, n), 0)
        with self.assertRaises(ValueError):
            angular(np.zeros((720, len(RADII))), 69)

    def test_reciprocal_geometry(self):
        self.assertEqual(TWIN_LENGTH, 625)
        self.assertAlmostEqual(Q[2], 8**0.5 / AU)
        p = polar(read())
        self.assertAlmostEqual(peaks(p.mean(axis=0), 1)[0][0], 69.24, places=2)

    def test_batch_averaging(self):
        from grains import measure

        frame = np.ones((256, 256), dtype="f")
        frames = np.broadcast_to(frame, (257, 256, 256))
        with self.assertRaises(ValueError):
            measure(frames, frame * 2, 69)
        self.assertEqual(
            measure(frames, frame, 69), {str(k): [0.0] * 8 for k in (1, 4, 16, 32)}
        )
        mixed = frames.copy()
        mixed[1, :, 128:] = 3
        cv = measure(mixed, frame, 69)
        self.assertGreater(cv["1"][0], cv["4"][0])
        self.assertEqual(cv["32"][1:], [0.0] * 7)


class Inspection(unittest.TestCase):
    def test_preview_sector_means(self):
        import tempfile
        from pathlib import Path
        from study import save_inspection
        frame = read()
        radii = [42, 49, 69, 81, 85]
        with tempfile.TemporaryDirectory() as tmp:
            save_inspection(tmp, frame, frame, {"target_px": radii})
            with np.load(Path(tmp) / "inspection.npz") as data:
                self.assertEqual(data["pixels"].shape, (2, 256, 256))
                p = polar(frame)
                for radius, values in zip(radii, data["sectors"][0], strict=True):
                    self.assertAlmostEqual(values.std()/values.mean(), angular(p, radius))
