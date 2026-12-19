import tempfile
import unittest
from pathlib import Path

import numpy as np
from exchange import coords, inputs, points, write
from geometry import distances, geometry, inside, match
from score import interval


class Checks(unittest.TestCase):
    def test_duplicates_and_border(self):
        p = 0.1
        g = np.array([[8.0, 8], [40, 40], [70, 70], [1, 1]])
        a, extras = match(
            np.array([[13, 8], [8, 8], [45, 40], [1, 1], [190, 80], [250, 250]]), g, p
        )
        np.testing.assert_equal(inside(g, p), [True, True, True, False])
        np.testing.assert_allclose(a[[0, 1, 3]], [[8, 8], [45, 40], [1, 1]])
        self.assertTrue(np.isnan(a[2]).all())
        self.assertEqual(extras, 2)
        self.assertTrue(np.isnan(match(np.empty((0, 2)), g, p)[0]).all())

    def test_string_id(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "pred.csv"
            write(p, "image_id x_px y_px", [("01", 12, 24), ("1", 13, 25)])
            self.assertEqual(len(points(p)), 2)

    def test_grouping(self):
        self.assertEqual(interval({"one": (10, 20)}), ("", ""))
        self.assertEqual(interval({"one": (10, 20), "two": (20, 40)}), (0.5, 0.5))

    def test_projection(self):
        g = np.array(
            [
                (12 + 34 * c, 12 + 91 * b + z)
                for b in range(2)
                for z in [0, 14, 32, 51, 64]
                for c in range(6)
            ],
            float,
        )
        layer = np.tile(np.repeat(np.arange(1, 6), 6), 2)
        geo = geometry(g, layer, 0.1)
        np.testing.assert_equal(np.bincount(geo[2]), [50, 48, 6])
        d = distances(g, geo, 0.1)
        np.testing.assert_allclose(distances(g + 3, geo, 0.1), d)
        np.testing.assert_allclose(distances(g * 1.01, geo, 0.1), d * 1.01)
        shifted = g.copy()
        shifted[30:, 1] -= 0.5
        np.testing.assert_allclose(
            distances(shifted, geo, 0.1) - d, np.where(geo[2] == 2, -5.0, 0.0)
        )

    def test_displacement(self):
        import torch
        from displacement import displacement

        t = torch.zeros(1, 1, 32, 32)
        t[:, :, 10:20, 10:20] = 1
        self.assertEqual(float(displacement(t, t)), 0)
        self.assertGreater(float(displacement(t.roll(1, 3), t)), 0)


def audit(folder):
    """Check every reference separation against the generating spacings."""
    lab = points(folder / "labels.csv")
    worst = 0.0
    total = 0
    for m in inputs(folder):
        group = lab[m["image_id"]]
        g = coords(group)
        layer = np.array([int(r["layer"][1:]) for r in group])
        px = float(m["pixel_A"])
        geo = geometry(g, layer, px, True)
        i, j, k = geo[:3]
        assert set(k) == {0, 1, 2}
        spacing = np.array(
            [float(m[x]) for x in ("d12_pm", "d23_pm", "d34_pm", "d45_pm", "gap_pm")]
        )
        truth = np.where(
            k == 0,
            float(m["pitch_pm"]),
            spacing[np.where(k == 2, 4, np.minimum(layer[i], layer[j]) - 1)],
        )
        worst = max(worst, abs(distances(g, geo, px) - truth).max())
        total += len(k)
    print(total, "pairs, max discrepancy pm", worst)
    assert worst < 1e-8


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        audit(Path(sys.argv[1]))
    else:
        unittest.main()
