import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from afm.benchmark import map_statistics, threshold_sweep
from afm.evidence import verify
from afm.example import surface
from afm.metrics import passed
from afm.viewer import write_viewer
from reproduce import demo


class ReleaseTests(unittest.TestCase):
    def test_evidence(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify()

    def test_every_start(self):
        x = surface(24, 30)[1][:512]
        rows = list(map_statistics(x, 16, [6]))
        self.assertEqual([r["start"] for r in rows], ["selected", 0, 1, 2, 3, 4])
        for row in rows:
            self.assertEqual(row["hidden"], 256 * 24)
            self.assertLessEqual(row["hidden_p50_nN"], row["hidden_p95_nN"])

    def test_threshold_sweep(self):
        x = surface(24, 30)[1][:512]
        reference = list(map_statistics(x, 16, [10]))
        rows = list(threshold_sweep(x, 16, 10))
        self.assertEqual(len(rows), 12)
        for ref in reference:
            group = [r for r in rows if r["start"] == ref["start"]]
            self.assertEqual([r["limit_scale"] for r in group], [1, 0.75, 0.5])
            counts = [r["passed"] for r in group]
            self.assertEqual(counts[0], ref["passed"])
            self.assertEqual(counts, sorted(counts, reverse=True))

    def test_viewer(self):
        z, x = surface(64)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(folder)
            demo(x, out)
            result = write_viewer(out, z, x).read_text()
            self.assertNotIn("__DATA__", result)
            self.assertNotIn("https://", result)
            with np.load(out / "adaptive-30.npz") as run:
                good = passed(run["errors"])
                self.assertTrue(good.any() and not good.all())
                self.assertIn(3597, run["rows"])
                self.assertEqual(len(run["positions"]), 30)
