import csv
import tempfile
import unittest
from pathlib import Path

from check_replay import KEYS, compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "ref"
        self.ref.mkdir()
        self.fields = [*KEYS["metrics"], "n", "mae_pm"]
        self.row = ["test", "v0", "own", "all", 4, 0.25]
        self.optional = ["multislice", *self.row[1:]]
        self.save(self.ref, [self.row, self.optional])

    def save(self, folder, data):
        with (folder / "metrics.csv").open("w", newline="") as f:
            csv.writer(f).writerows([self.fields, *data])

    def test_explicit_optional_only(self):
        self.save(self.root, [self.row])
        with self.assertRaises(ValueError):
            compare(self.ref, self.root, "metrics")
        self.assertEqual(
            compare(self.ref, self.root, "metrics", True)["test"], [1, 0, 0, 0]
        )

    def test_bad_rows(self):
        for bad in (
            [self.row] * 2,
            [[*self.row[:-1], "nan"]],
            [[*self.row[:-2], 3, 0.25]],
            [],
        ):
            self.save(self.root, bad)
            with self.assertRaises(ValueError):
                compare(self.ref, self.root, "metrics", True)

    def test_drift(self):
        for x, failures in ((1e-12, 0), (1e-5, 1)):
            self.save(self.root, [self.optional, [*self.row[:-1], 0.25 + x]])
            result = compare(self.ref, self.root, "metrics")
            self.assertEqual(result["test"][:3], [1, 1, failures])


if __name__ == "__main__":
    unittest.main()
