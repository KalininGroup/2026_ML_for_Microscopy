"""Format and overwrite regressions without private records."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from release.submissions import PANELS, task3_bytes, validate_task2, verify_or_create


class Packaging(unittest.TestCase):
    def test_task2_validation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            valid = ["id,theta,eps,w0w1", *(f"fixture-{i:03},1,4,0.8" for i in range(240))]
            path.write_text("\n".join(valid))
            validate_task2(path)
            for replacement in [valid[1], "z,nan,4,0.8", "z,1,4", "z,1,4,0.8,1"]:
                path.write_text("\n".join(valid[:-1] + [replacement]))
                with self.assertRaises(ValueError):
                    validate_task2(path)

    def test_primary_only(self):
        panels = {label: {"reported": 99, "matching": {"primary": {"point": [i, 6, .8]}}}
                  for i, label in enumerate(PANELS.values())}
        header, *rows = csv.reader(task3_bytes(panels).decode().splitlines())
        self.assertEqual(header, ["dataset", "panel", "theta", "eps", "w0w1"])
        self.assertEqual(rows, [[*key, str(i), "6", "0.8"] for i, key in enumerate(PANELS)])
        panels["Oh"]["matching"]["primary"]["point"][0] = float("nan")
        with self.assertRaises(ValueError):
            task3_bytes(panels)
        del panels["Oh"]
        with self.assertRaises(ValueError):
            task3_bytes(panels)

    def test_never_overwrite(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            with self.assertRaises(FileNotFoundError):
                verify_or_create(path, b"original", False)
            verify_or_create(path, b"original", True)
            with self.assertRaises(ValueError):
                verify_or_create(path, b"changed", True)
            self.assertEqual(path.read_bytes(), b"original")
            link = path.with_suffix(".link")
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                verify_or_create(link, b"original", True)
