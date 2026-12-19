"""Offline tests for the authorized submission path using synthetic inputs."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.protocol import pack, predict, write_csv
from evaluation.run import configuration
from scripts.blind import COUNT, HEADER, check_ids, load_maps, reserve, validate_csv
from scripts.frozen_a4 import ARTIFACT, SPEC
from src.synthetic import training


class Submission(unittest.TestCase):
    def test_csv_and_reject_corruption(self):
        ids = [f"fixture-{i:03}" for i in reversed(range(COUNT))]
        rows = [dict(theta=1 + i / 1000, eps=7, w0w1=0.8) for i in range(COUNT)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.csv"
            write_csv(path, rows, ids)
            validate_csv(path, rows, ids, ids)
            with path.open(newline="") as f:
                lines = list(csv.reader(f))
            self.assertEqual(lines[0], list(HEADER))
            bad = [
                lines[:-1],
                lines + [lines[-1]],
                lines[:-1] + [lines[-2]],
                lines[:-1] + [["wrong-id", *lines[-1][1:]]],
                lines[:-1] + [[lines[-1][0], "nan", *lines[-1][2:]]],
                lines[:-1] + [[*lines[-1], "0"]],
                [list(HEADER) + ["theta_sigma"], *lines[1:]],
            ]
            for i, contents in enumerate(bad):
                with self.subTest(case=i):
                    with path.open("w", newline="") as f:
                        csv.writer(f).writerows(contents)
                    with self.assertRaises(ValueError):
                        validate_csv(path, rows, ids, ids)
            with self.assertRaises(ValueError):
                validate_csv(path, rows, ids, ["extra", *ids[1:]])
            with self.assertRaises(ValueError):
                check_ids([ids[1], *ids[1:]])
            with self.assertRaises(ValueError):
                validate_csv(path, [dict(r, theta=float("inf")) for r in rows], ids, ids)
            sigmas = dict(theta_sigma=0, eps_sigma=0, w0w1_sigma=0)
            with self.assertRaises(ValueError):
                validate_csv(path, [dict(r, **sigmas) for r in rows], ids, ids)

    def test_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "submission"
            folder.mkdir()
            (folder / ".gitkeep").touch()
            self.assertEqual(reserve(folder).stat().st_mode & 0o777, 0o700)
            with self.assertRaises(FileExistsError):
                reserve(folder)

    @unittest.skipUnless(ARTIFACT.is_file(), "Build the frozen artifact to test the real worker")
    def test_frozen_worker_and_order(self):
        ids = [f"private-fixture-{i}" for i in range(240)]
        samples = [training(i)[0] for i in range(3)]
        config = configuration(SPEC)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, pid in enumerate(ids):
                (root / pid).mkdir()
                for key, values in samples[i % len(samples)].items():
                    np.save(root / pid / f"{key}.npy", values, allow_pickle=False)
                (root / pid / "meta.json").write_text("not JSON")
            maps = load_maps(root, ids)
            for name, shuffle in (("forward", lambda order: None), ("reverse", list.reverse)):
                with patch("evaluation.protocol.secrets.SystemRandom.shuffle", side_effect=shuffle):
                    order, payload, _ = pack(maps)
                self.assertNotIn(b"private-fixture", payload)
                rows = predict("a4", config, payload)
                path = root / f"{name}.csv"
                write_csv(path, rows, order)
                validate_csv(path, rows, order, ids)
            self.assertEqual((root / "forward.csv").read_bytes(), (root / "reverse.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
