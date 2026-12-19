"""Checks of bondkin.submission: writers round trip and the validator catches each defect.

    scripts/py -m unittest tests.test_submission -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bondkin.submission import (
    SubmissionSpec, archive, validate, write_bonds, write_params,
)

KEYS = {
    "AAA111": pd.DataFrame({"track_id": [1, 1, 1, 2, 2], "frame": [3, 4, 6, 10, 11]}),
    "BBB222": pd.DataFrame({"track_id": [5, 5, 5], "frame": [1, 2, 3]}),
    "CCC333": pd.DataFrame({"track_id": [9, 9, 9, 9], "frame": [7, 8, 9, 10]}),
}
SPEC = SubmissionSpec(
    templates={"data": ["AAA111", "BBB222"], "test": ["CCC333"]},
    n_sites={"AAA111": 6, "BBB222": 18, "CCC333": None},
    load_keys=lambda s, m: KEYS[m],
)


def _params(ids, n_binders=None):
    p = pd.DataFrame({"movie_id": ids, "kon": 0.01, "koff": 0.005, "kdig": 0.002, "D_anchor": 0.5})
    if n_binders is not None:
        p["n_binders"] = n_binders
    return p


def make_valid(folder: Path, *, test_n=None) -> None:
    write_params(folder / "params_data.csv", _params(["BBB222", "AAA111"], [18, 6]),
                 SPEC.templates["data"])
    write_params(folder / "params_test.csv",
                 _params(["CCC333"], None if test_n is None else [test_n]), SPEC.templates["test"])
    for mid, k in KEYS.items():
        b = np.ones(len(k), int)
        write_bonds(folder, mid, k["track_id"], k["frame"], b)


class TestSubmission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        make_valid(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def assertInvalid(self, needle: str):
        rep = validate(self.dir, SPEC)
        self.assertFalse(rep.ok, rep.summary())
        self.assertTrue(any(needle in e for e in rep.errors), rep.summary())

    def _rewrite_bonds(self, mid, track_id, frame, bonds):
        pd.DataFrame({"track_id": track_id, "frame": frame, "bonds": bonds}).to_csv(
            self.dir / "bonds" / f"{mid}.csv", index=False)

    def test_valid_round_trip(self):
        rep = validate(self.dir, SPEC)
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.n_bond_files, 3)
        self.assertEqual(rep.n_bond_rows, 12)
        p = pd.read_csv(self.dir / "params_data.csv")
        self.assertEqual(p["movie_id"].tolist(), ["AAA111", "BBB222"])  # template order
        self.assertEqual(p["n_binders"].tolist(), [6, 18])
        b = pd.read_csv(self.dir / "bonds" / "AAA111.csv")
        self.assertEqual(list(b.columns), ["track_id", "frame", "bonds"])
        self.assertEqual(open(self.dir / "bonds" / "AAA111.csv").readline().strip(),
                         "track_id,frame,bonds")  # no quoting

    def test_unknown_n_is_a_warning(self):
        rep = validate(self.dir, SPEC)
        self.assertTrue(any("CCC333" in w for w in rep.warnings))

    def test_missing_row(self):
        k = KEYS["AAA111"].iloc[:-1]
        self._rewrite_bonds("AAA111", k["track_id"], k["frame"], 1)
        self.assertInvalid("rows")

    def test_wrong_key(self):
        k = KEYS["AAA111"].copy()
        k.loc[2, "frame"] = 5
        self._rewrite_bonds("AAA111", k["track_id"], k["frame"], 1)
        self.assertInvalid("differ from the tracks file")

    def test_zero_bonds(self):
        k = KEYS["AAA111"]
        self._rewrite_bonds("AAA111", k["track_id"], k["frame"], [1, 0, 1, 1, 1])
        self.assertInvalid("outside 1..6")

    def test_seven_at_n6(self):
        k = KEYS["AAA111"]
        self._rewrite_bonds("AAA111", k["track_id"], k["frame"], [1, 7, 1, 1, 1])
        self.assertInvalid("outside 1..6")

    def test_seven_at_n18_is_fine(self):
        k = KEYS["BBB222"]
        self._rewrite_bonds("BBB222", k["track_id"], k["frame"], [7, 12, 18])
        self.assertTrue(validate(self.dir, SPEC).ok)

    def test_declared_n_bounds_test_movies(self):
        make_valid(self.dir, test_n=6)
        k = KEYS["CCC333"]
        self._rewrite_bonds("CCC333", k["track_id"], k["frame"], [1, 2, 7, 1])
        self.assertInvalid("outside 1..6")

    def test_n_binders_against_condition(self):
        p = pd.read_csv(self.dir / "params_data.csv")
        p.loc[0, "n_binders"] = 18
        p.to_csv(self.dir / "params_data.csv", index=False)
        self.assertInvalid("condition has N=6")

    def test_nan_bonds(self):
        k = KEYS["AAA111"]
        self._rewrite_bonds("AAA111", k["track_id"], k["frame"], [1, np.nan, 1, 1, 1])
        self.assertInvalid("missing or not numeric")

    def test_nan_parameter(self):
        p = pd.read_csv(self.dir / "params_test.csv")
        p.loc[0, "kdig"] = np.nan
        p.to_csv(self.dir / "params_test.csv", index=False)
        self.assertInvalid("not finite or < 0")

    def test_negative_parameter(self):
        p = pd.read_csv(self.dir / "params_data.csv")
        p.loc[1, "koff"] = -1e-3
        p.to_csv(self.dir / "params_data.csv", index=False)
        self.assertInvalid("not finite or < 0")

    def test_wrong_order(self):
        p = pd.read_csv(self.dir / "params_data.csv").iloc[::-1]
        p.to_csv(self.dir / "params_data.csv", index=False)
        self.assertInvalid("differ from the template")

    def test_missing_file_and_stray_files(self):
        (self.dir / "bonds" / "BBB222.csv").unlink()
        self.assertInvalid("BBB222.csv: missing")
        make_valid(self.dir)
        pd.DataFrame({"a": [1]}).to_parquet(self.dir / "bonds" / "AAA111.parquet")
        self.assertInvalid("may read instead")

    def test_write_params_needs_every_movie(self):
        with self.assertRaises(ValueError):
            write_params(self.dir / "x.csv", _params(["AAA111"]), ["AAA111", "BBB222"])

    def test_archive(self):
        z = archive(self.dir, self.dir / "arch", {"version": "t"})
        import zipfile
        names = zipfile.ZipFile(z).namelist()
        self.assertIn("submission/params_test.csv", names)
        self.assertIn("submission/bonds/CCC333.csv", names)
        self.assertTrue((self.dir / "arch" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
