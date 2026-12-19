import csv
import unittest
import numpy as np
from compare_interp import METHODS, ROOT, interpolate


class InterpTests(unittest.TestCase):
    def test_exact_knots(self):
        z = np.linspace(0,1,16)**2
        values = np.array([np.sin(12*z),np.exp(-z)])
        for method in METHODS:
            with self.subTest(method=method):
                np.testing.assert_allclose(interpolate(z,values,z,method),values,atol=1e-12)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            interpolate([0,1],[0,1],[0],"unknown")

    def test_reproduces_baseline(self):
        with (ROOT/"reports/interpolation/rmse.csv").open() as f:
            results = {(r["power"],r["method"]):r for r in csv.DictReader(f)}
        self.assertEqual(len(results),12)
        with (ROOT/"reports/classic1024/rmse.csv").open() as f:
            for row in csv.DictReader(f):
                if row["mode"]=="dynamic" and row["xy"]=="8":
                    actual = results[row["power"],row["method"]]
                    for key in ("near_df_Hz","energy_meV"):
                        self.assertAlmostEqual(float(actual[key]),float(row[key]),places=10)
