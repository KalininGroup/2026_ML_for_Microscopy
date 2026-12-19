import csv
import unittest
import numpy as np
from dwell_sweep import BUDGETS, HEIGHTS, OUT, design


class DwellTests(unittest.TestCase):
    def test_budgets(self):
        for seconds in BUDGETS:
            for nz in HEIGHTS:
                axes,dwell = design(seconds,nz,([0,19.9],[0,19.9],[0,30]))
                self.assertAlmostEqual(dwell*np.prod(list(map(len,axes))),seconds)
                self.assertTrue(np.all(np.diff(axes[2])>0))
                self.assertEqual(axes[2][-1],30)

    def test_reproduces_previous_report(self):
        with (OUT/"rmse.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),len(BUDGETS)*len(HEIGHTS))
        new = next(r for r in rows if r["nz"]=="16" and r["budget_s"]=="51.2")
        with (OUT.parent/"classic1024"/"rmse.csv").open() as f:
            ref = next(r for r in csv.DictReader(f) if r["mode"]=="dynamic" and
                       r["xy"]=="8" and r["power"]=="2" and r["method"]=="pchip")
        for name in ("near_df_Hz","df_Hz","force_pN","energy_meV"):
            self.assertAlmostEqual(float(new[name]),float(ref[name]),places=6)
