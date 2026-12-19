"""Synthetic CSV and refusal checks. No cooling solver or trial is imported."""
import sys
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import observed


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.k = Path(self.temp.name)/"knots.csv"
        self.t = Path(self.temp.name)/"ticks.csv"
        self.k.write_text("time_s,stage_rise_K\n0,0\n1,2\n2,0\n", encoding="utf-8")
        self.header = ",".join(observed.HEADER)+"\n"
        self.prefix = "2,0,.01,.02,.03,.04\n3,0,.01,.02,.03,.04\n"
        self.t.write_text(self.header+self.prefix, encoding="utf-8")

    def parse(self, **kw):
        return observed.prepare_arrays(self.k, self.t, error_mK=1, **kw)

    def test_alignment_and_units(self):
        data = self.parse()
        self.assertEqual(data.end_s, 2)
        self.assertEqual(data.through_s, 1)
        self.assertEqual(data.error_K, .001)
        self.assertEqual(data.readings.shape, (2,4))
        self.assertFalse(data.readings.flags.writeable)

    def test_future_rows_are_excluded(self):
        first = self.parse(through_s=0)
        self.t.write_text(self.header + self.prefix + "malformed,unreleased\n", encoding="utf-8")
        self.assertEqual(first.prefix_sha256, self.parse(through_s=0).prefix_sha256)
        self.assertEqual(self.parse(through_s=1).through_s, 1)
        with self.assertRaises(ValueError):
            self.parse()

    def test_baseline(self):
        rows = "0,0,293,292,291,290\n1,2,294,293,292,291\n2,0,293.5,293,292,291\n"
        self.t.write_text(self.header+rows, encoding="utf-8")
        data = self.parse(basis="cold-row")
        self.assertEqual(data.readings.tolist(), [[.5,1.,1.,1.]])
        self.assertEqual(data.baseline.tolist(), [0.]*4)

    def test_reject_incomplete_or_wrong_channels(self):
        for text in (self.prefix.splitlines(keepends=True)[1], self.prefix.replace("3,0,", "4,0,"),
                     self.prefix.replace("3,0,", "3,.001,"),
                     self.prefix.replace(".04","nan"),
                     self.prefix.replace(".02","-.0011")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.t.write_text(self.header+text, encoding="utf-8")
                self.parse()
        self.t.write_text(self.header.replace("SW_K,SE_K", "SE_K,SW_K")+self.prefix, encoding="utf-8")
        with self.assertRaises(ValueError):
            self.parse()

    def test_unavailable_waits(self):
        for n in (-1,2,1801):
            with self.subTest(time=n), self.assertRaises(ValueError):
                self.parse(through_s=n)
        with self.assertRaises(ValueError):
            self.parse(basis="cold-row")

    def test_incompatible_heater(self):
        for rows in ("0,0\n1,-1\n2,0\n","0,0\n1,2\n2,1\n","0,0\n0,1\n2,0\n"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.k.write_text("time_s,stage_rise_K\n"+rows, encoding="utf-8")
                self.parse()

    def test_no_confirmation_no_action(self):
        complete = dict(confirm_calibration=True, confirm_frame=True,
                        confirm_history=True, error_mK=1.)
        for key in complete:
            missing = {k:v for k,v in complete.items() if k!=key}
            result, history = observed.assess(self.k, self.t, **missing)
            self.assertEqual(result["status"],"WITHHOLD")
            self.assertFalse(result["action_flag"])
            self.assertEqual(history,[])

    def tearDown(self):
        self.assertFalse(set(sys.modules).intersection({"guard16","rescan15","physics","trial"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
