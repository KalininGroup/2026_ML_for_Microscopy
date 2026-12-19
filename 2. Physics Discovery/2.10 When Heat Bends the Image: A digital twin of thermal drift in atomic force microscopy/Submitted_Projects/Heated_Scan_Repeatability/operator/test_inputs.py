"""Synthetic parser and refusal tests only. No solver, job or hardware calls."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms16 as forms


def parse(text, basis="rise"):
    return forms.parse_series(text.encode("utf-8"), basis)


def settings(*extra):
    return forms.options(["--heater", "synthetic.csv", "--check-only", *extra])


class ParserTests(unittest.TestCase):
    def test_bundled_synthetic_form(self):
        args = forms.options(["--example", "--check-only"])
        series = forms.read_series(args.temperatures, args.basis)
        self.assertTrue(args.example)
        self.assertFalse(args.confirm_calibration)
        self.assertEqual(args.model, "box5")
        self.assertEqual(args.error_mK, 3.)
        self.assertEqual(series.sites, ("SW", "SE", "NW", "NE"))
        self.assertEqual(series.times, tuple(range(515,526)))
        self.assertEqual(forms.blockers(args, series, 256), [])

    def test_subset_and_order(self):
        for sites in (("NE",), ("NE","SW"), ("NW","SW","SE"), ("NW","SE","SW","NE")):
            text = "time_s," + ",".join(x+"_K" for x in sites) + "\n"
            text += "256," + ",".join("0.007" for _ in sites) + "\n"
            series = parse(text)
            self.assertEqual(series.sites, sites)
            self.assertEqual(series.rise_K[0], (.007,)*len(sites))
            self.assertEqual(series.times, (256,))

    def test_cold_subtraction_once(self):
        block = parse("time_s,SE_K,NE_K\n0,293,294\n1,293.125,294.25\n", "cold-row")
        self.assertEqual(block.rise_K, ((0.,0.),(.125,.25)))

    def test_refuse_unknown_or_malformed_channels(self):
        bad = (
            "", "time_s,NE_K\n", "time,NE_K\n0,0\n", "time_s\n0\n",
            "time_s,SE_K,SE_K\n0,0,0\n", "time_s,NE_mK\n0,1\n",
            "time_s,NE_K,SE_K,SW_K,NW_K,E_K\n0,0,0,0,0,0\n",
            "time_s,NE_K\n0,\n", "time_s,NE_K\n0,1,2\n",
            "time_s,NE_K\n0,NaN\n", "time_s,NE_K\n0,inf\n",
            "time_s,NE_K\n1,-1e-9999\n", "time_s,NE_K\n0,no-data\n",
        )
        for row in bad:
            with self.subTest(text=row), self.assertRaises(ValueError):
                parse(row)

    def test_refuse_ambiguous_clocks(self):
        for lines in ("-1,0", "1.25,0", "1,0\n1,0", "1,0\n0,0", "0,0\n2,0"):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                parse("time_s,NE_K\n"+lines+"\n")
        with self.assertRaises(ValueError):
            parse("time_s,NE_K\n128,294.2\n", "cold-row")
        with self.assertRaises(ValueError):
            parse("time_s,NE_K\n0,-.01\n", "cold-row")

    def test_declared_conditions(self):
        q = parse("time_s,NE_K\n256,0.001\n")
        unconfirmed = settings("--model", "box5", "--error-mK", "3")
        self.assertTrue(forms.blockers(unconfirmed, q, 256))
        for missing in ([], ["--model", "nominal"], ["--error-mK", "3"]):
            self.assertTrue(forms.blockers(settings("--confirm-calibration", *missing), q, 256))
        checked = settings("--model", "nominal", "--error-mK", "3", "--confirm-calibration")
        self.assertFalse(forms.blockers(checked, q, 256))
        self.assertTrue(forms.blockers(checked, None, 256))
        self.assertTrue(forms.blockers(checked, q, 257))

    def test_stage_and_error_limits(self):
        args = settings("--model", "box5", "--error-mK", "3", "--confirm-calibration")
        def blocked(text):
            return forms.blockers(args, parse("time_s,stage_rise_K,NE_K\n"+text+"\n"), 1)
        self.assertTrue(blocked("0,0,.05\n1,0,.01"))
        self.assertTrue(blocked("1,0,-.003001"))
        self.assertFalse(blocked("1,0,-.003"))
        self.assertTrue(blocked("0,0,0\n1,.00001,.01"))
        self.assertTrue(blocked("1,0,.01\n2,-1,.01"))

    def test_reject_unsafe_cli_combinations(self):
        bad = (["--example","--confirm-calibration"], ["--example","--temperatures","foo"],
               ["--example","--basis","cold-row"],["--example","--error-mK","-1"],
               ["--example","--error-mK","inf"],["--example","--model","other"],
               ["--example","--tolerance-nm","NaN"],["--example","--tolerance-nm","0"])
        for args in bad:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                forms.options([*args, "--check-only"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
