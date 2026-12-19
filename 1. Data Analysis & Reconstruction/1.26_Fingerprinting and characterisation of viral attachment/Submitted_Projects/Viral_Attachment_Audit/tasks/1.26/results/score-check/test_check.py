"""Run with python3 test_check.py from any working directory using its path."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

if __package__:
    from . import check
else:
    import check


class Regression(unittest.TestCase):
    def test_report(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(check.main(), 0)
        rows = json.loads(output.getvalue())
        fields = ("row", "segments", "metric", "mean_of_printed_classes",
                  "forest", "difference_of_printed_scores", "change")
        self.assertEqual([tuple(r[k] for k in fields) for r in rows], [
            ("Simulation → simulation", 2000, "simulation F1", "0.9384925",
             "0.93849", "+0.08374", "+0.08374"),
            ("Simulation → raw wells", 11732, "label agreement", "0.6336450",
             "0.63365", "-0.00793", "-0.00794"),
            ("One well → other well", 11732, "label agreement", "0.7767100",
             "0.77671", "+0.10730", "+0.10730"),
        ])
        self.assertTrue(all(r["jointly_consistent"] for r in rows))
        print(output.getvalue(), end="")

    def test_transcription(self):
        data = check.TABLE.read_bytes()
        for old, new in [(b"2000", b"2001"), (b"-0.00794", b"+0.00794"),
                         (b"0.63365", b"0.63364"), (b"Control", b"Forest")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                check.audit(data.replace(old, new))
        with self.assertRaises(ValueError):
            check.audit(data[:data.rindex(b"\n|")])

    def test_shared_mean(self):
        # The mean can round to 10 only below 9.75. Control plus
        # change requires at least 10. Pairwise checks miss the conflict.
        self.assertFalse(check.consistent(10, 10, 1, [9, 9, 9, 10]))
        self.assertFalse(check.consistent(64158, 63365, 794, [84642, 49781, 84048, 34987]))

    def test_endpoints(self):
        self.assertTrue(check.consistent(10, 10, 0, [10, 10, 12, 12]))
        self.assertFalse(check.consistent(10, 10, 0, [11] * 4))
        self.assertTrue(check.consistent(100000, 0, -100000, [0] * 4))
        self.assertFalse(check.consistent(0, 0, 0, [-1, 0, 0, 0]))


if __name__ == "__main__":
    unittest.main()
