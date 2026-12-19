"""Run with python3 test_check.py from the package or use its relative path."""
from fractions import Fraction
import json
import unittest
from check import check_report, parse, REPORT


class ReportTest(unittest.TestCase):
    def test_one_weight_vector_can_explain_all_rows(self):
        # A feasibility witness from independent review. Actual weights are unknown.
        weights = tuple(map(Fraction, ['31081/99005', '517623/1584080', '569161/1584080']))
        self.assertEqual(sum(weights), 1)
        self.assertGreater(min(weights), 0)
        pools = []
        for _, row in parse(REPORT.read_text(encoding="utf-8")):
            a, b, c, printed, change, _ = map(Fraction, row)
            pools.append(sum(w*x for w, x in zip(weights, (a, b, c))))
            self.assertLess(abs(pools[-1] - printed), Fraction(1, 200000))
            self.assertLess(abs(pools[-1] - pools[0] - change), Fraction(1, 200000))

    def test_printed_table(self):
        report = check_report()
        rows = report["rows"]
        self.assertEqual([r["reported_pool"] for r in rows],
                         ["0.37375", "0.42118", "0.45343", "0.46674"])
        changes = ["+0.00000", "+0.04743", "+0.07968", "+0.09299"]
        self.assertEqual([r["reported_change"] for r in rows], changes)
        self.assertEqual([r["printed_difference"] for r in rows], changes)
        self.assertEqual([r["change_pp"] for r in rows],
                         ["+0.000", "+4.743", "+7.968", "+9.299"])
        self.assertEqual([r["equal_mean"] for r in rows],
                         ["0.37602000", "0.42363667", "0.45465667", "0.46697000"])
        self.assertEqual([r["pool_minus_equal_mean"] for r in rows],
                         ["-0.00227000", "-0.00245667", "-0.00122667", "-0.00023000"])
        self.assertTrue(all(r["change_check"] == "exact" and
                            not r["equal_mean_possible_after_rounding"] for r in rows))
        self.assertEqual([r["printed_mae_difference"] for r in rows],
                         ["+0.00000", "-0.12877", "-0.17998", "-0.21548"])
        self.assertEqual(report["baseline_interval"], ["0.373745", "0.373755"])
        if __name__ == "__main__":
            print(json.dumps(report))


if __name__ == "__main__":
    unittest.main()
