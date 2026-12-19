"""Paper Figure 2 uses the Otsu gate's exact purchases on set B."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sem319.figure2 import archived, key, pair, reproduce, schedule
from sem319.files import rows
from sem319.starter_shift2 import upgrades


class TestFigure2(TestCase):
    def setUp(self):
        self.starter = archived("starter_shift2.csv")
        self.decisions = archived("decisions.csv")

    def test_paper_values_and_all_provisional_estimates(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            output = Path(folder)
            pooled = reproduce(output)
            pairs = rows(output / "figure2_pairs.csv")
            summary = rows(output / "figure2_summary.csv")
            svg = (output / "figure2.svg").read_text(encoding="utf-8")
        self.assertEqual(len(pairs), 96)
        self.assertEqual(len({key(r) for r in pairs}), 96)
        self.assertEqual(
            Counter(r["readout"] for r in pairs), {"long_all": 48, "quick_cap": 48}
        )
        self.assertEqual(pooled["dwell"], 518.4)
        self.assertEqual(pooled["worse"], 18)
        self.assertAlmostEqual(pooled["reduction_pct"], 79.77372372)
        expected = [
            ("As-cast", 32, 16, "10.900", "2.730", 22, 9),
            ("Water-quenched", 32, 16, "19.317", "2.569", 32, 8),
            ("Air-cooled", 32, 16, "9.371", "2.708", 24, 7),
            ("Pooled", 96, 48, "13.196", "2.669", 78, 24),
        ]
        for row, (spec, n, long, a, b, wins, flags) in zip(
            summary, expected, strict=True
        ):
            self.assertEqual(row["specimen"], spec)
            self.assertEqual(int(row["windows"]), n)
            self.assertEqual(int(row["long"]), long)
            self.assertEqual(int(row["closer"]), wins)
            self.assertEqual(int(row["provisional"]), flags)
            for column, value in (("starter_mae_pp", a), ("controller_mae_pp", b)):
                self.assertEqual(f"{float(row[column]):.3f}", value)
                self.assertIn(f">{value}</text>", svg)

    def test_gate_uses_stable_ranking_and_never_uses_adaptive_estimates(self):
        self.assertEqual(upgrades([0, 0, 0, 0]), {0, 1})
        orders = schedule(self.starter[::-1])
        charged = Counter(
            (r["specimen"], r["window"]) for r in orders if r["long_scan"]
        )
        self.assertEqual(len(charged), 24)
        self.assertEqual(set(charged.values()), {2})
        alternatives = [
            r for r in self.decisions if r["method"] in ("quick_cap", "long_all")
        ]
        pairs = pair(orders, reversed(alternatives))
        self.assertEqual(pairs, pair(schedule(self.starter), self.decisions))
        # One real regression, on a paid long view of field 708.
        case = next(r for r in pairs if key(r) == (708, "shift2", 1))
        self.assertEqual(case["long_scan"], 707)
        self.assertAlmostEqual(case["improvement_pp"], -6.01410865784)

    def test_wrong_crop_or_purchase_fails(self):
        for changed in (
            {"x": -1},
            {"short_sha256": ""},
            {"long": "0.5"},
            {"risk_pp": 1000},
        ):
            with (
                self.subTest(changed=changed),
                self.assertRaisesRegex(ValueError, "purchase"),
            ):
                schedule([self.starter[0] | changed, *self.starter[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            schedule([self.starter[1], *self.starter[1:]])

    def test_wrong_controller_view_or_denominator_fails(self):
        orders = schedule(self.starter)
        chosen = next(
            r
            for r in self.decisions
            if key(r) == key(orders[0]) and r["method"] == "quick_cap"
        )
        for changed in (
            {"views": "bse_low+se_low"},
            {"cost": 10.3},
            {"reference": 1.0},
        ):
            with (
                self.subTest(changed=changed),
                self.assertRaisesRegex(ValueError, "Unmatched"),
            ):
                pair(
                    orders, [r | changed if r is chosen else r for r in self.decisions]
                )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pair(orders, [*self.decisions, chosen])
        with self.assertRaisesRegex(ValueError, "Expected two"):
            pair(orders, [r for r in self.decisions if r is not chosen])
