"""Integration checks with the frozen observations and independent references."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from sem319.__main__ import run
from sem319.dataset import LONG, QUICK, SE, fields, locations, prices
from sem319.files import read_json, rows
from sem319.observations import Ledger
from sem319.pixels import support
from sem319.readouts import occupancy, threshold
from sem319.scoring import score, summarize


class TestReadouts(TestCase):
    def test_tied_scores_fill_the_requested_area_in_row_order(self):
        values = np.array([[3.0, 1.0, 1.0], [1.0, 3.0, 1.0]])
        mask = support(values, 0.5)
        np.testing.assert_array_equal(mask, [[True, True, False], [False, True, False]])
        self.assertFalse(support(values, 0).any())
        self.assertTrue(support(values, 1).all())

    def test_constant_logits_and_invalid_occupancy(self):
        self.assertIsNone(threshold(np.ones((64, 64))))
        self.assertTrue(occupancy(np.ones((64, 64)), np.zeros((64, 64)))["uniform"])
        with self.assertRaises(ValueError):
            occupancy(np.full((64, 64), np.nan), np.zeros((64, 64)))

    def test_ledgers_block_unpaid_maps_and_multiple_extras(self):
        costs = {QUICK: 0.3, SE: 0.3, LONG: 10.0}
        ledger = Ledger(None, costs, 10.5)
        with self.assertRaisesRegex(ValueError, "order"):
            ledger.acquire(SE)
        ledger.acquire(QUICK)
        with self.assertRaisesRegex(ValueError, "Unpaid"):
            ledger.array("long", "fixed")
        ledger.acquire(SE)
        with self.assertRaisesRegex(ValueError, "order"):
            ledger.acquire(LONG)
        short = Ledger(None, costs, 0.5)
        short.acquire(QUICK)
        with self.assertRaisesRegex(ValueError, "budget"):
            short.acquire(SE)
        self.assertAlmostEqual(short.cost, 0.3)

    def test_empty_issued_set_has_no_error_rate(self):
        result = summarize(
            [
                {
                    "accepted": 0,
                    "state": "flag",
                    "error_pp": 6.0,
                    "iou": 0.4,
                    "cost": 0.3,
                    "encodes": 2,
                    "views": QUICK,
                }
            ]
        )
        self.assertIsNone(result["issued_mae_pp"])
        self.assertIsNone(result["wrong_reported"])
        self.assertEqual((result["full_mae_pp"], result["se"]), (6.0, 0))


class TestReplay(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.enterContext(redirect_stdout(StringIO()))

    def test_inventory(self):
        regions = fields()
        self.assertEqual(len({r["specimen"] for r in regions}), 3)
        self.assertEqual(sum(len(locations(r)) for r in regions), 588)
        self.assertTrue(all(prices(r)[LONG] == 10 for r in regions))

    def test_default_orders_are_sealed_before_scoring(self):
        with patch("sem319.scoring.target_layer", side_effect=AssertionError):
            run(self.output, predictions_only=True)
        self.assertFalse((self.output / "outcomes.csv").exists())
        self.assertFalse((self.output / "controls.csv").exists())
        orders = rows(self.output / "trace.csv")
        self.assertEqual(len(orders), 12)
        self.assertNotIn("reference", orders[0])
        self.assertEqual(
            {r["scan"] for r in orders if r["views"] == QUICK + "+" + SE},
            {"636", "708"},
        )
        with (self.output / "trace.csv").open("a") as stream:
            stream.write("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            score(self.output)
        with self.assertRaises(FileExistsError):
            run(self.output)

    def test_budget_controls(self):
        for cap, reports, checks in ((0.5, 10, 0), (1.0, 12, 2)):
            folder = run(self.output / str(cap), budget=cap, compare=True)
            self.assertTrue(
                all(float(r["cost"]) <= cap for r in rows(folder / "outcomes.csv"))
            )
            record = rows(folder / "metrics.csv")[0]
            self.assertEqual(
                (int(record["reports"]), int(record["se"])), (reports, checks)
            )
            self.assertAlmostEqual(float(record["full_mae_pp"]), 1.46337449537)

    def test_reference_centres_and_708_mask(self):
        run(self.output, verify_results=True)
        summary = read_json(self.output / "verified.json")
        self.assertEqual(summary["decisions"], 72)
        self.assertEqual(summary["masks"]["changed"], 2)
        self.assertAlmostEqual(summary["masks"]["current_iou"], 0.8439673803)
        total = rows(self.output / "metrics.csv")[0]
        self.assertEqual(
            (total["se"], total["long"], total["encodes"]), ("2", "0", "28")
        )
        self.assertEqual(float(total["cost"]), 5.4)
        self.assertAlmostEqual(float(total["issued_mae_pp"]), 1.46337449537)
