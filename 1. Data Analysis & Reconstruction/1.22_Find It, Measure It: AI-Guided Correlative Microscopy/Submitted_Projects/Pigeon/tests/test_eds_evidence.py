"""Analytical five-pixel cross and input-integrity checks for native EDS reporting."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_eds_evidence import report, summarize


class TestEdsEvidence(unittest.TestCase):
    def setUp(self):
        self.eds = dict(labels=np.ones((5, 8), int), valid_mask=np.ones((5, 8), bool),
                        low_yield_mask=np.zeros((5, 8), bool))

    def test_denominators_and_thresholds(self):
        self.eds["valid_mask"][2, 4] = False
        self.eds["labels"][2, 5:7] = 0
        row = summarize(self.eds, 5, 2, 1)
        self.assertEqual((row["disk_pixels"], row["valid_spectra"], row["assigned"]), (5, 4, 4))
        self.assertEqual(row["cu_higher_fraction"], 0.5)
        self.assertEqual(row["eds_status"], "higher Cu signal supported")

    def test_low_yield_abstention(self):
        self.eds["low_yield_mask"][:] = True
        row = summarize(self.eds, 5, 2, 1)
        self.assertIsNone(row["cu_higher_fraction"])
        self.assertEqual(row["eds_status"], "unresolved")

    def test_insufficient_assignment_despite_high_fraction(self):
        self.eds["labels"][2, 4:6] = -1
        self.assertEqual(summarize(self.eds, 5, 2, 1)["eds_status"], "unresolved")

    def test_missing_evidence_and_negative_result_differ(self):
        self.eds["labels"][:] = 0
        self.assertEqual(summarize(self.eds, 5, 2, 1)["eds_status"], "below Cu signal criterion")
        self.eds["valid_mask"][:] = False
        self.assertEqual(summarize(self.eds, 5, 2, 1)["eds_status"], "insufficient EDS coverage")

    def test_edge_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.eds, 0, 1, 1)

    def test_plan_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "request_plan.csv").write_text("edited")
            (path / "request_manifest.json").write_text(json.dumps(
                dict(goal="cu_with_relief", frozen_plan_sha256="wrong")))
            with self.assertRaisesRegex(ValueError, "unchanged"):
                report(path, path)
