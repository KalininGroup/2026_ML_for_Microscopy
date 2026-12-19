import csv
import tempfile
import unittest
from pathlib import Path

from inspect_ranks import METHODS, report, summarize


class InspectRanksTests(unittest.TestCase):
    def test_equal_gap_at_review_boundary(self):
        observations = [(0.0, 0.5, 1), (0.0, 1, 0), (0.3, 0, 1)]
        result = summarize(observations, 1 / 3)
        self.assertEqual(result["review_budget"], 1)
        self.assertEqual(result["priority_expected_errors_caught"], 0.75)
        self.assertEqual(result["random_expected_errors_caught"], 0.5)

    def test_grouped_report_and_top_two_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            ranking = Path(directory) / "ranking.csv"
            key = Path(directory) / "key.csv"
            with ranking.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image_id", "batch", "bits", "label", *METHODS, "components"])
                for label, score in zip("ABCD", (1, 0.5, 0.5, 0)):
                    writer.writerow(["image", "batch_01", 16, label, score, score, score, "ABCD".index(label)])
            key.write_text("image_id,A,B,C,D\nimage,model_1,model_2,proofread,model_3\n")
            rows = list(report(ranking, key, 0.2))
            self.assertEqual(len(rows), 9)
            self.assertEqual({row["group"] for row in rows}, {"all", "batch", "bits"})
            self.assertTrue(all(row["top_two_guaranteed_hits"] == 0 for row in rows))
            self.assertTrue(all(row["top_two_expected_hits"] == 0.5 for row in rows))

            exploratory = list(report(ranking, key, 0.2, exploratory=True))
            overall = {row["method"]: row for row in exploratory if row["group"] == "all"}
            self.assertEqual(overall["lowest_peer"]["top_two_expected_hits"], 0.5)
            self.assertEqual(overall["fewest_components"]["top_two_expected_hits"], 0)


if __name__ == "__main__":
    unittest.main()
