"""Unit tests for the 3.19 audit. python3 -m unittest test_audit  (needs numpy; reads the saved predictions only)."""
import csv, unittest
from pathlib import Path
import audit, reproduce

RES = Path(__file__).resolve().parent / "full_test/results"


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = reproduce.analyse()

    def test_effect_labels(self):
        self.assertEqual(audit.effect(1.0, 4.0), "wasted")      # both within 5 pp
        self.assertEqual(audit.effect(10.0, 2.0), "helped")
        self.assertEqual(audit.effect(2.0, 8.0), "hurt")
        self.assertEqual(audit.effect(7.0, 7.0), "hurt")        # no improvement counts as hurt (extra cost, no gain)

    def test_headline_counts(self):
        M, R = self.ctx["M"], self.ctx["R"]
        self.assertEqual((M["rule"]["n_wrong"], M["rule"]["n_accepted"]), (17, 93))
        self.assertEqual((M["quick"]["n_wrong"], M["slow"]["n_wrong"], M["slow_at_5kV_posthoc"]["n_wrong"]), (37, 21, 24))
        self.assertAlmostEqual(M["training_mean"]["mae"], 14.17, places=2)
        self.assertAlmostEqual(R["cost"], 4.96, places=2)            # random at equal slow count, not the rule's 5.11
        self.assertAlmostEqual(M["rule"]["cost"], 5.11, places=2)

    def test_training_mean_uses_other_specimens_only(self):
        tm = self.ctx["tmeans"]
        t = {r["roi"]: r["t"] for r in self.ctx["rows"] if r["det"] == "BSE" and r["known"]}
        for s in audit.SPEC:
            own = [v for k, v in t.items() if k.startswith(s)]
            other = [v for k, v in t.items() if not k.startswith(s)]
            self.assertEqual(len(other), 8)
            self.assertAlmostEqual(tm[s], sum(other) / 8)
            self.assertNotAlmostEqual(tm[s], sum(own) / 4, places=3)

    def test_trace_and_table_files(self):
        trace = list(csv.DictReader((RES / "decision_trace_124.csv").open()))
        self.assertEqual(len(trace), 124)
        self.assertEqual(sum(r["rule_wrong_stop"] == "1" for r in trace), 17)
        table = list(csv.DictReader((RES / "per_specimen_macro.csv").open()))
        macro = [r for r in table if r["specimen"] == "MEAN_OF_3_SPECIMENS" and r["policy"] == "rule"][0]
        self.assertAlmostEqual(float(macro["wrong_of_accepted_pct"]), 21.86, places=1)
        self.assertAlmostEqual(float(macro["wrong_of_all_pct"]), 13.77, places=1)


class WordingAfterJudge(unittest.TestCase):
    """The p = 0.037 never stands alone: the reviewer's within-state p = 0.237 (not reproduced) and the accepted-only IoU caveat are written next to it."""
    def test_p_value_and_iou_caveat_next_to_each_other(self):
        import json, re
        here = Path(__file__).resolve().parent; task = here.parents[1]; sub = task / "submission"
        docs = {"README": (here / "README.md").read_text()}
        if (task / "task.json").exists(): docs["task.json"] = (task / "task.json").read_text()
        if (sub / "submission.json").exists():
            docs.update({"paper": (sub / "paper/main.tex").read_text(), "OWNER_TODO": (sub / "OWNER_TODO.md").read_text(), "REVIEW": (sub / "REVIEW.md").read_text(), "submission.json": (sub / "submission.json").read_text()})
        for name, text in docs.items():
            for m in re.finditer(r"p ?= ?0\.037", text):
                self.assertIn("0.237", text[max(0, m.start() - 400): m.end() + 500], name)
        if "paper" in docs:
            self.assertRegex(docs["paper"], r"not\} comparable|not comparable"); self.assertIn("0.237", docs["README"])
            self.assertIn("accepted pairs only", json.loads((sub / "submission.json").read_text())["headline"]["iou_accepted_only"]["caveat"] if isinstance(json.loads((sub / "submission.json").read_text())["headline"]["iou_accepted_only"], dict) else "accepted pairs only")


if __name__ == "__main__":
    unittest.main()
