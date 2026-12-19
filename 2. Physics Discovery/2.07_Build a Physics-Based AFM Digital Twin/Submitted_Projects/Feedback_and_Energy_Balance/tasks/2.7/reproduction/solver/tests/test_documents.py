"""Wording and numbers after the strict judge (standard library plus the package): synthetic surfaces are not called real, the default time step is unchanged and the way to energy conservation is written down, no baseline score of 0."""
import json, os, re, sys, unittest
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, ".."); sys.path.insert(0, ROOT)
from afm_twin import Tapping


def read(*p): return open(os.path.join(ROOT, *p)).read()


class TestWording(unittest.TestCase):
    def test_default_time_step_unchanged_and_energy_fix_documented(self):
        self.assertEqual(Tapping().dt_per_period, 256)
        self.assertEqual(Tapping(dt_per_period=1024).dt_per_period, 1024)
        r = read("README.md"); self.assertIn("20 of 25", r); self.assertIn("19 of 25 at first", r); self.assertIn("5 missed (T4, C6, A3, A5, A6)", r)
        e = json.loads(read("results", "checks_energy_posthoc.json")); old = {x["steps_per_period"]: x["conservative_max_abs_Edis"] for x in e["post_hoc_fine_steps_old_kernel"]}
        new = {x["steps_per_period"]: x["conservative_max_abs_Edis"] for x in e["post_hoc_steps_fixed_kernel"]}
        self.assertGreater(old[256], 0.001); self.assertLess(old[1024], 0.001)       # history: old kernel failed at 256
        self.assertLess(new[256], 0.001)                                              # fixed kernel passes at the default
        self.assertEqual(e["original_round2_256_steps"]["pass_"], False)
        s = json.loads(read("results", "summary_pass_fail.json")); self.assertEqual(sorted(k for k, v in s.items() if not v), ["A3", "A5", "A6", "C6", "T4"])
        h = json.loads(read("results", "before_after_energy_fix.json")); self.assertEqual((h["count_before"]["pass_"], h["count_after"]["pass_"]), (19, 20)); self.assertEqual(h["changed_status"], ["T3"])
        self.assertTrue(os.path.exists(os.path.join(ROOT, "results", "before_review_fixes", "summary_pass_fail.json")))    # the first 19 / 6 stays visible

    def test_synthetic_surfaces_not_called_real(self):
        for p in (("README.md",), ("diagnosis", "REPORT2.md")):
            self.assertNotRegex(read(*p), r"(?i)gain (slope )?on a real (image|surface)"); 
        self.assertIn("synthetic particle surface", read("README.md"))
        task = os.path.join(ROOT, "..", ".."); sub = os.path.join(task, "submission")
        if os.path.exists(os.path.join(sub, "submission.json")):
            tex = open(os.path.join(sub, "paper", "main.tex")).read(); sj = json.load(open(os.path.join(sub, "submission.json")))
            self.assertNotIn("@@BASELINE@@", tex); self.assertNotRegex(tex, r"(?i)slope on a real image"); self.assertNotEqual(sj["headline"]["baseline"], 0)
            self.assertEqual(sj["headline"]["baseline"], "not tested"); self.assertNotIn("real image", sj["headline"]["cases"])
            for t in (open(os.path.join(task, "task.json")).read(), open(os.path.join(sub, "REVIEW.md")).read()): self.assertNotRegex(t, r"(?i)on a real image|real surface")


if __name__ == "__main__":
    unittest.main()
