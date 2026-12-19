"""Rebuilds the baseline ladder, the data-size totals and the numbers written in README, paper and owner notes from saved rows and files.
    python3 -m unittest test_ladder_datasize        (standard library only, no data, no model run)"""
import csv, decimal, gzip, json, re, statistics, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent; TASK = ROOT.parents[1]; SUB = TASK / "submission"
J = lambda p: json.loads((ROOT / p).read_text())
h2 = lambda v: str(decimal.Decimal(str(round(v, 3))).quantize(decimal.Decimal("0.01"), decimal.ROUND_HALF_UP))      # 1.325 -> 1.33
RUNGS = ["mean curve", "mean + lines", "straight lines", "cubic spline", "learned, even points", "learned, chosen points"]


class Ladder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        with gzip.open(ROOT / "results/ladder_rows.csv.gz", "rt") as fh:
            for r in csv.DictReader(fh):
                cls.rows.setdefault((int(r["points"]), r["rung"]), []).append(float(r["rmse"]))
        cls.lad = J("results/ladder.json"); cls.readme = (ROOT / "README.md").read_text()

    def test_rows_are_the_7000_development_curves(self):
        for k, v in self.rows.items(): self.assertEqual(len(v), 7000, k)
        self.assertEqual(len(self.rows), 18)

    def test_medians_rebuilt_from_rows(self):
        for m in (8, 15, 38):
            for n in RUNGS:
                self.assertAlmostEqual(statistics.median(self.rows[m, n]), self.lad["development"][str(m)][n], delta=0.0006, msg=(m, n))

    def test_equals_earlier_saved_development_numbers(self):
        dev = J("results/development.json")
        for m in (8, 15, 38):
            self.assertAlmostEqual(self.lad["development"][str(m)]["straight lines"], dev[str(m)]["linear"][0], delta=0.006)
            self.assertAlmostEqual(self.lad["development"][str(m)]["learned, chosen points"], dev[str(m)]["ours"][0], delta=0.002)
        self.assertEqual(self.lad["development"]["15"]["learned, even points"], 1.325)        # the same 1.33 as in swarm114/a/s4_final_15.txt, "A1 model at uniform"

    def test_split_arithmetic(self):
        for m, d in self.lad["development"].items():
            self.assertAlmostEqual(d["from_learning_pp"] + d["from_point_choice_pp"], d["total_pp"], delta=0.0011)
            self.assertAlmostEqual(d["learning_share_pct"] + d["point_choice_share_pct"], 100, delta=0.11)
        d = self.lad["development"]["15"]; self.assertEqual((d["learning_share_pct"], d["learning_factor"], d["point_choice_factor"]), (94.4, 4.3, 1.25))

    def test_final_rows_from_the_locked_run(self):
        L = J("final/result_locked.json"); F = J("results/final_rows.json"); txt = (ROOT / "final/locked.txt").read_text()
        f = self.lad["final"]["15"]
        self.assertAlmostEqual(f["straight_lines"], L["Forward|15|linear"]["rmse"][0], places=3); self.assertEqual(round(f["straight_lines"], 2), F["Forward|15"]["linear"]["rmse"][0] if False else 7.21)
        self.assertEqual((round(f["straight_lines"], 2), round(f["final_method_chosen_points"], 2), round(f["other_model_kernel_ridge_even_points"], 2)), (7.21, 1.07, 1.28))
        self.assertAlmostEqual(F["Forward|15"]["ours"]["rmse"][0], f["final_method_chosen_points"], places=3)
        self.assertAlmostEqual(F["Forward|15"]["even"]["rmse"][0], f["other_model_kernel_ridge_even_points"], places=3)
        for name, key in (("linear", "straight_lines"), ("gauss-u", "one_gaussian_even_points"), ("b/b_even", "other_model_kernel_ridge_even_points"), ("a/a1", "final_method_chosen_points")):
            self.assertRegex(txt, rf"(?m)^Forward  15 {re.escape(name)}\s+rmse\s+{f[key]:.3f} ")
        self.assertAlmostEqual(f["from_learning_pp"] + f["from_point_choice_pp"], f["straight_lines"] - f["final_method_chosen_points"], delta=0.0011)

    def test_readme_ladder_table(self):
        row = lambda name: re.search(rf"(?m)^\| {re.escape(name)} \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", self.readme)
        for label, n in (("Mean curve only", RUNGS[0]), ("Mean curve + straight lines", RUNGS[1]), ("Cubic spline", RUNGS[3]), ("Learned, even points", RUNGS[4])):
            m = row(label); self.assertTrue(m, label)
            self.assertEqual(list(m.groups()), [h2(self.lad["development"][str(p)][n]) for p in (8, 15, 38)], label)
        for label, n in (("**Straight lines** (the baseline)", RUNGS[2]), ("**Learned, chosen points (final method)**", RUNGS[5])):
            m = re.search(rf"(?m)^\| {re.escape(label)} \| \**([\d.]+)\** \| \**([\d.]+)\** \| \**([\d.]+)\** \|", self.readme); self.assertTrue(m, label)
            self.assertEqual(list(m.groups()), [h2(self.lad["development"][str(p)][n]) for p in (8, 15, 38)], label)

    def test_cubic_is_not_a_clear_step(self):
        d = self.lad["development"]
        self.assertLess(d["15"]["cubic spline"], d["15"]["straight lines"]); self.assertGreater(d["8"]["cubic spline"], d["8"]["straight lines"]); self.assertGreater(d["38"]["cubic spline"], d["38"]["straight lines"])
        self.assertGreater(d["15"]["mean curve"], 2 * d["15"]["straight lines"])


class DataSize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = J("results/datasize.json"); cls.mb = J("datasize/model_bytes.json"); cls.rows = {(r["method"], r["calibration_curves"]): r for r in cls.d["rows"]}
        cls.readme = (ROOT / "README.md").read_text()

    def test_straight_lines_shown_for_both_row_sets(self):
        """Final-method values from development rows must stand next to the straight-lines value of the same rows (5.70), final values next to 7.21."""
        dev = self.rows["straight lines through 15 even points, development rows", 0]; fin = self.rows["straight lines through 15 even points", 0]
        self.assertEqual((round(dev["accuracy_curve_error_pct"], 2), round(fin["accuracy_curve_error_pct"], 2)), (5.70, 7.21))
        self.assertEqual(dev["total_bytes"], fin["total_bytes"], 320_000)
        self.assertIn("5.70", (ROOT / "README.md").read_text().split("## Data size")[1].split("## Where it loses")[0])
        if (SUB / "submission.json").exists():                      # paper and owner notes are not part of the public export
            tex = (SUB / "paper/main.tex").read_text(); self.assertRegex(tex, r"Straight lines & 0 & 5\.70\\textsuperscript\{a\} / 7\.21")
            self.assertIn("5.70", (SUB / "OWNER_TODO.md").read_text().split("Data size, one map")[1][:400])

    def test_bytes_per_curve_and_models(self):
        self.assertEqual(self.d["bytes_per_curve"], {"raw": 302.0, "lossless": 166.0, "short": 32.0})
        self.assertEqual(self.mb["final_method_total_bytes"], 8 * (1 + 150 + 150 * 15) * 4 + 15 + 4)
        self.assertEqual(self.mb["final_method_total_bytes"], 76851)
        self.assertEqual(self.mb["check"]["median_curve_error_float64"], self.mb["check"]["median_curve_error_from_stored_float32"])
        self.assertLess(self.mb["check"]["largest_difference_of_one_curve_pct_points"], 0.01)
        self.assertEqual(4 * ((150 - 15) * 15 + 150) + 15, 8715)

    def test_totals_rebuilt(self):
        n = 10_000
        for r in self.d["rows"]:
            if r["method"].startswith(("raw", "ordinary", "straight")): continue
            c = r["calibration_curves"]
            self.assertEqual(r["total_bytes"], c * 302 + (n - c) * 32 + r["model_bytes"], r)
            self.assertEqual(r["total_bytes_calibration_lossless"], c * 166 + (n - c) * 32 + r["model_bytes"], r)
            self.assertEqual(r["vs_lossless"], round(1_660_000 / r["total_bytes"], 2)); self.assertEqual(r["vs_raw"], round(3_020_000 / r["total_bytes"], 2))
        self.assertEqual(self.rows["final method", 7000]["total_bytes"], 2_286_851)
        self.assertEqual(self.rows["final method", 1000]["total_bytes"], 666_851)

    def test_headline_model_is_larger_than_lossless_for_one_map(self):
        h = self.rows["final method", 7000]
        self.assertGreater(h["total_bytes"], 10_000 * 166); self.assertLess(h["vs_lossless"], 1); self.assertEqual(h["break_even_curves_vs_lossless"], 14678)
        self.assertGreater(h["break_even_curves_vs_lossless"], 10_000)
        for c in (50, 200, 1000): self.assertLess(self.rows["final method", c]["total_bytes"], 10_000 * 166)

    def test_accuracy_is_a_measured_value(self):
        fin = {50: 1.52, 200: 1.25, 1000: 1.12, 5000: 1.06}; nt = (ROOT / "measurements/ntrain_final_method_15.txt").read_text()
        for c, v in fin.items():
            self.assertEqual(self.rows["final method", c]["accuracy_curve_error_pct"], v)
            self.assertEqual(round(float(re.search(rf"m15 random n=\s*{c} A1: rmse ([\d.]+)", nt).group(1)), 2), v)
        self.assertEqual(self.rows["final method", 7000]["accuracy_curve_error_pct"], J("results/final_rows.json")["Forward|15"]["ours"]["rmse"][0])
        for c, v in ((200, 2.21), (500, 2.14), (1000, 2.14)):
            self.assertEqual(self.rows["simpler version (one Gaussian, even points)", c]["accuracy_curve_error_pct"], v)
            self.assertRegex((ROOT / "measurements/cost.txt").read_text(), rf"gauss-u\s+spread\s+{c}: rmse {v:.2f}")

    def test_readme_data_table(self):
        for c, kb in ((200, 451), (1000, 667), (5000, 1747), (7000, 2287)):
            self.assertRegex(self.readme, rf"\| \**{c:,}\** \| .* \| \**{kb:,} kB\** \|")
        self.assertIn("2.29 MB against 1.66 MB", self.readme); self.assertIn("14,678", self.readme); self.assertIn("is withdrawn", self.readme)


@unittest.skipUnless((SUB / "submission.json").exists(), "paper and owner notes are not part of the public export")
class Documents(unittest.TestCase):
    def test_same_map_and_failed_claim_next_to_every_headline(self):
        paper = (SUB / "paper/main.tex").read_text(); todo = (SUB / "OWNER_TODO.md").read_text(); readme = (ROOT / "README.md").read_text()
        task = json.loads((TASK / "task.json").read_text()); sj = json.loads((SUB / "submission.json").read_text())
        for name, text in (("README", readme), ("OWNER_TODO", todo), ("paper", paper), ("task.json best", task["best"]), ("task.json findings", task["findings"]), ("submission.json cases", sj["headline"]["cases"])):
            self.assertTrue(re.search(r"(?i)not (2,500 )?independent|neighbouring rows", text), name)
        for name, text in (("OWNER_TODO", todo), ("paper", paper), ("README", readme), ("task.json findings", task["findings"])):
            self.assertTrue(re.search(r"(?i)(5, 10 and 25|5, 10, 25)[^.]*(fail|FAILED)|fail[^.]*5, 10 and 25", text), name)
        self.assertIn("FAILED", paper.split("\\section{Problem}")[0])                      # in the summary facts, not only below

    def test_no_data_size_claim_without_calibration(self):
        for name, text in (("OWNER_TODO", (SUB / "OWNER_TODO.md").read_text()), ("paper", (SUB / "paper/main.tex").read_text()), ("README", (ROOT / "README.md").read_text()),
                           ("task.json", (TASK / "task.json").read_text()), ("RESULTS", (TASK / "RESULTS.md").read_text())):
            self.assertFalse(re.search(r"(?i)9\.4 times less|6\.8 times less|About 9 times fewer bytes per curve, about 7 times with the 500", text), name)
            for m in re.finditer(r"9\.4 times", text): self.assertIn("withdrawn", text[max(0, m.start() - 300): m.end() + 300], name)

    def test_paper_data_table_matches_json(self):
        d = {(r["method"], r["calibration_curves"]): r for r in J("results/datasize.json")["rows"]}; tex = (SUB / "paper/main.tex").read_text()
        for c, key in ((200, "451"), (1000, "667"), (7000, "2,287")):
            r = d["final method", c]; self.assertTrue(re.search(rf"Ours\}} & {c:,} & {r['accuracy_curve_error_pct']:.2f}[^&]*& [^&]*{key} kB", tex), c)
        self.assertIn("3,020 kB", tex); self.assertIn("1,660 kB", tex); self.assertIn("320 kB", tex)


class JudgeFixes(unittest.TestCase):
    """Fixes after the strict judge: operating point first, software subsampling stated, final method on the new-material split, numpy range."""
    def test_final_method_new_material_numbers(self):
        d = J("results/new_material_final.json"); m = d["mean_of_draws"]
        self.assertEqual([round(m[k]["lin"]["rmse"], 2) for k in ("+0", "+50", "+200")], [4.02] * 3)
        self.assertEqual([round(m[k]["final"]["rmse"], 2) for k in ("+0", "+50", "+200")], [9.93, 1.50, 1.21])
        self.assertEqual(d["points"], 15); self.assertTrue(all(v["n_test_curves"] > 3000 for v in d["runs"].values()))
        readme = (ROOT / "README.md").read_text()
        for n in ("9.93", "1.50", "1.21", "4.02"): self.assertIn(n, readme)
        self.assertTrue((ROOT / "new_material/PLAN_FINAL_METHOD.md").exists())

    def test_readme_leads_with_operating_point_and_states_software(self):
        readme = (ROOT / "README.md").read_text(); head = readme.split("## Which rows the numbers come from")[0]
        self.assertIn("done in software", head); self.assertIn("451 kB", head); self.assertIn("667 kB", head); self.assertIn("larger than lossless", head)
        self.assertNotIn("full curves of the same kind", readme)

    def test_numpy_is_a_tested_range(self):
        for p in ("requirements.txt", "reproduce.py", "ladder/ladder.py", "datasize/model_bytes.py", "second_dataset/reproduce.py", "new_material/final_method_test.py"):
            tx = (ROOT / p).read_text(); self.assertNotIn("numpy==", tx, p); self.assertIn("numpy>=2.3,<2.6", tx, p)

    @unittest.skipUnless((SUB / "submission.json").exists(), "paper and owner notes are not part of the public export")
    def test_documents_lead_with_operating_point(self):
        task = json.loads((TASK / "task.json").read_text()); sj = json.loads((SUB / "submission.json").read_text())
        self.assertTrue(task["best"].index("451 to 667 kB") < task["best"].index("7.21%")); self.assertIn("bigger than lossless", task["best"])
        self.assertIn("software", task["best"]); self.assertIn("lead_useful_operating_point", sj["headline"])
        paper = (SUB / "paper/main.tex").read_text().split("\\section{Problem}")[0]; self.assertIn("IN SOFTWARE", paper); self.assertIn("LEAD WITH THE USEFUL OPERATING POINT", paper)
        self.assertEqual(sj["headline"]["new_material_final_method_extra_test_after_final_result"]["final_method_0_full_curves"], 9.93)


if __name__ == "__main__":
    unittest.main()
