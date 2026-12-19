"""Numbers and commands in the 2.10 package match the saved results.  python3 test_package.py   (standard library only, no simulation, no final run)"""
import hashlib, json, re, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent; TASK = HERE.parents[1] if (HERE.parents[1] / "task.json").exists() else HERE; SUB = TASK / "submission"
FULL = (SUB / "submission.json").exists()            # False in the public export, which has no paper and no task records
J = lambda p: json.loads((HERE / p).read_text()); T = lambda p: (HERE / p).read_text()
S = J("stress/results/final_summary.json"); NAMES = [c for c in S if not c.startswith("_")]
case = lambda prefix: S[next(c for c in NAMES if c.startswith(prefix))]


class Stress(unittest.TestCase):
    def test_frozen_files_and_no_final_rerun(self):
        h = hashlib.sha256()
        for f in ["PLAN.md", "sim.py", "core.py", "stress.py", "analyze.py", "twin.py", "worlds.py", "estimators.py"]: h.update((HERE / "stress" / f).read_bytes())
        self.assertEqual(h.hexdigest(), T("stress/FREEZE.txt").split()[0])
        for f in ("twin.py", "worlds.py", "estimators.py"): self.assertEqual((HERE / "stress" / f).read_bytes(), (HERE / f).read_bytes(), f)
        self.assertFalse((HERE / "stress/results/final_cases.csv").exists())          # the final run is never repeated in the package

    def test_headline_replay_and_counts(self):
        r = J("stress/results/repro.json"); self.assertLess(r["max_abs_gap_to_swarm210_nm"], 1e-8)
        self.assertEqual((round(r["uncorrected_mean_ci"][0], 1), round(r["corrected_mean_ci"][0], 2)), (108.0, 6.31))
        L = J("results/final_summary.json")["levels_D3_nm"]["temperature|hold early"]
        self.assertEqual((round(L["none"]["mean"], 1), round(L["bank V3"]["mean"], 1)), (108.0, 6.3))
        w = [S[c]["word"] for c in NAMES[:22]]; self.assertEqual((w.count("HOLDS"), w.count("DEGRADES"), w.count("BREAKS")), (17, 4, 1))
        self.assertTrue(S["_gate"]["valid"]); self.assertTrue(all(S[c]["n_cases"] == 160 for c in NAMES))

    def test_lag_after_calibration_and_loss_to_revisits(self):
        lag = [(round(case(k)["C"][0], 1), case(k)["word"]) for k in ("Z1a", "Z2a", "Z3a")]
        self.assertEqual(lag, [(15.8, "DEGRADES"), (31.0, "DEGRADES"), (111.0, "BREAKS")])
        self.assertEqual(round(case("L1a")["C"][0]), 61); self.assertEqual(case("L2a")["word"], "BREAKS"); self.assertGreater(case("L2a")["C"][0], case("L2a")["U"][0])
        c0 = S[NAMES[0]]; self.assertAlmostEqual(c0["cal_seconds"] / 3600, 3.15, places=2)
        a = c0["alternatives"]; self.assertEqual(a["d re-visits every 64 s, after scan"]["correction_is"], "WORSE"); self.assertEqual(a["g wait 10 min + 2 re-visits, straight line"]["correction_is"], "WORSE")
        self.assertEqual(a["a wait 10 min"]["correction_is"], "BETTER")
        self.assertEqual((round(a["d re-visits every 64 s, after scan"]["error"][0], 2), round(a["g wait 10 min + 2 re-visits, straight line"]["error"][0], 2)), (2.05, 1.22))
        for k in ("T1", "T2", "R1", "R2", "M1", "M2", "W1", "W2", "D1", "D2"): self.assertEqual(case(k)["word"], "HOLDS", k)


class Documents(unittest.TestCase):
    def test_numbers_in_documents(self):
        docs = {"README": T("README.md"), "stress README": T("stress/README.md")}
        if FULL: docs.update({"paper": (SUB / "paper/main.tex").read_text(), "task.json": (TASK / "task.json").read_text()})
        for name, tx in docs.items():
            for n in ("15.8", "111", "3.15", "108", "6.3"): self.assertIn(n, tx, (name, n))
        for name, tx in docs.items():
            if name != "stress README": [self.assertIn(n, tx, (name, n)) for n in ("2.05", "1.22", "157")]
        self.assertIn("17 HOLDS", docs["stress README"])
        if FULL: self.assertRegex(docs["paper"], r"17 hold")

    def test_one_entry_command(self):
        for p in (HERE / "README.md", HERE / "stress/README.md") + ((TASK / "README.md", TASK / "RESULTS.md", TASK / "task.json") if FULL else ()):
            tx = p.read_text(); self.assertNotIn("uv run run_all.py", tx, p.name); self.assertNotIn("python3 run_all.py", tx, p.name)
            if p.name != "RESULTS.md": self.assertIn("uv run reproduce.py", tx, p.name)

    def test_notebook_has_saved_outputs_without_errors(self):
        nb = J("notebooks/01_thermal_drift_twin.ipynb"); code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code), 8)
        for c in code:
            self.assertTrue(c["outputs"]); self.assertFalse([o for o in c["outputs"] if o["output_type"] == "error"])
        out = "".join("".join(o.get("text", "")) for c in code for o in c["outputs"])
        for s in ("+87", "+182", "108.0", "BREAKS", "3.15"): self.assertIn(s, out)
        self.assertTrue(any("image/png" in o.get("data", {}) for c in code for o in c["outputs"]))

    def test_assumptions_stated(self):
        texts = [T("README.md")] + ([(SUB / "paper/main.tex").read_text(), (TASK / "task.json").read_text()] if FULL else [])
        for tx in texts:
            self.assertRegex(tx, r"(?i)assumed round")
            self.assertIn("30", tx)


class Judge(unittest.TestCase):
    """Fixes after the strict judge: the live re-visit number is no headline and its assumptions are written next to it; the offset claim has its scope."""
    def test_live_revisit_number_has_assumptions_and_is_no_headline(self):
        r = T("README.md"); self.assertIn("no scan time", r); self.assertIn("up to 1 s", r)
        if FULL:
            for p in ("README.md", "RESULTS.md", "task.json"):
                tx = (TASK / p).read_text(); self.assertNotIn("live: 1.9", tx, p)
            tx = (SUB / "paper/main.tex").read_text(); self.assertRegex(tx, r"zero re-visit time|costs no scan time"); self.assertIn("look-ahead", tx)
            self.assertIn("assumptions", json.loads((SUB / "submission.json").read_text())["headline"]["sensors_plus_revisits_live"])

    def test_constant_offset_claim_has_scope(self):
        r = T("README.md"); self.assertNotIn("does no harm.", r); self.assertIn("10.7", r); self.assertIn("relative to the scan start", r)
        self.assertEqual(round(case("O1a")["C"][0], 1), 6.0)


if __name__ == "__main__":
    unittest.main()
