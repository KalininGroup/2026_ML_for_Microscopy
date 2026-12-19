"""Rebuild the stress-test tables and figure from the SAVED summary only (SIMULATION ONLY). No simulation, no final run.

    python3 rebuild.py        (needs numpy-free standard library plus matplotlib for the figure; about 3 s)

Checks that the frozen files still hash to FREEZE.txt, then writes results/tables.md (the three tables of REPORT.md and the
dose series, every number read from results/final_summary.json) and fig_stress.png (fig.py)."""
import hashlib, json, os, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)

h = hashlib.sha256()
for f in ["PLAN.md", "sim.py", "core.py", "stress.py", "analyze.py", "twin.py", "worlds.py", "estimators.py"]: h.update(open(f, "rb").read())
assert h.hexdigest() == open("FREEZE.txt").read().split()[0], "stress files differ from FREEZE.txt"
print("stress files match FREEZE.txt", h.hexdigest()[:16])
for f in ("twin.py", "worlds.py", "estimators.py"):
    assert open(f, "rb").read() == open("../" + f, "rb").read(), f + " differs from the original simulator file"
print("twin.py, worlds.py, estimators.py are identical to the ones of the frozen original test")

S = json.load(open("results/final_summary.json")); names = [c for c in S if not c.startswith("_")]
assert S["_gate"]["valid"] and len(names) == 31 and all(S[c]["n_cases"] == 160 for c in names)
planned, dose = names[:22], names[22:]
ctrl = S[names[0]]
def ci(v, d=1): return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"
words = [S[c]["word"] for c in planned]
counts = {w: words.count(w) for w in ("HOLDS", "DEGRADES", "BREAKS")}
assert counts == {"HOLDS": 17, "DEGRADES": 4, "BREAKS": 1}, counts

L = ["# Stress test tables (rebuilt from results/final_summary.json)", "", "SIMULATION ONLY. Extra test run after the final result; it does not change the headline 108 -> 6.3 nm.", "",
     f"Control: no correction {ci(ctrl['U'])} nm, correction {ci(ctrl['C'])} nm. Calibration: {ctrl['cal_seconds']:.0f} s = {ctrl['cal_seconds'] / 3600:.2f} h once. 160 scans per row (40 instruments x 4 programmes).", "",
     f"Planned cases: {counts['HOLDS']} HOLDS, {counts['DEGRADES']} DEGRADES, {counts['BREAKS']} BREAKS.", "",
     "| Case | Drift left, nm [95% interval] | No correction, nm | Median left | Scans worse than none | Word |", "|---|---:|---:|---:|---:|---|"]
for c in planned + dose:
    v = S[c]; L.append(f"| {c} | {ci(v['C'])} | {v['U'][0]:.1f} | {v['median_remaining'] * 100:.1f} % | {v['share_worse'] * 100:.1f} % | {v['word']} |")
L += ["", "## Against no-calibration alternatives (extra time per scan; re-visit assumed 20 s)", ""]
cols = [names[0]] + [c for c in names if c.split(" ")[0] in ("M2", "W1", "A1", "L1a")]
L += ["| Method | Extra time per scan | " + " | ".join(c.split(" ")[0] for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
L.append("| No correction | 0 s | " + " | ".join(f"{S[c]['U'][0]:.1f}" for c in cols) + " |")
L.append("| Sensor correction (frozen) | 0 s (3.15 h once) | " + " | ".join(f"{S[c]['C'][0]:.1f}" for c in cols) + " |")
for alt in ctrl["alternatives"]:
    L.append(f"| {alt[2:]} | {ctrl['alternatives'][alt]['extra_seconds_per_scan']:.0f} s | " + " | ".join(f"{S[c]['alternatives'][alt]['error'][0]:.2f}" for c in cols) + " |")
L += ["", "Correction against each alternative in the control (mean difference of drift left, nm [95% interval]; BETTER = correction has less drift):", ""]
for alt, v in ctrl["alternatives"].items(): L.append(f"- {alt[2:]}: {ci(v['correction_minus_alt'], 2)} {v['correction_is']}")

# the facts that the paper and RESULTS.md state
lag = {{"Z1a": "5 s", "Z2a": "10 s", "Z3a": "40 s"}[c.split(" ")[0]]: S[c] for c in dose if c.startswith(("Z1a", "Z2a", "Z3a"))}
assert [round(lag[k]["C"][0], 1) for k in ("5 s", "10 s", "40 s")] == [15.8, 31.0, 111.0] and lag["40 s"]["word"] == "BREAKS"
L += ["", "## Facts used in the paper", "",
      "- Sensor 1 lag appearing after calibration: " + "; ".join(f"{k} -> {v['C'][0]:.1f} nm {v['word']}" for k, v in lag.items()) + f"; 20 s -> {S[[c for c in planned if c.startswith('L1a')][0]]['C'][0]:.0f} nm; no correction {ctrl['U'][0]:.0f} nm.",
      "- Realistic physics changes (temperature-dependent links and expansion, radiation, drifting room, warm start, 1D chains): " + ", ".join(f"{c.split(' ')[0]} {S[c]['C'][0]:.1f}" for c in planned if c.split(' ')[0] in ("T1", "T2", "R1", "R2", "M1", "M2", "W1", "W2", "D1", "D2")) + " nm, all HOLDS.",
      f"- All realistic physics together: {S[[c for c in planned if c.startswith('A1')][0]]['C'][0]:.1f} nm DEGRADES; with sensor faults after calibration {S[[c for c in planned if c.startswith('A2')][0]]['C'][0]:.0f} nm."]
open("results/tables.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[:12])); print("wrote results/tables.md")
runpy.run_path("fig.py"); print("wrote fig_stress.png")
