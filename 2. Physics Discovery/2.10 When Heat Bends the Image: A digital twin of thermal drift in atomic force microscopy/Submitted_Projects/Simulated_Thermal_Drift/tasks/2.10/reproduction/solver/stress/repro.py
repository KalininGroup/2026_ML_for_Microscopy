"""STEP 1. Replay of the ORIGINAL swarm210 setting with the original, unchanged simulator (twin.simulate).
Same seed as the original frozen final test (taken from ../FREEZE.txt), 40 instruments, 3 calibration runs (recipe V3), the 4
temperature programmes, scan at the start of the hold.  This is a replay of the old run, not a new test; nothing is tuned.
In the package it is compared (a) case by case with results/repro_cases.csv, the rows saved when the replay was first made (that run was
compared with all 160 x 2 cases of the original final test: largest gap 6.9e-10 nm, saved in results/repro.json), and (b) with the levels
in ../results/final_summary.json.  The 14 MB case file of the original test is not part of the package.
Writes only out/repro_rerun.json (not tracked)."""
import csv, json, os, sys, numpy as np
from core import *
from twin import simulate

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
SAVED = "results/repro_cases.csv"
seed = int(open("../FREEZE.txt").read().split()[0][:12], 16)
TP, XP, YP = raster(64, SCAN_S)
sim = lambda p, pr, seed=0, run_id=None: simulate(p, pr, seed=seed)
rows = []
for w in range(40):
    rng = np.random.default_rng([seed, w])
    p, extra = make_world(rng)
    cal = calibration_v3(p, rng, sim)
    q = remount(p, rng)
    model = Linear(f_bank, cal["V3"], CFG)
    for j, T in enumerate(tests_temperature(q, rng, sim)):
        for r in score_world(T, model, TP, phases=("hold early",)):
            rows.append(dict(world=w, prog=j, **r))
old = {}
for r in csv.DictReader(open(SAVED)):
    old[(int(r["world"]), int(r["prog"]), r["arm"])] = float(r["D3"])
gap = max(abs(old[(r["world"], r["prog"], r["arm"])] - r["D3"]) for r in rows)
def level(arm):
    v = {}
    for r in rows:
        if r["arm"] == arm: v.setdefault(r["world"], []).append(r["D3"])
    m = np.array([np.mean(x) for x in v.values()])
    bs = m[np.random.default_rng(0).integers(0, len(m), (20000, len(m)))].mean(1)
    return float(m.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
LV = json.load(open("../results/final_summary.json"))["levels_D3_nm"]["temperature|hold early"]
out = dict(seed=seed, n_cases=len(rows) // 2, max_abs_gap_to_saved_replay_nm=gap,
           uncorrected_mean_ci=level("none"), corrected_mean_ci=level("bank V3"),
           original_final_summary=dict(uncorrected=LV["none"]["mean"], corrected=LV["bank V3"]["mean"]))
assert gap < 1e-6 and abs(out["uncorrected_mean_ci"][0] - LV["none"]["mean"]) < 0.01 and abs(out["corrected_mean_ci"][0] - LV["bank V3"]["mean"]) < 0.01, out
os.makedirs("out", exist_ok=True); json.dump(out, open("out/repro_rerun.json", "w"), indent=1)
print(json.dumps(out, indent=1)); print("replay matches the saved replay and the original final summary")
