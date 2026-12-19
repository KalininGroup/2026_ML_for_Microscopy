"""Challenge 5 (task 1.10) probes on the 30 labelled dev cases, all scored with the official score_origin.py:
(a) organizers' baseline.py, (b) most common dev origin per specimen, (c) leave-one-out random forest on the
baseline's own hand features + specimen (a quick check of how much headroom a small learned model has)."""
import csv, sys, json, subprocess
from pathlib import Path
import numpy as np
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier
ROOT = Path(__file__).resolve().parents[1]; C5 = ROOT / "repo/challenges/05-sample-instrument-beam"
sys.path.insert(0, str(C5)); from baseline import features, classify
cases = list(csv.DictReader(open(C5 / "data/cases.csv")))
lab = {r["case"]: r["origin"] for r in csv.DictReader(open(C5 / "data/dev_labels.csv"))}
dev = [c for c in cases if c["case"] in lab]
SP = sorted({c["specimen"] for c in cases})
out = ROOT / "c5_local"; out.mkdir(exist_ok=True)
with open(out / "dev_truth.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "split", "specimen", "origin"])
    for c in dev: w.writerow([c["case"], "test", c["specimen"], lab[c["case"]]])

def official(name, pred):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "origin"]); w.writerows(pred.items())
    r = subprocess.run([sys.executable, str(C5 / "score_origin.py"), str(out / f"{name}.csv"), str(out / "dev_truth.csv")], capture_output=True, text=True)
    print(f"{name:34s}", r.stdout.strip())

F = {}
for c in dev:
    d = np.load(C5 / "data" / c["file"]); F[c["case"]] = features(d["frames"], d["stage_nm"], float(c["pixel_A"]))
base = {c["case"]: classify(F[c["case"]]) for c in dev}
official("baseline_py", base)
print("baseline confusion (truth -> predicted):", dict(Counter((lab[k], v) for k, v in base.items())))
print("baseline errors by specimen:", dict(Counter(c["specimen"] for c in dev if base[c["case"]] != lab[c["case"]])))
# (b) most common origin per specimen, leave-one-out so a case never votes for itself
maj = {}
for c in dev:
    votes = Counter(lab[o["case"]] for o in dev if o["specimen"] == c["specimen"] and o["case"] != c["case"])
    maj[c["case"]] = votes.most_common(1)[0][0] if votes else "sample"
official("majority_per_specimen_LOO", maj)
# (c) leave-one-out random forest on the baseline's features
def vec(c):
    x = F[c["case"]]
    return [x["drift"], x["hot"], x["column"], *x["match"], *x["step"], float(c["dose_e_per_A2_per_s"]), float(c["counts_per_px"])] + [c["specimen"] == s for s in SP]
X = np.array([vec(c) for c in dev], float); y = np.array([lab[c["case"]] for c in dev])
rf = {}
for i, c in enumerate(dev):
    m = np.arange(len(dev)) != i
    rf[c["case"]] = RandomForestClassifier(300, random_state=0).fit(X[m], y[m]).predict(X[i:i + 1])[0]
official("rf_on_baseline_features_LOO", rf)
