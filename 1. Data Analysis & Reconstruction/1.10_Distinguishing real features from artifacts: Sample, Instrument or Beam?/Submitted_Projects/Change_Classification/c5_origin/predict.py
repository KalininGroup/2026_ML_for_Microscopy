"""C5 rule classifier on feat3.pkl features. Rules are explicit and per-specimen-class aware.
Thresholds were set by eye on the 30 dev cases (so the dev score is optimistic); no test labels used."""
import csv, pickle
from collections import Counter
from pathlib import Path
import numpy as np

D = Path("tem-view-hackathon-2026/challenges/05-sample-instrument-beam/data")
FEAT = pickle.load(open("c5_origin/feat3.pkl", "rb"))
cases = {r["case"]: r for r in csv.DictReader(open(D / "cases.csv"))}
CRYSTAL = {"au", "si", "sto"}
STEP_ABS = {"crystal": 16.0, "soft": 5.0}   # excess-over-noise energy of a single frame-to-frame change
ONE_STEP = 0.6                                # fraction of total change in the biggest step => a knob, not dose
BEAM_TOTAL = {"gr": 5.0, "bio": 4.5}
MEAN_Z = 8.0


def classify(c):
    x = FEAT[c]; spec = cases[c]["specimen"]
    st = np.array(x["step"]); prof = np.array(x["prof"])
    tot = st.sum()
    one_step = st.max() > ONE_STEP * tot
    if max(abs(z) for z in x["mean_step"]) > MEAN_Z:
        return "instrument", 1.0                     # brightness step: detector/gain/source, not specimen
    if spec == "mof":
        return "beam", 1.0
    if spec in CRYSTAL:                              # never beam: sample vs instrument
        if st.max() >= STEP_ABS["crystal"] and one_step:
            return "instrument", float(st.max() / STEP_ABS["crystal"])
        if st.max() >= 3 * STEP_ABS["crystal"]:      # lattice no longer registers: unlogged drift (extrapolated; no dev case this large)
            return "instrument", 0.5
        return "sample", 1.0
    if spec == "gr":
        thr = BEAM_TOTAL["gr"]
    else:
        thr = BEAM_TOTAL["bio"]
    if prof[-1] < thr:
        return "sample", 1.0
    if st.max() >= STEP_ABS["soft"] * 3 and one_step:
        return "instrument", 1.0
    return "beam", 1.0


def f1(y, p, classes=("sample", "instrument", "beam")):
    s = []
    for k in classes:
        tp = sum(a == k and b == k for a, b in zip(y, p)); fp = sum(a != k and b == k for a, b in zip(y, p)); fn = sum(a == k and b != k for a, b in zip(y, p))
        s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * np.mean(s)


if __name__ == "__main__":
    lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D / "dev_labels.csv"))}
    pred = {c: classify(c)[0] for c in cases}
    ids = list(lab); y = [lab[i] for i in ids]; p = [pred[i] for i in ids]
    cont = [i for i in ids if cases[i]["specimen"] in ("gr", "bio")]
    allf = f1(y, p); cf = f1([lab[i] for i in cont], [pred[i] for i in cont])
    print("dev macroF1 all %.1f contested %.1f -> score %.1f" % (allf, cf, (allf + cf) / 2))
    print(Counter(zip(y, p)))
    print("wrong:", [(i, cases[i]["specimen"], lab[i], pred[i]) for i in ids if lab[i] != pred[i]])
    test = [c for c, r in cases.items() if r["split"] == "test"]
    with open("c5_origin/predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "origin"])
        for c in test:
            w.writerow([c, pred[c]])
    print("test dist", Counter(pred[c] for c in test), "n", len(test))
