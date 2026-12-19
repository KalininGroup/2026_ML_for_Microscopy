"""Development evaluation of the twin-fitted classifier on the 30 labeled series, frames needed, rules on twin.

    python forensics/study.py outputs
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from sklearn.tree import export_text
from common import (META, SYN, CASES, LAB_DEV, REAL, calibrate, rule, arrays, model, cv_predict, score, LAB,
                    NAMES, ALL_NAMES)

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
S5 = [r for r in SYN if r["n"] == 5]
y = np.array([META[r["case"]]["origin"] for r in S5]); sp = [META[r["case"]]["specimen"] for r in S5]
R5 = [r for r in REAL if r["n"] == 5]; dev = [r for r in R5 if r["case"] in LAB_DEV]
t = [LAB_DEV[r["case"]] for r in dev]; ts = [CASES[r["case"]]["specimen"] for r in dev]
CAL = calibrate(S5)  # all twin controls: used only for the final fit and the development predictions
json.dump(CAL, open(OUT / "twin_calibration.json", "w"), indent=1)
res = {"n_synth": {o: int((y == o).sum()) for o in LAB}, "main": {}, "frames": {}}

# v2 rules recalibrated on twin controls (fold-local for the twin score)
fo_pred = np.empty(len(S5), dtype=object)
from common import folds
fo = folds(S5, y)
for f in range(5):
    cal = calibrate([r for r, b in zip(S5, fo != f) if b])
    for i in np.flatnonzero(fo == f):
        fo_pred[i] = rule(S5[i], cal)[0]
kinds = np.array([META[r["case"]]["kind"] for r in S5])
pd_ = [rule(r, CAL)[0] for r in dev]
res["rules_v2_twin"] = dict(score=score(y, fo_pred, sp), correct=int((fo_pred == y).sum()), n=len(y),
                            by_kind={k: [int(((fo_pred == y) & (kinds == k)).sum()), int((kinds == k).sum())] for k in sorted(set(kinds))},
                            dev=score(t, pd_, ts), dev_correct=int(sum(a == b for a, b in zip(t, pd_))))
print("v2 rules, twin-calibrated", res["rules_v2_twin"]["score"], res["rules_v2_twin"]["dev"])

for hybrid in (False, True):
    for kind in ("tree", "logistic"):
        name = f"{kind}{'_hybrid' if hybrid else ''}"
        cv = cv_predict(S5, y, hybrid, kind)
        cal = CAL if hybrid else None
        m = model(kind).fit(arrays(S5, cal), y); p = m.predict(arrays(dev, cal))
        res["main"][name] = dict(twin_cv=score(y, cv, sp), dev=score(t, p, ts), dev_correct=int(sum(a == b for a, b in zip(t, p))),
                                 dev_pred={r["case"]: str(q) for r, q in zip(dev, p)},
                                 wrong=[(r["case"], LAB_DEV[r["case"]], str(q), CASES[r["case"]]["specimen"]) for r, q in zip(dev, p) if q != LAB_DEV[r["case"]]])
        if kind == "logistic" and hybrid:
            res["main"][name]["twin_cv_by_kind"] = {k: [int(((cv == y) & (kinds == k)).sum()), int((kinds == k).sum())] for k in sorted(set(kinds))}
        print(name, res["main"][name]["twin_cv"], "dev", res["main"][name]["dev"], res["main"][name]["dev_correct"])
        if kind == "tree":
            (OUT / f"{name}.txt").write_text(export_text(m, feature_names=ALL_NAMES if hybrid else NAMES))

# frames needed, plus onset-aware alarm rates (is the instrument event already visible in the prefix?)
onset_aware = {}
for n in (2, 3, 4, 5):
    Sn = [r for r in SYN if r["n"] == n]; yn = np.array([META[r["case"]]["origin"] for r in Sn]); spn = [META[r["case"]]["specimen"] for r in Sn]
    Rn = [r for r in REAL if r["n"] == n and r["case"] in LAB_DEV]
    tn = [LAB_DEV[r["case"]] for r in Rn]; sn = [CASES[r["case"]]["specimen"] for r in Rn]
    for hybrid in (False, True):
        cv = cv_predict(Sn, yn, hybrid)
        p = model().fit(arrays(Sn, CAL if hybrid else None), yn).predict(arrays(Rn, CAL if hybrid else None))
        res["frames"][f"{n}{'_hybrid' if hybrid else ''}"] = dict(twin_cv=score(yn, cv, spn), dev=score(tn, p, sn),
                                                                   dev_correct=int(sum(a == b for a, b in zip(tn, p))))
        if hybrid:
            on = np.array([META[r["case"]]["onset"] or 0 for r in Sn])
            started = (yn == "instrument") & (on <= n); future = (yn == "instrument") & (on > n); samp = yn == "sample"
            call = cv == "instrument"
            onset_aware[n] = {k: [int((call & msk).sum()), int(msk.sum())] for k, msk in
                              (("instrument_started", started), ("instrument_future", future), ("sample", samp))}
    print("frames", n, res["frames"][f"{n}_hybrid"], onset_aware[n])
res["onset_aware_alarms"] = onset_aware
json.dump(res, open(OUT / "study.json", "w"), indent=1, default=str)
