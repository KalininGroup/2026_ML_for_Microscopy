"""Submitted model, label-inclusion check, conformal sets, kind and onset (joint with origin), test predictions.

    python forensics/final.py outputs
"""
import json, csv, sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from sklearn.model_selection import train_test_split
from common import (META, SYN, CASES, LAB_DEV, REAL, calibrate, rule, arrays, model, cv_predict, folds, score, LAB,
                    ALL_NAMES)

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
S5 = [r for r in SYN if r["n"] == 5]; R5 = [r for r in REAL if r["n"] == 5]
y = np.array([META[r["case"]]["origin"] for r in S5])
dev = [r for r in R5 if r["case"] in LAB_DEV]; test = [r for r in R5 if r["case"] not in LAB_DEV]
yd = np.array([LAB_DEV[r["case"]] for r in dev]); sd = [CASES[r["case"]]["specimen"] for r in dev]
CAL = calibrate(S5)
Xs, Xd, Xt = arrays(S5, CAL), arrays(dev, CAL), arrays(test, CAL)
out = {}

# Submitted model: fitted on twin rows only.
m0 = model().fit(Xs, y); p0 = m0.predict(Xd)
out["twin_fit_dev"] = dict(score=score(yd, p0, sd), correct=int((p0 == yd).sum()))
# Label-inclusion check. NOTE: this decision itself looks at development outcomes (disclosed in README).
for w in (1, 5, 20):
    pl = []
    for i in range(len(dev)):
        k = np.arange(len(dev)) != i
        m = model(); m.fit(np.vstack([Xs, Xd[k]]), np.r_[y, yd[k]], logisticregression__sample_weight=np.r_[np.ones(len(y)), np.full(k.sum(), w)])
        pl.append(m.predict(Xd[i:i + 1])[0])
    pl = np.array(pl)
    out[f"twin_plus_dev_w{w}_loo"] = dict(score=score(yd, pl, sd), correct=int((pl == yd).sum()))
out["final_fit"] = "twin rows only (adding the 30 labels did not improve leave-one-out)"
print("dev", out["twin_fit_dev"], {w: out[f"twin_plus_dev_w{w}_loo"]["correct"] for w in (1, 5, 20)})

# Split conformal (LAC). The rule reference and classifier see only the proper-training split.
ALPHA = 0.05
ids = np.arange(len(S5))
tr, ca = train_test_split(ids, test_size=0.3, random_state=0, stratify=y)
cal_tr = calibrate([S5[i] for i in tr])
mc = model().fit(arrays([S5[i] for i in tr], cal_tr), y[tr]); cls = list(mc.classes_)
Pc = mc.predict_proba(arrays([S5[i] for i in ca], cal_tr))
s = np.sort(1 - Pc[np.arange(len(ca)), [cls.index(v) for v in y[ca]]])
rank = math.ceil((len(s) + 1) * (1 - ALPHA))            # one-based
q = float(s[rank - 1]) if rank <= len(s) else np.inf
def sets(rows):
    P = mc.predict_proba(arrays(rows, cal_tr))
    return [[c for j, c in enumerate(cls) if 1 - p[j] <= q] for p in P], P
Sd, _ = sets(dev); St, Pst = sets(test)
bio = [i for i, r in enumerate(dev) if CASES[r["case"]]["specimen"] == "bio"]
out["conformal"] = dict(alpha=ALPHA, n_calibration=len(s), rank=rank, q=q,
    note="Coverage is guaranteed only for exchangeable twin series; the challenge inputs are shifted, so treat it as a screen.",
    dev_covered=int(sum(yd[i] in Sd[i] for i in range(len(dev)))), dev_singletons=int(sum(len(x) == 1 for x in Sd)),
    dev_singletons_correct=int(sum(len(x) == 1 and x[0] == yd[i] for i, x in enumerate(Sd))),
    dev_bio_covered=f"{sum(yd[i] in Sd[i] for i in bio)}/{len(bio)}",
    dev_missed=[dev[i]["case"] for i in range(len(dev)) if yd[i] not in Sd[i]],
    test_set_sizes={k: int(sum(len(x) == k for x in St)) for k in (0, 1, 2, 3)})
print("conformal", out["conformal"])

# Kind and onset: CV on twin instrument series, then joint with the CV origin call (all 663 true instrument series).
I = [r for r in S5 if META[r["case"]]["origin"] == "instrument"]
kI = np.array([META[r["case"]]["kind"] for r in I]); oI = np.array([META[r["case"]]["onset"] for r in I])
pk = cv_predict(I, kI, True) if False else None
fo = folds(I, kI); pk = np.empty(len(I), dtype=object); po = np.zeros(len(I), int)
for f in range(5):
    trr = [r for r, b in zip(I, fo != f) if b]; ter = [r for r, b in zip(I, fo == f) if b]
    cal = calibrate([r for r in S5 if r["case"] in {x["case"] for x in trr} or META[r["case"]]["origin"] != "instrument"])
    pk[fo == f] = model().fit(arrays(trr, cal), kI[fo != f]).predict(arrays(ter, cal))
    po[fo == f] = model().fit(arrays(trr, cal), oI[fo != f]).predict(arrays(ter, cal))
origin_cv = cv_predict(S5, y, True); oc = {r["case"]: p for r, p in zip(S5, origin_cv)}
ok = np.array([oc[r["case"]] == "instrument" for r in I])
n = len(I)
out["bonus"] = dict(n=n, kind_given_instrument=float((pk == kI).mean()), onset_exact_given_instrument=float((po == oI).mean()),
    onset_within1_given_instrument=float((abs(po - oI) <= 1).mean()),
    joint={"origin": int(ok.sum()), "origin+kind": int((ok & (pk == kI)).sum()), "origin+onset": int((ok & (po == oI)).sum()),
           "origin+onset±1": int((ok & (abs(po - oI) <= 1)).sum()), "origin+kind+onset": int((ok & (pk == kI) & (po == oI)).sum())},
    by_kind={k: dict(origin=int((ok & (kI == k)).sum()), all_three=int((ok & (pk == kI) & (po == oI) & (kI == k)).sum()), n=int((kI == k).sum()))
             for k in sorted(set(kI))})
print("bonus", out["bonus"]["joint"], out["bonus"]["by_kind"])
cal_all = calibrate(S5)
mk = model().fit(arrays(I, cal_all), kI); mo = model().fit(arrays(I, cal_all), oI)

CHECK = {frozenset(["sample", "instrument"]): "sample vs instrument: look for camera-fixed features (pixels, columns) and stage-aligned residuals; does the change stay put when the stage moves?",
         frozenset(["sample", "beam"]): "sample vs beam: compare the registered time trace with a dose-matched or lower-dose control; damage keeps growing with exposure.",
         frozenset(["instrument", "beam"]): "instrument vs beam: check lens and detector logs at the candidate frame; a single step points to the instrument, steady loss of registered detail to the beam."}
VERIFY = {"sample": "verify: registered differences should stay at the shot-noise level in every frame pair.",
          "instrument": "verify: confirm the event in the frames at the reported onset (detector coordinates for pixels/columns, Thon rings for focus/astigmatism).",
          "beam": "verify: the registered change should grow with accumulated dose, not appear as a single step."}

def table(rows, P, S, truth=None):
    res = []
    for r, p, st in zip(rows, P, S):
        c = LAB[int(np.argmax(p))]; srt = np.sort(p)[::-1]
        o, why = rule(r, CAL)
        d = dict(case=r["case"], specimen=CASES[r["case"]]["specimen"])
        if truth is not None: d["truth"] = truth[r["case"]]
        d.update(origin=c, p_sample=round(float(p[0]), 3), p_instrument=round(float(p[1]), 3), p_beam=round(float(p[2]), 3),
                 margin=round(float(srt[0] - srt[1]), 3), low_margin=bool(srt[0] - srt[1] < 0.3),
                 conformal_set="|".join(st), set_disagrees=bool(c not in st), v2_rule=o, v2_reason=why,
                 rule_disagrees=bool(o != c),
                 kind=str(mk.predict(arrays([r], cal_all))[0]) if c == "instrument" else ("dose" if c == "beam" else ""),
                 onset=int(mo.predict(arrays([r], cal_all))[0]) if c == "instrument" else "",
                 )
        rivals = set(st) | ({LAB[int(np.argsort(p)[-2])]} if srt[0] - srt[1] < 0.3 else set()) | ({o} if o != c else set())
        rivals.discard(c)
        d["flagged"] = bool(rivals or c not in st)
        d["suggested_check"] = " | ".join([CHECK[frozenset([c, r])] for r in sorted(rivals)] or [VERIFY[c]])
        res.append(d)
    return res

Pt = m0.predict_proba(Xt)[:, [list(m0.classes_).index(c) for c in LAB]]
Pd = m0.predict_proba(Xd)[:, [list(m0.classes_).index(c) for c in LAB]]
rows = table(test, Pt, St); drows = table(dev, Pd, Sd, LAB_DEV)
assert len({r["case"] for r in rows}) == 60
with open(OUT / "predictions.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["case", "origin"]); [w.writerow([r["case"], r["origin"]]) for r in rows]
for name, R in (("diagnoses_test.csv", rows), ("diagnoses_dev.csv", drows)):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R[0]), lineterminator="\n"); w.writeheader(); w.writerows(R)
out["test_counts"] = {c: sum(r["origin"] == c for r in rows) for c in LAB}
out["test_review"] = dict(two_label_sets=[r["case"] for r in rows if "|" in r["conformal_set"]],
                          low_margin=[r["case"] for r in rows if r["low_margin"]],
                          rule_disagrees=[r["case"] for r in rows if r["rule_disagrees"]])
coef = m0[-1].coef_
out["coefficients"] = {c: sorted([(n_, round(float(v), 2)) for n_, v in zip(ALL_NAMES, coef[i])], key=lambda z: -abs(z[1]))[:8] for i, c in enumerate(m0.classes_)}
json.dump(out, open(OUT / "final.json", "w"), indent=1, default=str)
print(out["test_counts"], out["test_review"])
