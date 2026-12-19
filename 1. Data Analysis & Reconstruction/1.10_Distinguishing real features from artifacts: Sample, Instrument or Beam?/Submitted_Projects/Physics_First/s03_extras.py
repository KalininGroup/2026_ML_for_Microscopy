import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold

# --- settings ---
TRUTH = "synthetic/TRUTH.csv"
FEATS = {3: "results/features_synthetic_3frames.csv", 4: "results/features_synthetic_4frames.csv",
         5: "results/features_synthetic.csv"}
REAL = "results/features.csv"
DETAIL = "results/predictions_detail.csv"
OUT_JSON = "results/extras.json"
OUT_KIND = "results/instrument_kind_test.csv"
COLS = ["drift_max", "drift_step_med", "pix_max", "spot_max", "col_max", "step_ratio",
        "spec_ratio", "ani_ratio", "spec_end", "ani_end"]
SPECS = ["au", "si", "sto", "gr", "bio"]
KINDS = ["focus", "astig", "drift", "hot", "column", "dead"]
N_TREES = 600
SEED = 0

truth = {r["case"]: r for r in csv.DictReader(open(TRUTH))}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
res = {}

# --- how many frames decide sample vs instrument (synthetic, 5-fold) ---
res["accuracy_by_frames"] = {}
for nf, path in FEATS.items():
    rows = list(csv.DictReader(open(path)))
    X = []
    for r in rows:
        v = [np.log(float(r[c]) + 1e-3) for c in COLS]
        X.append(v + [1.0 if r["specimen"] == s else 0.0 for s in SPECS])
    X = np.array(X)
    y = np.array([1 if truth[r["case"]]["origin"] == "instrument" else 0 for r in rows])
    clf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2, random_state=SEED)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    res["accuracy_by_frames"][nf] = round(float(np.mean((p > 0.5) == y)), 3)
    if nf == 5:
        X5, y5, rows5, p5 = X, y, rows, p
print("accuracy by frames used:", res["accuracy_by_frames"])

# --- which artifacts are caught (5 frames, out-of-fold) ---
res["recall_by_kind"] = {}
for k in KINDS:
    m = np.array([truth[r["case"]]["kind"] == k for r in rows5])
    res["recall_by_kind"][k] = round(float(np.mean(p5[m] > 0.5)), 3)
m = y5 == 0
res["sample_correct"] = round(float(np.mean(p5[m] <= 0.5)), 3)
res["accuracy_by_specimen"] = {}
for s in SPECS:
    m = np.array([r["specimen"] == s for r in rows5])
    res["accuracy_by_specimen"][s] = round(float(np.mean((p5[m] > 0.5) == y5[m])), 3)
print("recall by kind:", res["recall_by_kind"], "sample correct:", res["sample_correct"])
print("accuracy by specimen:", res["accuracy_by_specimen"])

# --- 'not sure': accuracy when the forest is confident vs not ---
conf = np.abs(p5 - 0.5) > 0.25
res["confident_fraction"] = round(float(conf.mean()), 3)
res["accuracy_confident"] = round(float(np.mean((p5[conf] > 0.5) == y5[conf])), 3)
res["accuracy_unsure"] = round(float(np.mean((p5[~conf] > 0.5) == y5[~conf])), 3)
print("confident: %.2f of cases, accuracy %.3f; unsure accuracy %.3f"
      % (res["confident_fraction"], res["accuracy_confident"], res["accuracy_unsure"]))

# --- bonus: kind of instrument artifact (trained on synthetic instrument series) ---
inst = y5 == 1
yk = np.array([KINDS.index(truth[r["case"]]["kind"]) for r in rows5 if truth[r["case"]]["kind"]])
clf_k = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=1, random_state=SEED)
pk = cross_val_predict(clf_k, X5[inst], yk, cv=cv)
res["kind_accuracy"] = round(float(np.mean(pk == yk)), 3)
res["kind_confusion"] = np.array([[int(np.sum((yk == a) & (pk == b))) for b in range(6)]
                                  for a in range(6)]).tolist()
print("kind accuracy (synthetic instrument series): %.3f" % res["kind_accuracy"])

# --- bonus: onset frame from the step that changes most ---
hit = []
for r in rows5:
    t = truth[r["case"]]
    if t["origin"] != "instrument" or t["kind"] == "drift":
        continue
    est = int(r["spec_step"]) if t["kind"] in ("focus", "astig") else int(r["defect_step"])
    hit.append(est == int(t["onset"]))
res["onset_accuracy"] = round(float(np.mean(hit)), 3)
print("onset frame accuracy (focus, astigmatism, detector): %.3f" % res["onset_accuracy"])

# --- apply the kind model to test cases called 'instrument' ---
clf_k.fit(X5[inst], yk)
real = {r["case"]: r for r in csv.DictReader(open(REAL))}
det = list(csv.DictReader(open(DETAIL)))
with open(OUT_KIND, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "specimen", "likely_kind", "kind_prob", "onset_frame"])
    for d in det:
        if d["origin"] != "instrument":
            continue
        r = real[d["case"]]
        v = [np.log(float(r[c]) + 1e-3) for c in COLS] + [1.0 if r["specimen"] == s else 0.0
                                                          for s in SPECS]
        pr = clf_k.predict_proba(np.array([v]))[0]
        kind = KINDS[int(np.argmax(pr))]
        onset = r["spec_step"] if kind in ("focus", "astig") else r["defect_step"]
        if kind == "drift":
            onset = ""
        w.writerow([d["case"], d["specimen"], kind, round(float(pr.max()), 2), onset])
json.dump(res, open(OUT_JSON, "w"), indent=1)
print("wrote", OUT_JSON, "and", OUT_KIND)
