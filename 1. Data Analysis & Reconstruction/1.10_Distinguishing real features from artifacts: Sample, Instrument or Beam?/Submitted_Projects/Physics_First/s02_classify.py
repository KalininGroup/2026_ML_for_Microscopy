import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# --- settings ---
SYN_FEAT = "results/features_synthetic.csv"
SYN_TRUTH = "synthetic/TRUTH.csv"
FEAT = "results/features.csv"
DEV = "data/dev_labels.csv"
OUT = "predictions.csv"
OUT_DETAIL = "results/predictions_detail.csv"
COLS = ["drift_max", "drift_step_med", "pix_max", "spot_max", "col_max", "step_ratio",
        "spec_ratio", "ani_ratio", "spec_end", "ani_end"]
SPECS = ["au", "si", "sto", "gr", "bio"]
GR_KNOCKON_KV = 86.0       # carbon knock-on threshold in graphene (kV)
BIO_RATE = 1.2             # e/A^2/s; 4 intervals of 2 s -> about 10 e/A^2 before the last frame
N_TREES = 2000
BALANCED = True            # assign half of each specimen's non-beam cases to 'instrument' 
SEED = 0

# --- load ---
syn = list(csv.DictReader(open(SYN_FEAT)))
syn_t = {r["case"]: r for r in csv.DictReader(open(SYN_TRUTH))}
real = list(csv.DictReader(open(FEAT)))
dev = {r["case"]: r["origin"] for r in csv.DictReader(open(DEV))}

# --- design matrix: log features plus the specimen ---
tables = []
for rows in (syn, real):
    X = []
    for r in rows:
        v = [np.log(float(r[c]) + 1e-3) for c in COLS]
        v = v + [1.0 if r["specimen"] == s else 0.0 for s in SPECS]
        X.append(v)
    tables.append(np.array(X))
Xs, Xr = tables
ys = np.array([1 if syn_t[r["case"]]["origin"] == "instrument" else 0 for r in syn])

# --- step 1: physics decides 'beam' ---
beam = []
for r in real:
    sp = r["specimen"]
    is_beam = sp == "mof"                                         # UiO-66 is radiation sensitive
    is_beam = is_beam or (sp == "gr" and float(r["kV"]) > GR_KNOCKON_KV)
    is_beam = is_beam or (sp == "bio" and float(r["dose"]) > BIO_RATE)
    beam.append(is_beam)
beam = np.array(beam)

# --- step 2: sample vs instrument, a forest trained on synthetic twin series ---
clf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2, random_state=SEED)
clf.fit(Xs, ys)
p_inst = clf.predict_proba(Xr)[:, 1]

# --- synthetic cross-validation, for reference ---
fold = np.arange(len(ys)) % 5
acc = []
for k in range(5):
    m = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2, random_state=SEED)
    m.fit(Xs[fold != k], ys[fold != k])
    acc.append(np.mean(m.predict(Xs[fold == k]) == ys[fold == k]))
print("synthetic 5-fold accuracy, sample vs instrument: %.3f" % np.mean(acc))

# --- labels: the classes are balanced, so within each specimen the more likely half is 'instrument' ---
pred = np.where(beam, "beam", np.where(p_inst > 0.5, "instrument", "sample"))
if BALANCED:
    for split in ("dev", "test"):
        for sp in SPECS:
            grp = [i for i, r in enumerate(real) if r["specimen"] == sp and not beam[i]
                   and (r["case"] in dev) == (split == "dev")]
            order = sorted(grp, key=lambda i: -p_inst[i])
            half = len(order) / 2.0
            for rank, i in enumerate(order):
                if rank + 0.5 < half:
                    pred[i] = "instrument"
                elif rank + 0.5 > half:
                    pred[i] = "sample"

# --- dev check ---
idx = [i for i, r in enumerate(real) if r["case"] in dev]
yt = [dev[real[i]["case"]] for i in idx]
yp = [pred[i] for i in idx]
print("dev macro-F1: %.1f" % (100 * f1_score(yt, yp, average="macro")))
for i in idx:
    if dev[real[i]["case"]] != pred[i]:
        print("  miss", real[i]["case"], real[i]["specimen"], dev[real[i]["case"]], "->", pred[i],
              "p_inst %.2f" % p_inst[i])

# --- save ---
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "origin"])
    for r, p in zip(real, pred):
        w.writerow([r["case"], p])
with open(OUT_DETAIL, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "specimen", "origin", "p_instrument", "beam_by_physics"])
    for r, p, q, b in zip(real, pred, p_inst, beam):
        w.writerow([r["case"], r["specimen"], p, round(float(q), 3), int(b)])
print("wrote", OUT, "and", OUT_DETAIL)
