"""Bias checks for a synthetic set: python check_bias.py SETDIR [OTHER_SET_DIR ...]"""
import csv, sys, hashlib, collections, glob
import numpy as np
from scipy.stats import ks_2samp, kruskal
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

D = sys.argv[1].rstrip("/") + "/"
T = list(csv.DictReader(open(D + "truth_details.csv")))
C = collections.Counter
print("classes", dict(C(r["origin"] for r in T)))
print("specimen x class", dict(C((r["specimen"], r["origin"]) for r in T)))
print("instrument kinds", dict(C(r["artifact"] for r in T if r["origin"] == "instrument")))
print("onsets", dict(C(r["onset_frame"] for r in T if r["origin"] == "instrument")))
for sp in sorted(set(r["specimen"] for r in T)):
    print(" ", sp, "kinds", dict(C(r["artifact"] for r in T if r["specimen"] == sp and r["origin"] == "instrument")))
idx = np.array([int(r["case"].split("-")[1]) for r in T]); org = np.array([r["origin"] for r in T])
print("case number vs class (Kruskal p, want > 0.05): %.2f" % kruskal(*[idx[org == o] for o in set(org)]).pvalue)

def frames(r): return np.load(D + r["file"])["frames"].astype(float)
F0 = {r["case"]: frames(r)[0] for r in T}
print("\nSame settings for every class within a specimen (KS p-values, want > 0.05; dose/kV differ by physics only for gr/bio):")
for sp in sorted(set(r["specimen"] for r in T)):
    rs = [r for r in T if r["specimen"] == sp]; cls = sorted(set(r["origin"] for r in rs))
    if len(cls) < 2: continue
    out = []
    for key in ("counts_per_px", "defocus_nm", "thickness_nm", "dose_e_per_A2_per_s", "frame0_contrast", "frame0_mean_over_counts"):
        vals = {}
        for o in cls:
            v = []
            for r in rs:
                if r["origin"] != o: continue
                f = F0[r["case"]]
                v.append({"frame0_contrast": f.std() / f.mean(), "frame0_mean_over_counts": f.mean() / float(r["counts_per_px"])}.get(key, float(r.get(key, 0) or 0)))
            vals[o] = v
        ps = [ks_2samp(vals[a], vals[b]).pvalue for i, a in enumerate(cls) for b in cls[i + 1:]]
        out.append("%s %.2f" % (key, min(ps)))
    print(" ", sp, cls, " | ".join(out))

print("\nShortcut test: can a random forest guess the class from metadata + frame-0 statistics alone?")
X, y = [], []
for r in T:
    f = F0[r["case"]]
    X.append([hash(r["specimen"]) % 97, float(r["kV"]), np.log(float(r["dose_e_per_A2_per_s"])), float(r["counts_per_px"]),
              f.std() / f.mean(), f.mean() / float(r["counts_per_px"])])
    y.append(r["origin"])
X, y = np.array(X), np.array(y)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, cols in (("specimen+kV+dose (physics prior, also in real data)", [0, 1, 2]),
                   ):
    print("  %-62s acc %.2f" % (name, cross_val_score(RandomForestClassifier(200, random_state=0), X[:, cols], y, cv=cv).mean()))
for sp in ("gr", "bio"):  # contested specimens: counts + frame-0 statistics should not reveal the class
    m = np.array([r["specimen"] == sp for r in T])
    if m.sum() > 10:
        acc = cross_val_score(RandomForestClassifier(200, random_state=0), X[m][:, 3:], y[m], cv=StratifiedKFold(3, shuffle=True, random_state=0)).mean()
        print("  %s class from counts + frame-0 stats only (chance ~0.33): %.2f" % (sp, acc))
for sp in ("au", "si", "sto"):
    m = np.array([r["specimen"] == sp for r in T])
    if m.sum() > 10:
        acc = cross_val_score(RandomForestClassifier(200, random_state=0), X[m][:, 1:], y[m], cv=StratifiedKFold(3, shuffle=True, random_state=0)).mean()
        print("  %s sample-vs-instrument from all metadata (want ~0.5): %.2f" % (sp, acc))

print("\nDuplicates:")
h = C(hashlib.md5(np.load(D + r["file"])["frames"].tobytes()).hexdigest() for r in T)
print("  identical series inside set:", sum(v - 1 for v in h.values()))
for other in sys.argv[2:]:
    hs = set(hashlib.md5(np.load(f)["frames"].tobytes()).hexdigest() for f in glob.glob(other.rstrip("/") + "/series/*.npz"))
    print("  identical series shared with %s: %d" % (other, len(hs & set(h))))
