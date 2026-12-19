import json, csv, sys
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
sys.path.insert(0, str(Path(__file__).parent))
from features import NAMES

LAB = ["sample", "instrument", "beam"]
from paths import DATA as D, FEAT


def macro_f1(t, p):
    f = []
    for o in LAB:
        tp = sum(a == o and b == o for a, b in zip(t, p)); fp = sum(a != o and b == o for a, b in zip(t, p))
        fn = sum(a == o and b != o for a, b in zip(t, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * np.mean(f)


def score(t, p, sp):
    t, p, sp = list(t), list(p), list(sp)
    h = [i for i, s in enumerate(sp) if s in ("gr", "bio")]
    a, b = macro_f1(t, p), macro_f1([t[i] for i in h], [p[i] for i in h])
    return round(a, 1), round(b, 1), round((a + b) / 2, 1)


def load_synth(featfile, metafiles, n=5):
    meta = {}
    for fn in metafiles:
        for l in open(fn):
            m = json.loads(l); meta[m["case"]] = m
    X, y, M = [], [], []
    for l in open(featfile):
        r = json.loads(l)
        if r["n"] != n: continue
        m = meta[r["case"]]
        X.append(r["x"]); y.append(m["origin"]); M.append(m)
    return np.array(X), np.array(y), M


def load_real(featfile=None, n=5):
    from paths import FEAT, jsonl
    featfile = featfile or FEAT / "challenge.jsonl"
    cases = {c["case"]: c for c in csv.DictReader(open(D / "cases.csv"))}
    lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D / "dev_labels.csv"))}
    rows = [json.loads(l) for l in jsonl(featfile)]
    rows = sorted([r for r in rows if r["n"] == n], key=lambda r: r["case"])
    X = np.array([r["x"] for r in rows]); ids = [r["case"] for r in rows]
    return X, ids, cases, lab


MODELS = {
    "tree_d4": lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=0),
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")),
    "boosted": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, class_weight="balanced", random_state=0),
}

if __name__ == "__main__":
    featfile, metafiles = sys.argv[1], sys.argv[2].split(",")
    X, y, M = load_synth(featfile, metafiles)
    sp = [m["specimen"] for m in M]
    print("synthetic", len(y), {o: int((y == o).sum()) for o in LAB})
    Xr, ids, cases, lab = load_real(FEAT / "challenge.jsonl")
    dev = [i for i, c in enumerate(ids) if c in lab]
    for name, mk in MODELS.items():
        cv = cross_val_predict(mk(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        m = mk().fit(X, y)
        p = m.predict(Xr[dev])
        t = [lab[ids[i]] for i in dev]; s = [cases[ids[i]]["specimen"] for i in dev]
        print(f"{name:9s} synthCV {score(y, cv, sp)}  dev(held-out) {score(t, p, s)}  correct {sum(a==b for a,b in zip(t,p))}/30")
        if name == "tree_d4":
            print(export_text(m, feature_names=NAMES, max_depth=4))
        if name == "boosted":
            for i in dev:
                pass
            wrong = [(ids[i], lab[ids[i]], pp, cases[ids[i]]["specimen"]) for i, pp in zip(dev, p) if pp != lab[ids[i]]]
            print("boosted wrong:", wrong)
