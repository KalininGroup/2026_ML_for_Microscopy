"""Fair classifier bake-off on fingerprint v3 (DEVELOPMENT ONLY: needs scikit-learn,
which is not in the challenge env; the winner is exported to plain numbers later).

Data: cache/fp3.npz (tools/build_fingerprints_v3.py). Damaged scans only.
Train rows: train split, kinds onset+30/80/150/250, visible scans (first_obs >= 0).
Scores:
  1. CV on train: 5-fold StratifiedGroupKFold (all rows of a scan in one fold), x5 repeats
  2. val at pretend alarm lines (onset+30/80/150/250), 4-class macro-F1
  3. OFFICIAL macro-F1 end to end at v1's real alarm lines (offline_eval.evaluate):
     triggered damaged scans get the model's class; missed -> 0; clean scans keep v1's
     placeholder (triggered clean -> class 1, same for every model). Train: out-of-fold.
Candidates: LDA (shrinkage), nearest centroid, logistic regression C=0.1/1, random
forest; each alone and + Eryn's rules (overrides, see apply_rules).

Usage: python tools/bakeoff_v3.py [--v2only]
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import offline_eval as oe  # noqa: E402

from sklearn.base import clone  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.neighbors import NearestCentroid  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
CLASSES = np.array([1, 2, 3, 4])
TRAIN_KINDS = ("onset+30", "onset+80", "onset+150", "onset+250")
NAMES = {1: "blunting", 2: "fracture", 3: "double", 4: "debris"}

MODELS = {
    "LDA shrinkage": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "Nearest centroid": lambda: make_pipeline(StandardScaler(), NearestCentroid()),
    "LogReg C=0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
    "LogReg C=1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
    "Random forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=4),
}


def proba(model, X):
    """Class probabilities over CLASSES (nearest centroid: softmax of -distance)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    sc, nc = model.steps[0][1], model.steps[1][1]
    d = np.linalg.norm(sc.transform(X)[:, None, :] - nc.centroids_[None], axis=2)
    e = np.exp(-(d - d.min(1, keepdims=True)))
    return e / e.sum(1, keepdims=True)


def apply_rules(X, P, idx):
    """Eryn's overrides on top of model probabilities P (rows x 4, order CLASSES)."""
    pred = CLASSES[P.argmax(1)].copy()
    g = X[:, idx["is_grating"]] > 0
    moved = X[:, idx["t7_moved"]]; one = X[:, idx["t7_one_sided"]]
    depth = X[:, idx["t7_depth"]]; rise = X[:, idx["t7b_rise"]]
    for i in np.flatnonzero(g):
        if moved[i] >= 2 and one[i] > 0.7:
            pred[i] = 3
        elif rise[i] > 10:
            pred[i] = 1
        elif depth[i] < 0.7 or one[i] > 0.3:
            pred[i] = 4
        else:
            pred[i] = 2
    ng = ~g
    pore = ng & (X[:, idx["t8_same_after"]] >= 0.75)
    pred[pore] = 3
    t9 = ng & ~pore & (X[:, idx["t9_flat"]] > 3)
    added = X[:, idx["t4b_rise"]] > 0.2
    for i in np.flatnonzero(t9 & added):
        pred[i] = 3 if P[i, 2] >= P[i, 3] else 4
    pred[t9 & ~added] = 2
    return pred


def macro(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def predict(model, X, rules, idx):
    P = proba(model, X)
    return apply_rules(X, P, idx) if rules else CLASSES[P.argmax(1)]


def official(pred_by_scan, v1, split):
    preds = {}
    for s, (p, final) in v1.items():
        if s in pred_by_scan:
            final = np.zeros(5); final[pred_by_scan[s]] = 1.0
        preds[s] = (p, final)
    return oe.evaluate(preds, split)["report"]["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2only", action="store_true", help="use only the 21 v2 numbers")
    a = ap.parse_args()
    d = np.load(ROOT / "cache" / "fp3.npz")
    names = [str(n) for n in d["names"]]
    idx = {n: i for i, n in enumerate(names)}
    F = d["F"]; cols = np.arange(21) if a.v2only else np.arange(F.shape[1])
    sid, split, cls, kind, fobs = d["scan_id"], d["split"], d["cls"], d["kind"], d["first_obs"]

    tr = (split == "train") & np.isin(kind, TRAIN_KINDS) & (fobs >= 0)
    va = (split == "val") & np.isin(kind, TRAIN_KINDS)
    v1rows = kind == "v1"
    Xtr, ytr, gtr = F[tr], cls[tr], sid[tr]
    v1 = oe.load_official(str(ROOT / "runs" / "v1"))
    print(f"train rows {tr.sum()} ({len(set(gtr))} scans), val rows {va.sum()}, v1-alarm rows {v1rows.sum()}"
          f"  | features: {'v2 only (21)' if a.v2only else f'v3 ({F.shape[1]})'}")
    print(f"reference official val macro-F1: placeholder 0.173, organisers' baseline 0.251\n")

    print(f"{'model':28s} {'CV train':>12s} {'val@onset+K':>12s} {'off. val':>9s} {'off. train(OOF)':>16s}")
    results = {}
    for name, make in MODELS.items():
        for rules in (False, True):
            label = name + (" + rules" if rules else "")
            # 1. CV on train
            cv = []
            for rep in range(5):
                folds = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
                pred = np.zeros_like(ytr)
                for a_, b_ in folds.split(Xtr, ytr, gtr):
                    m = make().fit(Xtr[a_][:, cols], ytr[a_])
                    pred[b_] = predict_cols(m, Xtr[b_], cols, rules, idx)
                cv.append(macro(ytr, pred))
            # 2 + 3 val: fit on all train rows
            m = make().fit(Xtr[:, cols], ytr)
            pv = predict_cols(m, F[va], cols, rules, idx)
            val_k = macro(cls[va], pv)
            vv = v1rows & (split == "val")
            pv1 = predict_cols(m, F[vv], cols, rules, idx)
            off_val = official(dict(zip(sid[vv], pv1)), v1, "val")
            # 3 train out-of-fold at v1 alarm rows
            oof = {}
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
            tv = v1rows & (split == "train")
            for a_, b_ in folds.split(Xtr, ytr, gtr):
                held = set(gtr[b_])
                mm = make().fit(Xtr[a_][:, cols], ytr[a_])
                rows = tv & np.isin(sid, list(held))
                if rows.any():
                    oof.update(zip(sid[rows], predict_cols(mm, F[rows], cols, rules, idx)))
            rest = tv & ~np.isin(sid, list(oof))       # invisible scans (not in folds): full model
            if rest.any():
                oof.update(zip(sid[rest], predict_cols(m, F[rest], cols, rules, idx)))
            off_tr = official(oof, v1, "train")
            results[label] = (np.mean(cv), val_k, off_val, off_tr, m, rules, pv)
            print(f"{label:28s} {np.mean(cv):6.3f}±{np.std(cv):.3f} {val_k:12.3f} {off_val:9.3f} {off_tr:16.3f}")

    best = max(results, key=lambda k: (results[k][1] + results[k][2]))
    cvm, vk, ov, ot, m, rules, pv = results[best]
    print(f"\nbest by (val@onset+K + official val): {best}")
    runner = sorted(results, key=lambda k: -(results[k][1] + results[k][2]))[1]
    print(f"runner-up: {runner} (gap {(vk + ov) - (results[runner][1] + results[runner][2]):.3f} in the summed score)")
    cm = confusion_matrix(cls[va], pv, labels=CLASSES)
    print("\nconfusion on val@onset+K (rows = true, cols = predicted):")
    print("            " + "".join(f"{NAMES[c][:8]:>9s}" for c in CLASSES))
    for c, row in zip(CLASSES, cm):
        print(f"  {NAMES[c]:9s} " + "".join(f"{v:9d}" for v in row))
    rf = results["Random forest"][4]
    imp = sorted(zip(rf.feature_importances_, [names[c] for c in cols]), reverse=True)[:12]
    print("\nrandom forest top inputs: " + ", ".join(f"{n} {v:.3f}" for v, n in imp))


def predict_cols(model, X, cols, rules, idx):
    P = proba(model, X[:, cols])
    return apply_rules(X, P, idx) if rules else CLASSES[P.argmax(1)]


if __name__ == "__main__":
    main()
