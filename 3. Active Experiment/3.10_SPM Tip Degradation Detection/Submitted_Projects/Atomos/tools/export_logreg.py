"""Export the chosen damage-type classifier (LogReg C=1 on fingerprint v3) to plain
numbers in code/team/classifier_params.json (DEVELOPMENT ONLY: needs scikit-learn).

Training rows match tools/bakeoff_v3.py: cache/fp3.npz, train split, kinds
onset+30/80/150/250, visible scans (first_obs >= 0); all 28 V3 columns.
After writing, checks that the NumPy-only code/team/classifier.py reproduces
scikit-learn's predict_proba on all rows, and prints val macro-F1 at onset+K
(bakeoff_v3.py: 0.614).

Usage: python tools/export_logreg.py [--trainval] [--out PATH]
  --trainval  train on train AND val splits (same kinds, first_obs >= 0); val-F1 then not honest
  --out PATH  where to write the JSON (default code/team/classifier_params.json)
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from team.fingerprint import V3_NAMES  # noqa: E402
from team.classifier import PARAMS_FILE, load_classifier  # noqa: E402

warnings.filterwarnings("ignore")
CLASSES = [1, 2, 3, 4]
TRAIN_KINDS = ("onset+30", "onset+80", "onset+150", "onset+250")
ALARM_TAU = 0.6007161235940992  # v1 tau from the scorer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainval", action="store_true", help="train on train+val splits")
    ap.add_argument("--out", type=Path, default=PARAMS_FILE, help="output JSON path")
    args = ap.parse_args()
    out = args.out.resolve()

    d = np.load(ROOT / "cache" / "fp3.npz")
    names = [str(n) for n in d["names"]]
    assert names == list(V3_NAMES), "cache/fp3.npz names differ from V3_NAMES: rebuild the cache"
    F, split, cls, kind, fobs, sid = d["F"], d["split"], d["cls"], d["kind"], d["first_obs"], d["scan_id"]
    tr = (split == "train") & np.isin(kind, TRAIN_KINDS) & (fobs >= 0)
    va = (split == "val") & np.isin(kind, TRAIN_KINDS)
    if args.trainval:
        tr = np.isin(split, ("train", "val")) & np.isin(kind, TRAIN_KINDS) & (fobs >= 0)
    print(f"train rows {tr.sum()} from {len(set(sid[tr]))} scans; val rows {va.sum()}")

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(F[tr], cls[tr])
    sc, lr = model.steps[0][1], model.steps[1][1]
    assert list(lr.classes_) == CLASSES, lr.classes_
    assert lr.coef_.shape == (4, len(names)), lr.coef_.shape

    params = {
        "version": "logreg_c1_fp3_trainval" if args.trainval else "logreg_c1_fp3",
        "names": names,
        "classes": CLASSES,
        "mean": sc.mean_.tolist(),
        "scale": sc.scale_.tolist(),
        "coef": lr.coef_.tolist(),
        "intercept": lr.intercept_.tolist(),
        "alarm_tau": ALARM_TAU,
        "trained_on": f"{'train+val splits' if args.trainval else 'train split'}, onset+30/80/150/250 anchors, visible scans, {int(tr.sum())} rows",
        "note": "alarm_tau must equal the tau the scorer computes for the current alarm "
                "(v1: 0.6007161235940992). Update it if the alarm changes.",
    }
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(params, f, indent=1)
        f.write("\n")
    print(f"wrote {out}")

    # CHECK: NumPy module vs scikit-learn on all rows
    clf = load_classifier(out)
    P_np = clf.predict_proba(F)
    P_sk = model.predict_proba(F)
    n_diff = int((P_np.argmax(1) != P_sk.argmax(1)).sum())
    max_diff = float(np.abs(P_np - P_sk).max())
    p1 = clf.predict_proba(F[0])
    single_ok = p1.shape == (4,) and np.allclose(p1, P_sk[0], atol=1e-12, rtol=0)
    print(f"CHECK on all {len(F)} rows: argmax differs on {n_diff} rows, max |prob diff| = {max_diff:.3e}, "
          f"1-D input ok: {single_ok}")
    f1 = f1_score(cls[va], clf.classes[P_np[va].argmax(1)], labels=CLASSES, average="macro", zero_division=0)
    if args.trainval:
        print(f"val macro-F1 at onset+K (NumPy module): {f1:.3f}   NOT HONEST (val used in training)")
    else:
        print(f"val macro-F1 at onset+K (NumPy module): {f1:.3f}   (bakeoff_v3.py: 0.614)")
    ok = n_diff == 0 and max_diff < 1e-9 and single_ok
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
