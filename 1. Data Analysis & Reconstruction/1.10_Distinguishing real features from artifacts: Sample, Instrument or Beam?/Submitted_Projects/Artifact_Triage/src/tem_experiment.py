"""Experimental variant of the 1.10 model, kept separate on purpose.

Adds ONE feature, `sig`: the measured change expressed in units of the error
the stage log itself admits (0.02 nm readout = 0.2/pixel_A pixels of shift).

Does not touch models/tem_origin.joblib or predictions.csv. Writes its own
predictions_experiment.csv so the two can be compared side by side.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import shift as ndshift
from sklearn.preprocessing import StandardScaler

from src import tem_series as ts
from src import tem_model as tm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "predictions_experiment.csv"
READOUT_NM = 0.02


def change_curve(f, px):
    """Residual curve plus the stage-registered frame 0 (needed for the floor)."""
    t = int(np.ceil(np.abs(px).max())) + 3
    t = min(t, f.shape[1] // 4)
    reg = np.stack([ndshift(f[i], (px[i, 1], px[i, 0]), order=1, mode="nearest")
                    for i in range(len(f))])[:, t:-t, t:-t]
    offs = np.arange(-1.5, 1.51, 0.5)
    d = [1.0 - max(ts._corr(reg[0], ndshift(reg[i], (dy, dx), order=1, mode="nearest"))
                   for dy in offs for dx in offs) for i in range(1, len(f))]
    return np.array(d), reg[0]


def stage_floor(reg0, readout_px):
    """Correlation lost purely by moving the image as far as the log's error allows."""
    vals = []
    for ax in (0, 1):
        sh = ndshift(reg0, (readout_px * (ax == 0), readout_px * (ax == 1)),
                     order=1, mode="nearest")
        vals.append(1.0 - ts._corr(reg0, sh))
    return float(np.mean(vals))


def build_rows():
    cases, labels = ts.load_cases()
    sign = ts.fit_sign(cases, labels)
    rows = []
    for case in sorted(cases):
        frames, stage = ts.load_case(case)
        pa = float(cases[case]["pixel_A"])
        f = frames.astype(np.float64)
        f = f / f.mean((1, 2), keepdims=True)

        d, reg0 = change_curve(f, stage * 10.0 / pa)
        floor = stage_floor(reg0, READOUT_NM * 10.0 / pa)

        rows.append(dict(case=case, split=cases[case]["split"],
                         specimen=cases[case]["specimen"],
                         label=labels.get(case, ""),
                         **ts.features(frames, stage, pa, sign),
                         sig=float(d[-1] / max(floor, 1e-3)),
                         floor=floor))
    return rows


def loo(rows, cols):
    dev = [r for r in rows if r["split"] == "dev"]
    y = np.array([r["label"] for r in dev])
    spec = np.array([r["specimen"] for r in dev])
    X = np.array([[r[c] for c in cols] for r in dev])

    pred = []
    for i in range(len(dev)):
        tr = np.arange(len(dev)) != i
        sc = StandardScaler().fit(X[tr])
        clf = tm._make_clf().fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[i:i + 1]))[0]
        ok = [j for j, o in enumerate(clf.classes_) if o in ts.ALLOWED[spec[i]]]
        pred.append(clf.classes_[ok[int(np.argmax(p[ok]))]])

    pred = np.array(["instrument"
                     if dev[i]["drift_nm"] > tm.DRIFT_RULE_NM
                     and "instrument" in ts.ALLOWED[spec[i]] else p
                     for i, p in enumerate(pred)])
    return pred, y, spec


def robustness(rows, cols, sizes=(6, 9, 12, 15, 21, 24), n_draws=200, seed=0):
    """Held-out macro-F1 at each training size, through the shipped decision rule."""
    dev = [r for r in rows if r["split"] == "dev"]
    y = np.array([r["label"] for r in dev])
    spec = np.array([r["specimen"] for r in dev])
    X = np.array([[r[c] for c in cols] for r in dev])
    rng = np.random.default_rng(seed)

    out = {}
    for k in sizes:
        per = k // 3
        vals = []
        for _ in range(n_draws):
            tr = []
            for o in ts.ORIGINS:
                pool = [i for i in range(len(dev)) if y[i] == o]
                tr += list(rng.choice(pool, per, replace=False))
            te = np.array([i for i in range(len(dev)) if i not in tr])
            sc = StandardScaler().fit(X[tr])
            clf = tm._make_clf().fit(sc.transform(X[tr]), y[tr])
            p = np.array([tm.predict(dev[i], spec[i], sc, clf, cols)[0] for i in te])
            vals.append(ts.macro_f1(y[te], p, np.ones(len(te), bool)))
        out[k] = (float(np.mean(vals)), float(np.std(vals)))
    return out


def main():
    rows = build_rows()
    print(f"{len(rows)} cases · error floor "
          f"{min(r['floor'] for r in rows):.3f}-{max(r['floor'] for r in rows):.3f}\n")

    dev = [r for r in rows if r["split"] == "dev"]
    hard = np.isin(np.array([r["specimen"] for r in dev]), ("gr", "bio"))

    print(f"{'model':26s} {'all':>6s} {'contested':>10s} {'final':>6s} {'miss':>5s}")
    for name, cols in {"frozen (8 features)": tm.FEATURES,
                       "experiment (8 + sig)": tm.FEATURES + ["sig"]}.items():
        pred, y, _ = loo(rows, cols)
        a = ts.macro_f1(y, pred, np.ones(len(y), bool))
        c = ts.macro_f1(y, pred, hard)
        print(f"{name:26s} {a:6.1f} {c:10.1f} {(a + c) / 2:6.1f} {int((pred != y).sum()):5d}")

    print("\nrobustness across stratified splits")
    for name, cols in {"frozen": tm.FEATURES, "8+sig": tm.FEATURES + ["sig"]}.items():
        r = robustness(rows, cols)
        print(f"  {name:8s}" + "".join(f"  n={k}: {m:5.1f}±{s:4.1f}" for k, (m, s) in r.items()))

    # separate submission file; the frozen predictions.csv is untouched
    X = np.array([[r[c] for c in tm.FEATURES + ["sig"]] for r in dev])
    sc = StandardScaler().fit(X)
    clf = tm._make_clf().fit(sc.transform(X), [r["label"] for r in dev])

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "origin"])
        for r in rows:
            x = np.array([[r[c] for c in tm.FEATURES + ["sig"]]])
            p = clf.predict_proba(sc.transform(x))[0]
            ok = [o for o in ts.ALLOWED[r["specimen"]] if o in clf.classes_]
            lab = max(ok, key=lambda o: p[list(clf.classes_).index(o)])
            if r["drift_nm"] > tm.DRIFT_RULE_NM and "instrument" in ok:
                lab = "instrument"
            w.writerow([r["case"], lab])
    print(f"\nwrote {OUT} — frozen predictions.csv untouched")


if __name__ == "__main__":
    main()