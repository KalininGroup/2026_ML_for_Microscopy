"""Challenge 1.10 -- classifier, exact explanations, and predictions.csv.

Eight physics features plus one rule. The explanation is not a commentary on
the decision: it IS the decision, decomposed exactly. Logistic regression is
linear, so

    logit_class = intercept + sum_j  w_j * (x_j - mean_j) / scale_j

and those per-feature terms are what we print. If they stop summing to the
model's logit we raise instead of printing a story.
"""
from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import tem_series as ts

FEATURES = ["drift_nm", "d_last", "q1", "jump",
            "spec_tot", "spec_ramp", "aniso_step", "hf_trend"]

# 50x the stated 0.02 nm stage readout error: a move this large cannot be the
# log, so it is the microscope rather than the specimen.
DRIFT_RULE_NM = 1.0
CONF_FLOOR = 0.45

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "tem_origin.joblib"

# One neutral sentence per feature, for the value above / below the training
# mean. The sign of the contribution says whether it argued for or against the
# predicted class, so a phrase can never contradict the label.
PHRASE = {
    "drift_nm": ("the image moved {v:.2f} nm beyond the stage log "
                 "({p:.0f}x the readout error)",
                 "the image follows the stage log (residual {v:.2f} nm)"),
    "d_last": ("something still changed after removing the stage motion ({v:.2f})",
               "nothing beyond noise changed after removing the stage motion"),
    "q1": ("the change was already present at frame 1",
           "the change builds up across the series"),
    "jump": ("the change arrives in one step, then stops",
             "no single step dominates"),
    "spec_tot": ("the power spectrum changed substantially ({v:.2f})",
                 "the power spectrum is stable"),
    "spec_ramp": ("spectral change grows monotonically with frame index",
                  "spectral change does not grow with dose"),
    "aniso_step": ("the vertical/horizontal spectral ratio jumps (astigmatism)",
                   "the optics stay vertically/horizontally symmetric"),
    "hf_trend": ("high-frequency content drifts with frame index",
                 "high-frequency content is steady"),
}


# ------------------------------------------------------------- dataset

def build_rows(root=ts.ROOT):
    cases, labels = ts.load_cases(root)
    sign = ts.fit_sign(cases, labels, root)
    rows = []
    for case in sorted(cases):
        frames, stage = ts.load_case(case, root)
        fx = ts.features(frames, stage, float(cases[case]["pixel_A"]), sign)
        rows.append(dict(case=case, split=cases[case]["split"],
                         specimen=cases[case]["specimen"],
                         label=labels.get(case, ""), **fx))
    return rows, sign


# ---------------------------------------------------------------- model

def _make_clf():
    """alpha (= 1/C) on sklearn >= 1.10, C on older ones (Colab)."""
    kw = dict(max_iter=5000, class_weight="balanced")
    try:
        return LogisticRegression(alpha=1.0 / 0.2, **kw)
    except TypeError:
        return LogisticRegression(C=0.2, **kw)


def fit(rows):
    X = np.array([[r[k] for k in FEATURES] for r in rows])
    y = np.array([r["label"] for r in rows])
    scaler = StandardScaler().fit(X)
    clf = _make_clf().fit(scaler.transform(X), y)
    return scaler, clf


def predict(fx, specimen, scaler, clf, features=None):
    """Return (label, confidence, probabilities, which layer decided).

    `features` defaults to the shipped set. The experiment passes its own column
    list, so evaluation and the demo share one decision path.
    """
    cols = FEATURES if features is None else features
    x = np.array([[fx[k] for k in cols]])
    p = clf.predict_proba(scaler.transform(x))[0]
    probs = {o: float(v) for o, v in zip(clf.classes_, p)}
    allowed = [o for o in ts.ALLOWED[specimen] if o in probs]

    if fx["drift_nm"] > DRIFT_RULE_NM and "instrument" in allowed:
        return "instrument", 1.0, probs, "rule"
    lab = max(allowed, key=lambda o: probs[o])
    return lab, probs[lab], probs, "model"
# ------------------------------------------------------- explanation

def explain(fx, label, scaler, clf):
    """Exact additive decomposition of the logit for `label`."""
    x = np.array([[fx[k] for k in FEATURES]])
    z = scaler.transform(x)[0]                     # z > 0 means above the training mean
    k = list(clf.classes_).index(label)
    contrib = clf.coef_[k] * z

    total = clf.intercept_[k] + contrib.sum()
    model_logit = float(clf.decision_function(z.reshape(1, -1))[0][k])
    if abs(total - model_logit) > 1e-6:            # never print a story that disagrees
        raise RuntimeError(f"explanation disagrees with the model ({total:.6f} vs {model_logit:.6f})")

    def phrase(j):
        high, low = PHRASE[FEATURES[j]]
        return (high if z[j] > 0 else low).format(v=fx[FEATURES[j]], p=fx[FEATURES[j]] / 0.02)

    order = np.argsort(-contrib)
    support = [(phrase(j), float(contrib[j])) for j in order if contrib[j] > 0][:3]
    against = [(phrase(j), float(contrib[j])) for j in np.argsort(contrib) if contrib[j] < 0][:1]
    return {"support": support, "against": against}


def format_explanation(exp, label, conf):
    out = [f"called {label} (confidence {conf:.2f})"]
    if exp["support"]:
        out += [f"  for     {t}  [{c:+.2f}]" for t, c in exp["support"]]
    else:
        out.append("  for     no single feature dominates -- the call rests on the combination")
    out += [f"  against {t}  [{c:+.2f}]" for t, c in exp["against"]]
    return "\n".join(out)


# -------------------------------------------------------------- ablation

def rules_only(fx, specimen):
    """The same physics without the model, for the write-up's ablation."""
    ok = ts.ALLOWED[specimen]
    if fx["drift_nm"] > DRIFT_RULE_NM and "instrument" in ok:
        return "instrument"
    if fx["d_last"] < 0.15 and fx["spec_ramp"] < 0.75 and "sample" in ok:
        return "sample"
    if fx["jump"] > 0.45 and "instrument" in ok:
        return "instrument"
    if (fx["ramp"] > 0.75 or fx["spec_ramp"] > 0.75) and "beam" in ok:
        return "beam"
    return "sample" if "sample" in ok else sorted(ok)[0]


# ---------------------------------------------------------------- main

def main():
    rows, sign = build_rows()
    print(f"stage-log -> image-motion sign: {sign:+.0f}   ({len(rows)} cases)")

    dev = [r for r in rows if r["split"] == "dev"]
    y = np.array([r["label"] for r in dev])
    spec = np.array([r["specimen"] for r in dev])
    hard = np.isin(spec, ("gr", "bio"))

    def score(pred):
        a = ts.macro_f1(y, pred, np.ones(len(y), bool))
        c = ts.macro_f1(y, pred, hard)
        return a, c, (a + c) / 2

    # leave-one-out over the 30 labelled cases
    pred, conf, exp = [], [], []
    for i in range(len(dev)):
        scaler, clf = fit([r for j, r in enumerate(dev) if j != i])
        lab, c, _, _ = predict(dev[i], spec[i], scaler, clf)
        pred.append(lab); conf.append(c); exp.append(explain(dev[i], lab, scaler, clf))
    pred, conf = np.array(pred), np.array(conf)

    a, c, s = score(pred)
    print(f"\nLOO on 30 dev cases: all={a:.1f}  contested={c:.1f}  final={s:.1f}  "
          f"misses={int((pred != y).sum())}/30")

    rp = np.array([rules_only(r, r["specimen"]) for r in dev])
    ra, rc, rs = score(rp)
    print(f"same physics, rules only (no model): all={ra:.1f}  contested={rc:.1f}  final={rs:.1f}")
    print(f"  the model's entire gain is on contested specimens: {rc:.1f} -> {c:.1f}")

    print("\nconfidence vs accuracy (leave-one-out calls)")
    print(f"{'threshold':>10s} {'coverage':>9s} {'accuracy':>9s}")
    for t in (0.0, CONF_FLOOR, 0.55, 0.65):
        keep = conf >= t
        print(f"{t:10.2f} {100 * keep.mean():8.0f}% "
              f"{100 * (pred[keep] == y[keep]).mean():8.0f}%")

    print("\nwhy the misses were missed (explanation is the model's own decomposition)")
    for i in range(len(dev)):
        if pred[i] != y[i]:
            print(f"\n  {dev[i]['case']}  truth={y[i]}  " + format_explanation(exp[i], pred[i], conf[i]))

    # fit on everything labelled, save, and write the submission
    scaler, clf = fit(dev)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "clf": clf, "features": FEATURES,
                 "drift_rule_nm": DRIFT_RULE_NM}, MODEL_PATH)

    out = ROOT / "predictions.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "origin"])
        for r in rows:
            w.writerow([r["case"], predict(r, r["specimen"], scaler, clf)[0]])
    print(f"\nwrote {out} ({len(rows)} rows) and {MODEL_PATH}")
    print("  dev rows are in-sample; the number to quote is the LOO score above.")


if __name__ == "__main__":
    main()