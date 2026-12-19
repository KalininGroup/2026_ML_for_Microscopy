"""Evaluate models on dev: (1) trained on synthetic only (dev = external test), (2) dev-only CV, (3) stacker.

    python eval/evaluate.py --sim results/raw/feat_v1.csv [--sim results/raw/feat_v2.csv] --out results/eval_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from cv import fmt_cv, loo, repeated_cv  # noqa: E402
from score_dev import bootstrap, official  # noqa: E402
from sib.models import ABLATIONS, MAIN, ORIGINS, SimModel, apply_facts, make_model, matrix  # noqa: E402


def load_sim(paths, min_vis=None):
    sim = pd.concat([pd.read_csv(p).assign(src=Path(p).stem) for p in paths], ignore_index=True)
    if "error" in sim:
        sim = sim[sim["error"].isna()]
    sim = sim[sim["label"].isin(ORIGINS)]
    if min_vis is not None:
        keep = (sim["label"] == "sample") | (sim["visibility"].fillna(99) >= min_vis)
        sim = sim[keep]
    return sim.reset_index(drop=True)


def score_block(dev, pred, name):
    s = official(list(dev.label), list(pred), list(dev.specimen))
    ci = bootstrap(list(dev.label), list(pred), list(dev.specimen), n=2000)
    line = f"{name:38s} " + "  ".join(f"{k} {s[k]:.1f} [{ci[k][0]:.1f},{ci[k][1]:.1f}]" for k in s)
    print(line)
    return {"score": s, "ci": ci}


def confusion(dev, pred):
    return pd.crosstab(pd.Series(dev.label.values, name="true"), pd.Series(pred, name="pred")).reindex(
        index=ORIGINS, columns=ORIGINS, fill_value=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="append", required=True)
    ap.add_argument("--challenge", default="results/raw/feat_challenge.csv")
    ap.add_argument("--min-vis", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ch = pd.read_csv(ROOT / a.challenge)
    dev = ch[ch.split == "dev"].reset_index(drop=True)
    sim = load_sim([ROOT / p for p in a.sim], a.min_vis)
    print(f"sim n={len(sim)}  ", sim.label.value_counts().to_dict())
    res = {}
    # 0. rules calibrated on synthetic
    from sib import rules
    for pf in (False, True):
      for q in (0.95, 0.99, 0.995):
        thr = rules.calibrate(sim, q)
        pred, why = rules.predict(dev, thr, physics_first=pf)
        res[f"rules_pf{int(pf)}_q{q}"] = score_block(dev, pred, f"rules physics_first={pf} q={q}")
        if q == 0.99:
            print(confusion(dev, pred))
            for c, sp, t, p_, w in zip(dev.case, dev.specimen, dev.label, pred, why):
                if t != p_:
                    print(f"   {c} {sp} {t} -> {p_}: {w}")
    # 1. synthetic-only models
    for kind in ("hgb", "logreg"):
        for ab, cols in ABLATIONS.items():
            m = SimModel(cols, kind).fit(sim)
            P = apply_facts(m.proba(dev), dev)
            pred = ORIGINS[P.argmax(1)]
            res[f"sim_{kind}_{ab}"] = score_block(dev, pred, f"sim {kind} {ab}")
            if ab == "main":
                print(confusion(dev, pred))
                wrong = dev.loc[pred != dev.label.values, ["case", "specimen", "label"]].assign(pred=pred[pred != dev.label.values])
                print(wrong.to_string(index=False))
    # 2. dev-only CV (small logistic on the same features)
    def fp_dev(tr, te, cols=MAIN):
        m = make_model("logreg").fit(matrix(tr, cols), tr.label.values)
        P = m.predict_proba(matrix(te, cols))
        P = P[:, [list(m.classes_).index(o) for o in ORIGINS]]
        return ORIGINS[apply_facts(P, te).argmax(1)]
    r = repeated_cv(dev, fp_dev)
    print(f"{'dev-only logreg CV 5x20':38s} {fmt_cv(r)}")
    res["devcv_logreg"] = {k: r[k] for k in ("mean", "p2.5", "p97.5")}
    # 3. stacker: dev-CV logistic on the synthetic model's log-probabilities + priors
    base = SimModel(MAIN, "hgb").fit(sim)
    Ldev = np.log(np.clip(base.proba(dev), 1e-4, 1))
    dev2 = dev.copy()
    for i, o in enumerate(ORIGINS):
        dev2[f"sim_logp_{o}"] = Ldev[:, i]
    stack_cols = [f"sim_logp_{o}" for o in ORIGINS] + ["pri_knockon_p", "pri_radiolysis_q"]
    from sklearn.linear_model import LogisticRegression

    def fp_stack(tr, te):
        m = LogisticRegression(C=0.3, max_iter=2000).fit(tr[stack_cols].values, tr.label.values)
        P = m.predict_proba(te[stack_cols].values)
        P = P[:, [list(m.classes_).index(o) for o in ORIGINS]]
        return ORIGINS[apply_facts(P, te).argmax(1)]
    r = repeated_cv(dev2, fp_stack)
    print(f"{'stack (sim logp + priors) CV 5x20':38s} {fmt_cv(r)}")
    res["stack"] = {k: r[k] for k in ("mean", "p2.5", "p97.5")}
    if a.out:
        Path(ROOT / a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
