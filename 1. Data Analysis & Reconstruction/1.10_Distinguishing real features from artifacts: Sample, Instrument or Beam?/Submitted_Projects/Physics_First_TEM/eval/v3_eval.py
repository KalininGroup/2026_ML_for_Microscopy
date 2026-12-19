"""Additional analysis (not the submission): synthetic set v3, where `beam` is decided by TEM-view's own
dose-dependent damage, so a classifier can *learn* the dose dependence instead of having it imposed.

    python eval/v3_eval.py [--out results/v3_eval.json]

Compared on dev (external test; dev never used for fitting or thresholds):
- classifiers (logistic, gradient boosting; MAIN features) trained on v3, on v1+v2 and on v1+v2+v3,
  each without and with the declared dose principle imposed;
- the same classifiers without the dose priors (image_only) to see whether dose is learned;
- rules calibrated on v3 (null test first, physics first).
Imposed principle (same as rules/prompt v1): if the specimen is beam-sensitive and (knock-on p > 0.5 or
radiolysis q >= 1 - e^-1/2), the label is beam unless the classifier gives instrument > 0.5; otherwise the label is
the more probable of sample / instrument.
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
from evaluate import load_sim  # noqa: E402
from score_dev import bootstrap, official  # noqa: E402
from sib import rules  # noqa: E402
from sib.models import ABLATIONS, ORIGINS, SimModel, apply_facts  # noqa: E402

RAW = ROOT / "results" / "raw"


def principle_fires(df: pd.DataFrame) -> np.ndarray:
    sens = df["pri_beam_resistant"].values < 0.5
    return sens & ((df["pri_knockon_p"].values > 0.5) | (df["pri_radiolysis_q"].values >= rules.RADIOLYSIS_Q))


def impose(P: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    fire = principle_fires(df)
    out = np.where(P[:, 0] >= P[:, 1], "sample", "instrument").astype(object)
    out[fire] = np.where(P[fire, 1] > 0.5, "instrument", "beam")
    out[df["specimen"].values == "mof"] = "beam"
    return out.astype(str)


def score(name, t, p, sp, res):
    s, ci = official(t, list(p), sp), bootstrap(t, list(p), sp)
    res[name] = {"all": s["all"], "contested": s["contested"], "final": s["final"], "ci": ci["final"]}
    print(f"{name:52s} all {s['all']:5.1f} contested {s['contested']:5.1f} final {s['final']:5.1f} [{ci['final'][0]:.1f}, {ci['final'][1]:.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v3_eval.json")
    a = ap.parse_args()
    ch = pd.read_csv(RAW / "feat_challenge.csv")
    dev = ch[ch.split == "dev"].reset_index(drop=True)
    t, sp = list(dev.label), list(dev.specimen)
    sets = {"v3": [RAW / "feat_v3.csv"], "v1+v2": [RAW / "feat_v1.csv", RAW / "feat_v2.csv"],
            "v1+v2+v3": [RAW / "feat_v1.csv", RAW / "feat_v2.csv", RAW / "feat_v3.csv"]}
    res = {}
    v3 = load_sim(sets["v3"])
    res["v3_composition"] = v3.groupby(["specimen", "label"]).size().unstack(fill_value=0).to_dict()
    print(v3.groupby(["specimen", "label"]).size().unstack(fill_value=0))
    for sname, paths in sets.items():
        sim = load_sim(paths)
        for kind in ("logreg", "hgb"):
            for abl in ("main", "image_only"):
                m = SimModel(ABLATIONS[abl], kind).fit(sim)
                P = apply_facts(m.proba(dev), dev)
                score(f"{kind} {abl} on {sname}, no principle", t, ORIGINS[P.argmax(1)], sp, res)
                if abl == "main":
                    score(f"{kind} {abl} on {sname}, principle imposed", t, impose(P, dev), sp, res)
                if kind == "logreg" and abl == "main":
                    lr = m.m[-1]
                    w = dict(zip(m.cols, np.abs(lr.coef_).max(0).round(3).tolist()))
                    res[f"logreg_weights_{sname}"] = {k: w[k] for k in ("pri_knockon_p", "pri_radiolysis_q", "pri_log_dose_rate")}
                    print("   |weight| of dose priors:", res[f"logreg_weights_{sname}"])
        for pf in (False, True):
            thr = rules.calibrate(sim, 0.99)
            score(f"rules {'physics-first' if pf else 'null-first'} q0.99 on {sname}", t, rules.predict(dev, thr, pf)[0], sp, res)
    (ROOT / a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
