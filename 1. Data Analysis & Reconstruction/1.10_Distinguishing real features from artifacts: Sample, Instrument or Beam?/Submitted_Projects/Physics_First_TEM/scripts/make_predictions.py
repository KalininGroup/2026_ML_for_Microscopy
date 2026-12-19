"""Write submission/predictions.csv (case, origin) for the 60 test cases, plus an explained version.

    python scripts/make_predictions.py --model rules --sim results/raw/feat_v1.csv --sim results/raw/feat_v2.csv

The explained file (submission/predictions_explained.csv) adds the reason, an artifact-kind guess and an onset-frame
guess for every case (judged bonus). Dev predictions are written too, for checking.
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
from score_dev import kit_score_on_dev  # noqa: E402
from sib import rules  # noqa: E402


def artifact_kind(r: pd.Series, origin: str, why: str) -> str:
    if origin == "sample":
        return "none"
    if origin == "beam":
        return "knock-on" if r["specimen"] == "gr" else "radiolysis"
    if why.startswith("detector"):
        return "detector defect"
    if why.startswith("unlogged drift"):
        return "unlogged drift"
    return "astigmatism step" if r["spec_aniso_chg_max"] > 2 * max(r["spec_chg_max"], 1e-6) else "focus/optics step"


def onset_frame(r: pd.Series, origin: str) -> int:
    if origin == "sample":
        return -1
    a = json.loads(r["aux"])
    c = np.array(a["chi_cons"], float)
    m = np.array(a.get("step_mask", [True] * len(c)), bool)
    if origin == "beam":
        return 1  # dose-driven: it starts with the first exposure interval
    c = np.where(m, c, -np.inf)
    return int(np.argmax(c)) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rules")
    ap.add_argument("--sim", action="append", required=True)
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--challenge", default="results/raw/feat_challenge.csv")
    ap.add_argument("--out", default="submission/predictions.csv")
    a = ap.parse_args()
    ch = pd.read_csv(ROOT / a.challenge)
    sim = load_sim([ROOT / p for p in a.sim])
    thr = rules.calibrate(sim, a.q)
    pred, why = rules.predict(ch, thr, physics_first=True)
    ch = ch.assign(origin=pred, reason=why)
    ch["artifact_kind"] = [artifact_kind(r, o, w) for (_, r), o, w in zip(ch.iterrows(), pred, why)]
    ch["onset_frame"] = [onset_frame(r, o) for (_, r), o in zip(ch.iterrows(), pred)]
    test = ch[ch.split == "test"].sort_values("case")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    test[["case", "origin"]].to_csv(out, index=False)
    test[["case", "specimen", "origin", "artifact_kind", "onset_frame", "reason"]].to_csv(
        out.with_name("predictions_explained.csv"), index=False)
    dev = ch[ch.split == "dev"]
    dev[["case", "specimen", "origin", "artifact_kind", "onset_frame", "reason"]].to_csv(
        ROOT / "results" / "dev_predictions_rules.csv", index=False)
    (ROOT / "results" / "thresholds_rules.json").write_text(json.dumps(thr, indent=1))
    print("dev (kit scorer):", kit_score_on_dev(dict(zip(dev.case, dev.origin))))
    print("test rows:", len(test), "origins:", test.origin.value_counts().to_dict())
    assert len(test) == 60 and set(test.origin) <= {"sample", "instrument", "beam"}


if __name__ == "__main__":
    main()
