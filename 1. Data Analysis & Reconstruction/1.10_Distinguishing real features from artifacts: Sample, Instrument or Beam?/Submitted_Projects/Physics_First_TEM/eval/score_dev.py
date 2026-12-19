"""Official metric on dev, by wrapping the kit's score_origin.macro_f1, plus bootstrap CIs.

    python eval/score_dev.py predictions.csv          # any csv with case,origin
    python eval/score_dev.py --baseline               # reproduce the public baseline on dev (51.2)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sib.io import CONTESTED, dev_cases, kit_module  # noqa: E402

_so = kit_module("score_origin")


def official(truth: list[str], pred: list[str], specimen: list[str]) -> dict:
    """Same arithmetic as score_origin.score, on arbitrary (truth, pred, specimen) lists (unrounded)."""
    pairs = list(zip(truth, pred))
    hard = [(t, p) for t, p, s in zip(truth, pred, specimen) if s in CONTESTED]
    a, b = _so.macro_f1(pairs), _so.macro_f1(hard)
    return {"all": a, "contested": b, "final": (a + b) / 2}


def official_dict(pred: dict[str, str], cases=None) -> dict:
    cases = cases or dev_cases()
    return official([c.label for c in cases], [pred.get(c.case, "") for c in cases], [c.specimen for c in cases])


def kit_score_on_dev(pred: dict[str, str]) -> dict:
    """Run the kit's own score() with dev rows relabelled as 'test' (exact reproduction check)."""
    truth = [{"case": c.case, "split": "test", "origin": c.label, "specimen": c.specimen} for c in dev_cases()]
    return _so.score(pred, truth)


def bootstrap(truth, pred, specimen, n=2000, seed=0, stratify=True) -> dict:
    """Percentile 95% CIs of all/contested/final, resampling cases (stratified by class)."""
    rng = np.random.default_rng(seed)
    truth, pred, specimen = map(np.asarray, (truth, pred, specimen))
    idx_by = [np.flatnonzero(truth == o) for o in np.unique(truth)] if stratify else [np.arange(len(truth))]
    res = {"all": [], "contested": [], "final": []}
    for _ in range(n):
        ii = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by])
        s = official(list(truth[ii]), list(pred[ii]), list(specimen[ii]))
        for k in res:
            res[k].append(s[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}


def report(pred: dict[str, str], cases=None, n_boot=2000) -> dict:
    cases = cases or dev_cases()
    t = [c.label for c in cases]
    p = [pred.get(c.case, "") for c in cases]
    s = [c.specimen for c in cases]
    point = official(t, p, s)
    ci = bootstrap(t, p, s, n=n_boot)
    return {k: (point[k], ci[k]) for k in point}


def fmt(rep: dict) -> str:
    return "  ".join(f"{k} {v:.1f} [{lo:.1f}, {hi:.1f}]" for k, (v, (lo, hi)) in rep.items())


def baseline_predictions(cases) -> dict[str, str]:
    bl = kit_module("baseline")
    out = {}
    for c in cases:
        f, s = c.load()
        out[c.case] = bl.classify(bl.features(f, s, c.pixel_A))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", nargs="?")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    if a.baseline:
        pred = baseline_predictions(dev_cases())
    else:
        with open(a.pred) as f:
            pred = {r["case"]: r["origin"] for r in csv.DictReader(f)}
    print("kit score_origin:", kit_score_on_dev(pred))
    print("ours (bootstrap 95% CI):", fmt(report(pred)))
