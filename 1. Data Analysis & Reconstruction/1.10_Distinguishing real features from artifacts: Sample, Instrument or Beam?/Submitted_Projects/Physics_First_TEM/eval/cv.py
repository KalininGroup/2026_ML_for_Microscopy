"""Repeated stratified K-fold and leave-one-out on dev with the official metric.

Each repeat yields one out-of-fold prediction per dev case, hence one official score per repeat. We report the mean
and the 2.5-97.5 percentiles over repeats, plus a stratified bootstrap CI of the pooled out-of-fold predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_dev import bootstrap, official  # noqa: E402

FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def repeated_cv(dev: pd.DataFrame, fit_predict: FitPredict, n_splits=5, n_repeats=20, seed=0) -> dict:
    y = dev["label"].values
    scores, oof_all = [], []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.empty(len(dev), dtype=object)
        for tr, te in skf.split(dev, y):
            oof[te] = fit_predict(dev.iloc[tr], dev.iloc[te])
        s = official(list(y), list(oof), list(dev["specimen"]))
        scores.append(s)
        oof_all.append(oof)
    df = pd.DataFrame(scores)
    return {"mean": df.mean().to_dict(), "p2.5": df.quantile(0.025).to_dict(), "p97.5": df.quantile(0.975).to_dict(),
            "per_repeat": df, "oof": oof_all}


def loo(dev: pd.DataFrame, fit_predict: FitPredict) -> dict:
    y = dev["label"].values
    oof = np.empty(len(dev), dtype=object)
    for i in range(len(dev)):
        tr = np.r_[0:i, i + 1:len(dev)]
        oof[i] = fit_predict(dev.iloc[tr], dev.iloc[[i]])[0]
    s = official(list(y), list(oof), list(dev["specimen"]))
    ci = bootstrap(list(y), list(oof), list(dev["specimen"]))
    return {"score": s, "ci": ci, "oof": oof}


def fmt_cv(res: dict) -> str:
    m, lo, hi = res["mean"], res["p2.5"], res["p97.5"]
    return "  ".join(f"{k} {m[k]:.1f} [{lo[k]:.1f}, {hi[k]:.1f}]" for k in ("all", "contested", "final"))
