"""Outer validation protocols with strict train/validation separation.

Protocols
---------
repeated_stratified   R x 5-fold stratified CV; each case is predicted R times.
loso                  leave-one-specimen-out (6 folds).
l2so                  leave-two-specimens-out (all 15 specimen pairs); each case predicted 5 times.

Only ``estimator.fit`` sees the training fold.  The validation fold is used solely for
``predict_proba``.  The fitted estimator is discarded after each fold.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold

from src.phase3b.config import ORIGINS
from src.phase3b.data import Dataset
from src.phase3b.models import aligned_proba
from src.phase3b.scoring import full_metrics

SPLIT_SEED = 20261218


def outer_splits(protocol: str, y: np.ndarray, groups: np.ndarray, n_repeats: int = 10) -> list[tuple]:
    """Return a list of (repeat, train_idx, valid_idx); identical for every model compared."""
    idx = np.arange(len(y))
    if protocol == "repeated_stratified":
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=SPLIT_SEED)
        return [(i // 5, tr, va) for i, (tr, va) in enumerate(cv.split(idx, y))]
    if protocol == "loso":
        return [(0, tr, va) for tr, va in LeaveOneGroupOut().split(idx, y, groups)]
    if protocol == "l2so":
        specimens = sorted(set(groups))
        out = []
        for a, b in itertools.combinations(specimens, 2):
            va = idx[np.isin(groups, [a, b])]
            tr = idx[~np.isin(groups, [a, b])]
            out.append((0, tr, va))
        return out
    raise ValueError(protocol)


def _fit_predict(estimator, X: pd.DataFrame, y: np.ndarray, train, valid):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = clone(estimator).fit(X.iloc[train], y[train])
        proba = aligned_proba(est, X.iloc[valid])
    info = {}
    for attr in ("best_params_", "offsets_", "selected_"):
        target = est
        # Walk common wrapper attributes to surface tuned values for audit tables.
        for _ in range(4):
            if hasattr(target, attr):
                value = getattr(target, attr)
                info[attr] = value.tolist() if isinstance(value, np.ndarray) else value
                break
            target = getattr(target, "base_", getattr(target, "estimator_", None))
            if target is None:
                break
    return valid, proba, info


@dataclass
class CVResult:
    protocol: str
    fold_rows: list[dict] = field(default_factory=list)  # per (repeat, case)
    fold_info: list[dict] = field(default_factory=list)
    aggregated: pd.DataFrame | None = None  # per case, mean class scores


def run_protocol(estimator, data: Dataset, protocol: str, n_repeats: int = 10, n_jobs: int = 6) -> CVResult:
    X = data.X.copy()
    X["specimen"] = data.specimen
    y = np.asarray(data.y)
    splits = outer_splits(protocol, y, data.specimen, n_repeats)
    outputs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(estimator, X, y, tr, va) for _, tr, va in splits)
    result = CVResult(protocol)
    for fold, ((repeat, _, _), (valid, proba, info)) in enumerate(zip(splits, outputs)):
        result.fold_info.append({"fold": fold, "repeat": repeat, **{k: str(v) for k, v in info.items()}})
        for i, p in zip(valid, proba):
            result.fold_rows.append(
                {"fold": fold, "repeat": repeat, "case": data.cases[i], "specimen": data.specimen[i],
                 "origin": y[i], **{f"p_{o}": p[j] for j, o in enumerate(ORIGINS)}}
            )
    rows = pd.DataFrame(result.fold_rows)
    agg = rows.groupby(["case", "specimen", "origin"], as_index=False)[[f"p_{o}" for o in ORIGINS]].mean()
    agg["pred"] = np.array(ORIGINS)[np.argmax(agg[[f"p_{o}" for o in ORIGINS]].to_numpy(), axis=1)]
    # fraction of repeats in which the case was classified correctly (stability)
    rows["pred"] = np.array(ORIGINS)[np.argmax(rows[[f"p_{o}" for o in ORIGINS]].to_numpy(), axis=1)]
    stability = rows.assign(ok=rows.pred == rows.origin).groupby("case")["ok"].mean()
    agg["fraction_correct_across_repeats"] = agg["case"].map(stability)
    result.aggregated = agg
    return result


def summarize(result: CVResult) -> dict:
    """Aggregated (probability-averaged) metrics plus per-repeat distribution."""
    agg = result.aggregated
    summary = {f"agg_{k}": v for k, v in full_metrics(agg.origin, agg.pred, agg.specimen).items()}
    rows = pd.DataFrame(result.fold_rows)
    rows["pred"] = np.array(ORIGINS)[np.argmax(rows[[f"p_{o}" for o in ORIGINS]].to_numpy(), axis=1)]
    if result.protocol in ("repeated_stratified", "l2so"):
        per = []
        group_key = "repeat" if result.protocol == "repeated_stratified" else None
        if group_key:
            for _, g in rows.groupby(group_key):
                per.append(full_metrics(g.origin, g.pred, g.specimen))
        else:
            # l2so: each case appears 5 times; evaluate every (case, fold) prediction jointly
            per.append(full_metrics(rows.origin, rows.pred, rows.specimen))
        for key in ("accuracy", "macro_f1", "contested_macro_f1", "challenge_score",
                    "recall_sample", "recall_instrument", "recall_beam"):
            values = np.array([m[key] for m in per], dtype=float)
            summary[f"rep_mean_{key}"] = float(np.nanmean(values))
            summary[f"rep_sd_{key}"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
            summary[f"rep_min_{key}"] = float(np.nanmin(values))
            summary[f"rep_max_{key}"] = float(np.nanmax(values))
    return summary
