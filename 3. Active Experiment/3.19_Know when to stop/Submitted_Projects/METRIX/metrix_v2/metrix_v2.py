"""METRIX-v2 exploratory variant family (V2a/V2b/V2c). See PREREGISTRATION.md.

Reuses frozen v1 fitting code read-only.  Every variant acquires only bse_low + se_low.
All parameters (fusion weight w, gate thresholds) are selected on training-only inner
cross-fit records.  Deterministic, no API key.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from reliable_sem.core import iou
from reliable_sem.v1 import view_cost
from reliable_sem.v1_final import FinalConfig, fit_final_v1

TOL_PP = 5.0
ACQUIRED = ("bse_low", "se_low")
W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
T_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(11))  # 0.50..1.00
K_GRID = tuple(round(0.02 * i, 2) for i in range(1, 21)) + (float("inf"),)
T_FIXED = 0.70
VARIANTS = ("V2a", "V2b", "V2c")


class AccessViolation(RuntimeError):
    pass


class GuardedStore:
    """Fitting-time image store that refuses held-out ROIs."""

    def __init__(self, store, forbidden_rois):
        self._store = store
        self._forbidden = set(forbidden_rois)

    def __call__(self, roi, view):
        if roi in self._forbidden:
            raise AccessViolation(f"held-out ROI image read during fitting: {roi}")
        return self._store(roi, view)


def guarded_labels(labels, forbidden_rois):
    forbidden = set(forbidden_rois)

    def _labels(roi):
        if roi in forbidden:
            raise AccessViolation(f"held-out label read: {roi}")
        return labels(roi)

    return _labels


class PairOnlyStore:
    """Inference store: releases only the two acquired low-cost views (no bse_high)."""

    def __init__(self, store):
        self._store = store
        self.reads = []

    def __call__(self, roi, view):
        if view not in ACQUIRED:
            raise AccessViolation(f"unacquired view read: {view}")
        self.reads.append((roi, view))
        return self._store(roi, view)


def pair_evidence(v1_model, region, store):
    """Label-free evidence from bse_low + se_low only."""
    roi = region["roi"]
    low_mask = v1_model.base.predict_mask(store(roi, "bse_low"), "bse_low")
    se_mask = v1_model.base.predict_mask(store(roi, "se_low"), "se_low")
    low = float(low_mask.mean())
    se_raw = float(se_mask.mean())
    se = v1_model._se_fraction(se_raw)
    return {
        "roi": roi,
        "specimen": region["specimen"],
        "low_pred": low,
        "se_raw": se_raw,
        "se_pred": se,
        "D": float(1.0 - iou(low_mask, se_mask)),
        "frac_disagree": abs(low - se),
        "cost_proxy": view_cost(region, "bse_low") + view_cost(region, "se_low"),
        "low_mask": low_mask,
    }


def fuse(ev, w):
    return w * ev["low_pred"] + (1.0 - w) * ev["se_pred"]


def _macro_mae(records, w):
    specs = sorted({r["specimen"] for r in records})
    return float(np.mean([
        np.mean([abs(fuse(r, w) - r["truth"]) for r in records if r["specimen"] == s])
        for s in specs
    ]))


def select_w(records):
    scored = [(_macro_mae(records, w), abs(w - 0.5), w) for w in W_GRID]
    return min(scored)[2]


def _utility(records, w, accept_fn):
    u = 0
    for r in records:
        if accept_fn(r):
            u += 1 if 100.0 * abs(fuse(r, w) - r["truth"]) <= TOL_PP else -1
    return u


def select_gate(records, w, grid, key):
    # maximise utility; ties -> larger threshold (higher coverage)
    best = max(grid, key=lambda g: (_utility(records, w, lambda r: r[key] <= g), g))
    return best


@dataclass
class V2Model:
    v1: object
    w: float
    T_b: float
    k_c: float
    training_specimens: tuple
    inner_records: list = field(default_factory=list)


def inner_records(train_regions, store, labels):
    """Training-only cross-fit: fit on one training specimen, evaluate on the other."""
    specs = sorted({r["specimen"] for r in train_regions})
    recs = []
    for h in specs:
        fit_regions = [r for r in train_regions if r["specimen"] != h]
        eval_regions = [r for r in train_regions if r["specimen"] == h]
        m = fit_final_v1(fit_regions, store, labels, FinalConfig())
        for region in eval_regions:
            ev = pair_evidence(m, region, store)
            ev.pop("low_mask")
            ev["truth"] = float(np.asarray(labels(region["roi"]), dtype=bool).mean())
            ev["inner_held"] = h
            recs.append(ev)
    return recs


def fit_v2(train_regions, store, labels):
    """Callers must pass guarded store/labels; only training regions are used."""
    v1 = fit_final_v1(train_regions, store, labels, FinalConfig())
    recs = inner_records(train_regions, store, labels)
    w = select_w(recs)
    T_b = select_gate(recs, w, T_GRID, "D")
    k_c = select_gate(recs, w, K_GRID, "frac_disagree")
    return V2Model(v1, w, T_b, k_c, tuple(sorted({r["specimen"] for r in train_regions})), recs)


def decide(model, ev, variant):
    f = float(fuse(ev, model.w))
    if variant == "V2a":
        acc, gate = ev["D"] <= T_FIXED, f"D<={T_FIXED}"
    elif variant == "V2b":
        acc, gate = ev["D"] <= model.T_b, f"D<={model.T_b}"
    elif variant == "V2c":
        acc, gate = ev["frac_disagree"] <= model.k_c, f"|L-S|<={model.k_c}"
    elif variant == "V2_pair_w":
        acc, gate = True, "always"
    else:
        raise ValueError(variant)
    return {"prediction_fraction": f, "accepted": bool(acc), "gate": gate,
            "requested": "bse_low;se_low", "n_acquisitions": 2, "cost_proxy": ev["cost_proxy"]}
