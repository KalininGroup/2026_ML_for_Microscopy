"""Know when to stop (MicHack3 challenge 3.19): measure, bound the error, decide.

Method, fixed before looking at held-out specimens:

1. Measurement. A LightGBM pixel classifier on multi-scale filter features
   (intensity, edges, Hessian texture; sigma 1-16 px) of each acquired view, after
   the starter's per-image 1st/99th percentile normalization. One model per set of
   acquired views, so SE and BSE features are fused once both are acquired.
   Fraction = share of pixels with p(carbide) > 0.5.

2. Uncertainty. Three image-only signals per measurement (all fractions in [0, 1]):
     band   - share of pixels with 0.2 < p < 0.8 (area the model is unsure about)
     ens    - std of fractions from models trained on random halves of the training
              regions (sensitivity to which regions were used for training)
     spread - range of the single-view estimates of the views acquired so far
   Bound u = q * (a + band + ens + spread). q is a split-conformal quantile of
   |error| / signal over cross-fitted training predictions (train on one training
   specimen, score the other). Those models see half the final model's data, so the
   bound errs on the conservative side.

3. Policy. Sequential, per region, using only current and past observations. Start
   with low-dwell BSE. Accept when u <= tolerance. Otherwise request the next view in
   an order learned from the training cross-fit (largest mean error reduction per unit
   cost). Abstain when views (or budget) run out with u still above tolerance.

The starter's Dataset, Replay (label-free) and summarize() are reused unchanged, so the
numbers are comparable with docs/baseline-results.md.
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
from skimage.feature import multiscale_basic_features

STARTER = Path(__file__).resolve().parents[1] / "starter"
sys.path.insert(0, str(STARTER / "src"))
from reliable_sem.core import Replay, normalize  # noqa: E402

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
START = "bse_low"
SEED = 0
SAMPLE_PER_ROI = 40000  # fixed pixel sample per region (same pixels for every view)
FIT_PER_ROI = 20000  # pixels per region drawn from that sample for one model
N_BAGS = 4
STRIDE = 2  # ensemble/single-view fractions on a 2x2-strided grid (speed)
FLOOR = 0.02  # a: keeps the bound from collapsing when all signals are ~0
CONFORMAL_LEVEL = 0.8
LGB_PARAMS = dict(
    objective="binary", learning_rate=0.1, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_estimators=200, verbose=-1, n_jobs=4,
)


def canon(views):
    return tuple(v for v in VIEWS if v in views)


def view_sets():
    """Every set of views that contains the starting view."""
    others = [v for v in VIEWS if v != START]
    return [canon((START, *c)) for k in range(4) for c in itertools.combinations(others, k)]


# ---------------------------------------------------------------- features ----


def view_features(image: np.ndarray) -> np.ndarray:
    """(H, W, 21) float32: normalized intensity + multi-scale filters."""
    a = normalize(image).astype(np.float32)
    f = multiscale_basic_features(
        a, intensity=True, edges=True, texture=True, sigma_min=1, sigma_max=16,
        num_sigma=5,
    )
    return np.concatenate([a[..., None], f.astype(np.float32)], axis=-1)


class PixelBank:
    """Training pixels: one fixed sample per region, features for every view.

    Labels are read only through `labels_of`, which callers use for training ROIs.
    """

    def __init__(self, dataset, regions, seed=SEED):
        rng = np.random.default_rng(seed)
        self.x, self._y = {}, {}
        for r in regions:
            roi = r["roi"]
            shape = dataset.image(roi, START).shape
            idx = rng.choice(shape[0] * shape[1], SAMPLE_PER_ROI, replace=False)
            for v in VIEWS:
                f = view_features(dataset.image(roi, v))
                self.x[(roi, v)] = f.reshape(-1, f.shape[-1])[idx]
            self._y[roi] = dataset.label(roi).reshape(-1)[idx]

    def features(self, roi, views):
        return np.concatenate([self.x[(roi, v)] for v in canon(views)], axis=1)

    def labels_of(self, roi):
        return self._y[roi]


# ------------------------------------------------------------------ models ----


class PixelModel:
    def __init__(self, views, seed):
        self.views, self.seed = canon(views), seed

    def fit(self, rois, bank):
        rng = np.random.default_rng(self.seed)
        xs, ys = [], []
        for roi in rois:
            pick = rng.choice(SAMPLE_PER_ROI, FIT_PER_ROI, replace=False)
            xs.append(bank.features(roi, self.views)[pick])
            ys.append(bank.labels_of(roi)[pick])
        self.model = lgb.LGBMClassifier(random_state=self.seed, **LGB_PARAMS)
        self.model.fit(np.concatenate(xs), np.concatenate(ys).astype(np.uint8))
        return self

    def proba(self, x):
        h, w, c = x.shape
        return self.model.predict_proba(x.reshape(-1, c))[:, 1].reshape(h, w)


@dataclass
class Measurement:
    views: tuple
    fraction: float
    mask: np.ndarray = field(repr=False)
    band: float
    ens: float
    spread: float
    singles: dict

    def signal(self, floor=FLOOR):
        return floor + self.band + self.ens + self.spread


class Measurer:
    """Full model and half-data ensemble per view set, plus single-view models."""

    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, rois, bank):
        rng = np.random.default_rng(self.seed)
        rois = list(rois)
        half = max(1, len(rois) // 2)
        bags = [list(rng.choice(rois, half, replace=False)) for _ in range(N_BAGS)]
        self.full, self.bags = {}, {}
        for vs in set(view_sets()) | {(v,) for v in VIEWS}:
            self.full[vs] = PixelModel(vs, self.seed).fit(rois, bank)
        for vs in view_sets():
            self.bags[vs] = [PixelModel(vs, self.seed + 1 + b).fit(bag, bank)
                             for b, bag in enumerate(bags)]
        return self

    def measure(self, feats: dict) -> Measurement:
        """feats: {view: (H, W, C) features} for the views acquired so far."""
        vs = canon(feats)
        x = np.concatenate([feats[v] for v in vs], axis=-1)
        mask = self.full[vs].proba(x) > 0.5
        xs = x[::STRIDE, ::STRIDE]
        p_sub = self.full[vs].proba(xs)
        band = float(((p_sub > 0.2) & (p_sub < 0.8)).mean())
        ens = float(np.std([(m.proba(xs) > 0.5).mean() for m in self.bags[vs]]))
        singles = {v: float((self.full[(v,)].proba(feats[v][::STRIDE, ::STRIDE]) > 0.5).mean())
                   for v in vs}
        spread = float(np.ptp(list(singles.values()))) if len(vs) > 1 else 0.0
        return Measurement(vs, float(mask.mean()), mask, band, ens, spread, singles)


# ------------------------------------------------------------- calibration ----


@dataclass
class Calibration:
    q: float
    order: list
    rows: list = field(repr=False)


def cost_of(region, view):
    return region["views"][view]["dwell_s"] * 1e6 * np.prod(region["crop_yxhw"][-2:])


def calibrate(train_regions, bank, dataset):
    """Cross-fit between training specimens -> conformal scale q and view order."""
    rows = []
    for held in sorted({r["specimen"] for r in train_regions}):
        fit_rois = [r["roi"] for r in train_regions if r["specimen"] != held]
        m = Measurer().fit(fit_rois, bank)
        for r in (r for r in train_regions if r["specimen"] == held):
            truth = float(dataset.label(r["roi"]).mean())  # training label
            feats = {v: view_features(dataset.image(r["roi"], v)) for v in VIEWS}
            for vs in view_sets():
                meas = m.measure({v: feats[v] for v in vs})
                rows.append(dict(roi=r["roi"], specimen=r["specimen"], views=vs,
                                 fraction=meas.fraction, truth=truth,
                                 err=abs(meas.fraction - truth), band=meas.band,
                                 ens=meas.ens, spread=meas.spread,
                                 signal=meas.signal()))
    ratios = np.sort([x["err"] / x["signal"] for x in rows])
    k = min(len(ratios), int(np.ceil(CONFORMAL_LEVEL * (len(ratios) + 1))))
    q = float(ratios[k - 1])
    err = {(x["roi"], x["views"]): x["err"] for x in rows}
    by_roi = {r["roi"]: r for r in train_regions}
    rois = sorted({x["roi"] for x in rows})
    current, order, remaining = (START,), [], [v for v in VIEWS if v != START]
    while remaining:
        def gain(v):
            nxt = canon((*current, v))
            drop = np.mean([err[(r, current)] - err[(r, nxt)] for r in rois])
            return drop / np.mean([cost_of(by_roi[r], v) for r in rois])
        best = max(remaining, key=gain)
        order.append(best)
        remaining.remove(best)
        current = canon((*current, best))
    return Calibration(q, order, rows)


# ------------------------------------------------------------------ policy ----


@dataclass
class Decision:
    fraction: float
    mask: np.ndarray = field(repr=False)
    bound_pp: float
    accepted: bool
    requested: list
    trace: list


def run_policy(region, loader, measurer, cal, tolerance_pp=5.0, max_extra=3,
               force_accept=False, budget=float("inf")):
    """Sequential stop rule for one held-out region through the label-free Replay."""
    replay = Replay(region, loader, budget=budget)
    feats, trace = {}, []
    order = cal.order[:max_extra]
    feats[START] = view_features(replay.request(START).image)
    while True:
        meas = measurer.measure(feats)
        bound = 100 * cal.q * meas.signal()
        trace.append(dict(views="+".join(meas.views), fraction=meas.fraction,
                          bound_pp=bound, cost=replay.cost))
        if bound <= tolerance_pp:
            accepted = True
            break
        nxt = next((v for v in order if v not in feats), None)
        if nxt is None:
            accepted = force_accept
            break
        try:
            obs = replay.request(nxt)
        except ValueError:  # budget exhausted
            accepted = force_accept
            break
        feats[nxt] = view_features(obs.image)
    return Decision(meas.fraction, meas.mask, bound, accepted, list(replay.requested),
                    trace), replay
