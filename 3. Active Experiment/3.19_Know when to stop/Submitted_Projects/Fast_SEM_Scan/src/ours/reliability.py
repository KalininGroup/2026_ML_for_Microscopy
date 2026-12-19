"""Reliability check (PREREGISTRATION.md section 7): a small ridge model that predicts the
size of the area-fraction error at a state (an ordered view set, bse_low first) from
image-only features of the state's cached probability maps.

The estimate at a state is ours.fuse.fuse_views on its maps (the preregistered fusion).
Features (maps and meta.json entries only, never a label; float64 arithmetic):

  uncertain_share  share of pixels with 0.3 < p < 0.7
  thr_sens         mean(p > 0.4) - mean(p > 0.6)
  boundary_len     4-neighbour pixel pairs of the mask p > 0.5 with different values, per pixel
  sdc              Soft Dice Confidence (arXiv:2402.10665): 2 sum(p y) / sum(p + y), y = 1[p > 0.5]
  tta_spread       population std of the 8 per-transform fractions, mean over the state's views
  disagree_frac    |f_BSE - f_SE|, per-view fractions averaged within each detector
  disagree_pixels  share of pixels where the aligned BSE and SE masks differ

The first four use the state map (the fused map, or the single view's map); when fusion
falls back to the fraction mean (no fused map) they are the mean over the state's own
unshifted per-view maps. The last two exist only if the state has both detectors.

Risk model: ridge on at most 2 standardised features with the algebra of the starter's
QualityGate; predicted error = max(0, x . coef) in pp. Selection inside one outer fold
from its calibration regions by leave-one-region-out absolute error, with the
preregistered fallbacks. Pure functions; numpy, scipy and OpenCV (through ours.fuse)
only; this module never imports torch.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from . import fuse
from .common import VIEWS

TOLERANCE_PP = 5.0  # PREREGISTRATION.md section 6: accept if the predicted error is at most 5 pp
FEATURES = ("uncertain_share", "thr_sens", "boundary_len", "sdc", "tta_spread",
            "disagree_frac", "disagree_pixels")  # numbered order (ties, candidate order)
MAP_FEATURES = FEATURES[:4]
DISAGREEMENT_FEATURES = FEATURES[5:]
FALLBACK_FEATURE = "disagree_frac"  # fallback at states with detector disagreement
STARTER_FEATURES = ("starter_stability", "starter_noise", "starter_contrast")  # comparison only
MAX_FEATURES = 2
PENALTY = 1.0  # on each standardised feature coefficient
INTERCEPT_PENALTY = 1e-6  # effectively unpenalised, as in QualityGate
MIN_SCALE = 1e-5
TIE_EPS = 1e-12
N_TTA = 8
UNCERTAIN = (0.3, 0.7)
THR_SENS = (0.4, 0.6)
DEFAULT_STATES = (("bse_low",), ("bse_low", "se_low"), ("bse_low", "se_low", "bse_high"))


# ------------------------------------------------------------------- states


def detector(view: str) -> str:
    return view.split("_")[0]  # "bse" or "se"


def state_name(state) -> str:
    return "+".join(state)


def check_state(state) -> tuple:
    """A state as a tuple of views: known views, no repeats, bse_low first."""
    views = tuple(state.split("+")) if isinstance(state, str) else tuple(state)
    if not views or views[0] != fuse.REFERENCE:
        raise ValueError(f"state {state_name(views)!r}: the first view must be {fuse.REFERENCE}")
    unknown = [v for v in views if v not in VIEWS]
    if unknown or len(set(views)) != len(views):
        raise ValueError(f"state {state_name(views)!r}: unknown or repeated views (known: {VIEWS})")
    return views


def has_disagreement(state) -> bool:
    return {detector(v) for v in state} >= {"bse", "se"}


def state_feature_names(state) -> list[str]:
    return [f for f in FEATURES if has_disagreement(state) or f not in DISAGREEMENT_FEATURES]


# ----------------------------------------------------------------- features


def _f64(p) -> np.ndarray:
    a = np.asarray(p, dtype=np.float64)  # a float16 sum over 1024^2 pixels would overflow
    if a.ndim != 2:
        raise ValueError(f"a probability map must be 2-D, got shape {a.shape}")
    return a


def uncertain_share(p) -> float:
    a = _f64(p)
    return float(np.mean((a > UNCERTAIN[0]) & (a < UNCERTAIN[1])))


def thr_sens(p) -> float:
    a = _f64(p)
    return float(np.mean(a > THR_SENS[0]) - np.mean(a > THR_SENS[1]))


def boundary_len(p, threshold: float = fuse.THRESHOLD) -> float:
    """4-neighbour pairs with different mask values / number of pixels (the image border
    is not a boundary)."""
    m = _f64(p) > threshold
    pairs = np.count_nonzero(m[1:, :] != m[:-1, :]) + np.count_nonzero(m[:, 1:] != m[:, :-1])
    return pairs / m.size


def sdc(p, threshold: float = fuse.THRESHOLD) -> float:
    """Soft Dice Confidence: 2 sum(p y) / sum(p + y) with y = 1[p > threshold]; 0 if the
    denominator is 0."""
    a = _f64(p)
    y = a > threshold
    denominator = a.sum() + np.count_nonzero(y)
    return 0.0 if denominator == 0 else float(2 * a[y].sum() / denominator)


def map_features(p, threshold: float = fuse.THRESHOLD) -> dict:
    return {"uncertain_share": uncertain_share(p), "thr_sens": thr_sens(p),
            "boundary_len": boundary_len(p, threshold), "sdc": sdc(p, threshold)}


def tta_spread(entries, views) -> float:
    """Population std of a view's 8 member_fraction_p50 values, averaged over the views."""
    spreads = []
    for v in views:
        members = np.asarray(entries[v]["member_fraction_p50"], dtype=np.float64)
        if members.shape != (N_TTA,):
            raise ValueError(f"{v}: expected {N_TTA} member_fraction_p50 values, got {members.shape}")
        spreads.append(members.std())
    return float(np.mean(spreads))


def disagree_frac(per_view_fractions, views) -> float:
    """|f_BSE - f_SE|: each the mean of the per-view fractions over that detector's views."""
    f = {d: np.mean([per_view_fractions[v] for v in views if detector(v) == d]) for d in ("bse", "se")}
    return float(abs(f["bse"] - f["se"]))


def disagree_pixels(maps, state, threshold: float = fuse.THRESHOLD) -> float:
    """Share of pixels where the BSE and SE masks differ after the fusion's alignment
    (ours.fuse.align_views; a view whose alignment failed stays unshifted). A detector's
    mask = (mean of its aligned maps over the views covering the pixel) > threshold; the
    share is over pixels covered by at least one view of each detector."""
    a = fuse.align_views({v: maps[v] for v in state})
    masks, counts = {}, {}
    for d in ("bse", "se"):
        rows = [i for i, v in enumerate(a.views) if detector(v) == d]
        total = a.stack[rows].astype(np.float64).sum(axis=0)  # stack is 0 where not covered
        n = a.covered[rows].sum(axis=0)
        mean = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
        masks[d], counts[d] = mean > threshold, n
    both = (counts["bse"] > 0) & (counts["se"] > 0)
    if not both.any():
        raise ValueError("no pixel is covered by both detectors")
    return float(np.mean(masks["bse"][both] != masks["se"][both]))


@dataclass(frozen=True)
class StateEstimate:
    state: tuple
    fraction: float  # the preregistered fused estimate
    mode: str  # "single", "pixel" or "fraction_mean"
    features: dict  # feature -> value, only the features that exist at the state
    fusion: fuse.Fusion


def state_features(maps, entries, state, threshold: float = fuse.THRESHOLD) -> StateEstimate:
    """Estimate and features of one region at one state. maps: view -> probability map;
    entries: view -> its meta.json entry (member_fraction_p50); extra views are ignored."""
    state = check_state(state)
    own = {v: maps[v] for v in state}
    f = fuse.fuse_views(own, fuse.REFERENCE, threshold)
    if f.fused_map is not None:  # modes single and pixel
        features = map_features(f.fused_map, threshold)
    else:  # fraction_mean: mean over the state's own unshifted maps
        per_view = [map_features(own[v], threshold) for v in state]
        features = {k: float(np.mean([x[k] for x in per_view])) for k in MAP_FEATURES}
    features["tta_spread"] = tta_spread(entries, state)
    if has_disagreement(state):
        features["disagree_frac"] = disagree_frac(f.per_view_fractions, state)
        features["disagree_pixels"] = disagree_pixels(own, state, threshold)
    return StateEstimate(state, f.fraction, f.mode, features, f)


# --------------------------------------------------------------- risk model


def model_name(features) -> str:
    return "+".join(features) if features else "M0"


@dataclass(frozen=True)
class RiskModel:
    """Frozen ridge risk model; the constant model M0 predicts the mean calibration error."""

    features: tuple  # () for M0
    center: tuple
    scale: tuple
    coefficients: tuple  # intercept first; M0: (mean error,)
    constant: bool = False

    def predict(self, features: dict) -> float:
        """Predicted error in pp: max(0, [1, (x - center) / scale] . coefficients). A
        non-finite feature value or raw prediction raises ValueError (max(0, nan) would be
        0, an accept)."""
        x = np.array([features[k] for k in self.features], dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{self.name}: non-finite feature value {dict(zip(self.features, x))}")
        if self.constant:
            raw = float(self.coefficients[0])
        else:
            z = np.r_[1.0, (x - np.asarray(self.center)) / np.asarray(self.scale)]
            raw = float(z @ np.asarray(self.coefficients))
        if not np.isfinite(raw):
            raise ValueError(f"{self.name}: non-finite raw prediction {raw}")
        return max(0.0, raw)

    @property
    def name(self) -> str:
        return model_name(self.features)

    def to_dict(self) -> dict:
        return {"name": self.name, "features": list(self.features), "constant": self.constant,
                "center": list(self.center), "scale": list(self.scale),
                "coefficient_names": ["intercept", *self.features], "coefficients": list(self.coefficients)}

    @classmethod
    def from_dict(cls, d: dict) -> RiskModel:
        return cls(tuple(d["features"]), tuple(d["center"]), tuple(d["scale"]),
                   tuple(d["coefficients"]), bool(d["constant"]))


def ridge_fit(x, y):
    """QualityGate.fit's algebra: centre = mean, scale = max(population std, 1e-5), normal
    equations with diag [1e-6, 1, ..., 1]. Returns (center, scale, coefficients)."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64).reshape(len(y), -1)
    center = x.mean(0)
    scale = np.maximum(x.std(0), MIN_SCALE)
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    penalty = np.diag([INTERCEPT_PENALTY] + [PENALTY] * x.shape[1])
    return center, scale, np.linalg.solve(z.T @ z + penalty, z.T @ y)


def fit_model(table: dict, y, features) -> RiskModel:
    """table: feature -> values per region; y: errors in pp. features () gives M0."""
    y = np.asarray(y, dtype=np.float64)
    features = tuple(features)
    if not features:
        return RiskModel((), (), (), (float(np.mean(y)),), True)
    x = np.column_stack([np.asarray(table[k], dtype=np.float64) for k in features])
    center, scale, coef = ridge_fit(x, y)
    return RiskModel(features, tuple(map(float, center)), tuple(map(float, scale)),
                     tuple(map(float, coef)), False)


def loo_errors(table: dict, y, features) -> np.ndarray:
    """|predicted - actual| for each region, the model (centre and scale included) refitted
    on the other regions."""
    y = np.asarray(y, dtype=np.float64)
    cols = {k: np.asarray(table[k], dtype=np.float64) for k in features}
    out = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        model = fit_model({k: c[keep] for k, c in cols.items()}, y[keep], features)
        out.append(abs(model.predict({k: c[i] for k, c in cols.items()}) - y[i]))
    return np.array(out)


def candidates(available) -> list[tuple]:
    """Every existing selectable feature alone, then every pair; numbered order, pairs in
    lexicographic order of that numbering."""
    available = set(available)
    feats = [f for f in FEATURES if f in available]
    out = []
    for k in range(1, MAX_FEATURES + 1):
        out += list(itertools.combinations(feats, k))
    return out


def fallback_for(available) -> tuple:
    return (FALLBACK_FEATURE,) if FALLBACK_FEATURE in available else ()


def choose(scores: dict, available) -> tuple[tuple, tuple, bool, str]:
    """The preregistered rule on leave-one-out scores (keys: feature tuples, () = M0).
    Best candidate: lowest score; ties (within TIE_EPS) to fewer features, then the fixed
    order. It is chosen only if strictly lower (by more than TIE_EPS) than the fallback:
    disagree_frac alone where it exists, M0 otherwise.
    Returns (chosen, best candidate, fallback used, reason)."""
    available = set(available)
    cands = candidates(available)
    fallback = fallback_for(available)
    if not cands:
        return fallback, None, True, "no candidate feature"
    low = min(scores[c] for c in cands)
    best = next(c for c in cands if scores[c] - low <= TIE_EPS)  # cands: fewer features first
    if best == fallback:
        return best, best, False, f"{model_name(best)} has the lowest leave-one-out score"
    if scores[best] < scores[fallback] - TIE_EPS:
        return best, best, False, (f"lowest leave-one-out score, strictly below the fallback "
                                   f"{model_name(fallback)}")
    return fallback, best, True, (f"best candidate {model_name(best)} ({scores[best]:.6g} pp) is not "
                                  f"strictly below the fallback {model_name(fallback)} "
                                  f"({scores[fallback]:.6g} pp)")


@dataclass(frozen=True)
class Selection:
    model: RiskModel  # the chosen model refitted on all regions
    best: tuple  # best candidate before the fallback rule
    fallback: tuple  # () = M0
    fallback_used: bool
    reason: str
    scores: dict  # feature tuple -> leave-one-out score (pp); () = M0
    loo_errors: dict  # feature tuple -> per-region |predicted - actual| (pp)


def select_model(table: dict, y) -> Selection:
    """Selection of one fold and state from its calibration regions only. table holds the
    features that exist at the state (disagree_frac present = a state with detector
    disagreement)."""
    available = [f for f in FEATURES if f in table]
    errors = {c: loo_errors(table, y, c) for c in [*candidates(available), ()]}
    scores = {c: float(np.mean(e)) for c, e in errors.items()}
    chosen, best, used, reason = choose(scores, available)
    return Selection(fit_model(table, y, chosen), best, fallback_for(available), used, reason,
                     scores, errors)


def calibration_range(table: dict) -> dict:
    return {k: (float(np.min(v)), float(np.max(v))) for k, v in table.items()}


def extrapolated(model: RiskModel, features: dict, ranges: dict) -> dict:
    """For each feature of the model: is the value outside the calibration range?"""
    return {k: not (ranges[k][0] <= features[k] <= ranges[k][1]) for k in model.features}


def spearman(x, y) -> float | None:
    """Spearman rank correlation (average ranks for ties); None when undefined (fewer than
    2 points, or either variable constant)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------- application


def accepted(predicted_error_pp: float, tolerance_pp: float = TOLERANCE_PP) -> bool:
    """Section 6: accept if the predicted error is at most the tolerance."""
    return predicted_error_pp <= tolerance_pp


@dataclass(frozen=True)
class Assessment:
    state: tuple
    fraction: float
    mode: str
    features: dict
    predicted_error_pp: float
    accept: bool


def assess(models: dict, maps, entries, state, threshold: float = fuse.THRESHOLD,
           tolerance_pp: float = TOLERANCE_PP) -> Assessment:
    """A fold's frozen models (state name -> RiskModel) applied to one region's acquired
    maps and meta entries at one state: estimate, features, predicted error, accept."""
    est = state_features(maps, entries, state, threshold)
    predicted = models[state_name(est.state)].predict(est.features)
    return Assessment(est.state, est.fraction, est.mode, est.features, predicted,
                      accepted(predicted, tolerance_pp))


def chosen_models(risk_models: dict, fold: str) -> dict:
    """State name -> chosen RiskModel of one fold, from a loaded risk_models.json."""
    return {name: RiskModel.from_dict(s["chosen"]["model"])
            for name, s in risk_models["folds"][fold]["states"].items()}
