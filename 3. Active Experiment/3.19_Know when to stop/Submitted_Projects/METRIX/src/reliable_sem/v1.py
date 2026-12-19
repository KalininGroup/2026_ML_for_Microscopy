"""Wave 1: image-only calibrated estimators, reliability scores, and sequential policy.

Everything learned here is fitted from training regions only.  Validation and
outer-test labels are passed to the evaluator, never to a fitted model or policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

from .core import iou, normalize, otsu

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
FEATURE_SETS = {
    "starter": ("stability", "noise", "contrast"),
    "sem": (
        "stability",
        "noise",
        "contrast",
        "separation",
        "boundary_density",
        "cal_fraction",
    ),
}


class NormalizedStore:
    """Cache the starter's image-only percentile normalization as float32."""

    def __init__(self, dataset):
        self.dataset = dataset
        self._cache = {}

    def __call__(self, roi, view):
        key = (roi, view)
        if key not in self._cache:
            a = normalize(self.dataset.image(roi, view)).astype(np.float32)
            a.setflags(write=False)
            self._cache[key] = a
        return self._cache[key]


def _hist_stats(image, mask, bins=1024):
    idx = np.minimum((np.asarray(image) * bins).astype(np.int32), bins - 1)
    all_counts = np.bincount(idx.ravel(), minlength=bins)
    truth = np.asarray(mask, dtype=bool)
    pos_counts = np.bincount(idx[truth], minlength=bins)
    return all_counts, pos_counts, int(truth.sum()), int(truth.size)


def _iou_above(all_counts, pos_counts, n_pos, start, bright):
    n = int(all_counts.sum())
    all_above = int(all_counts[start:].sum())
    pos_above = int(pos_counts[start:].sum())
    if bright:
        tp = pos_above
        predicted = all_above
    else:
        tp = n_pos - pos_above
        predicted = n - all_above
    union = predicted + n_pos - tp
    return float(tp / union) if union else 1.0


@dataclass
class BaseThresholdModel:
    parameters: dict

    def predict_mask(self, image, view):
        threshold, bright = self.parameters[view]
        t = otsu(image) if threshold is None else float(threshold)
        mask = np.asarray(image) > t
        return mask if bright else ~mask


def fit_base(regions, store, labels, method="otsu"):
    if method not in ("fitted", "otsu"):
        raise ValueError("method must be 'fitted' or 'otsu'")
    parameters = {}
    for view in VIEWS:
        if method == "otsu":
            scores = {True: [], False: []}
            for region in regions:
                image = store(region["roi"], view)
                truth = labels(region["roi"])
                mask = image > otsu(image)
                scores[True].append(iou(mask, truth))
                scores[False].append(iou(~mask, truth))
            bright = bool(np.mean(scores[True]) >= np.mean(scores[False]))
            parameters[view] = (None, bright)
        else:
            stats = [
                _hist_stats(store(region["roi"], view), labels(region["roi"]))
                for region in regions
            ]
            best = (-1.0, 0.5, True)
            for threshold in np.linspace(0.1, 0.9, 17):
                start = int(np.floor(float(threshold) * 1024))
                for bright in (True, False):
                    score = float(
                        np.mean(
                            [
                                _iou_above(all_c, pos_c, n_pos, start, bright)
                                for all_c, pos_c, n_pos, _ in stats
                            ]
                        )
                    )
                    if score > best[0]:
                        best = (score, float(threshold), bright)
            parameters[view] = (best[1], best[2])
    return BaseThresholdModel(parameters)


@dataclass
class CalibrationModel:
    mode: str
    parameters: dict

    def apply(self, view, raw_fraction):
        params = self.parameters[view]
        if self.mode == "none":
            value = float(raw_fraction)
        elif self.mode in ("offset", "shrink_offset"):
            value = float(raw_fraction) + float(params[0])
        elif self.mode in ("linear", "shrink_linear"):
            value = float(params[0]) + float(params[1]) * float(raw_fraction)
        else:
            raise ValueError(f"Unknown calibration mode: {self.mode}")
        return float(np.clip(value, 0.0, 1.0))


def fit_calibration(raw_by_view, truths, mode="offset", shrink_k=4.0):
    rois = sorted(truths)
    y = np.asarray([truths[r] for r in rois], dtype=float)
    params = {}
    if mode == "none":
        params = {view: (0.0,) for view in raw_by_view}
    elif mode in ("offset", "shrink_offset"):
        offsets = {}
        for view in raw_by_view:
            raw = np.asarray([raw_by_view[view][r] for r in rois], dtype=float)
            offsets[view] = float(np.mean(y - raw))
        global_offset = float(np.mean(list(offsets.values())))
        n = len(rois)
        for view, offset in offsets.items():
            if mode == "shrink_offset":
                offset = (n * offset + shrink_k * global_offset) / (n + shrink_k)
            params[view] = (float(offset),)
    elif mode in ("linear", "shrink_linear"):
        for view in raw_by_view:
            raw = np.asarray([raw_by_view[view][r] for r in rois], dtype=float)
            mx, my = float(raw.mean()), float(y.mean())
            var = float(np.mean((raw - mx) ** 2))
            cov = float(np.mean((raw - mx) * (y - my)))
            if var < 1e-8:
                slope_raw = 1.0
            else:
                slope_raw = float(np.clip(cov / var, 0.25, 4.0))
            if mode == "linear":
                slope = slope_raw
            else:
                n = len(rois)
                slope = (n * slope_raw + shrink_k * 1.0) / (n + shrink_k)
            intercept = float(my - slope * mx)
            params[view] = (intercept, float(slope))
    else:
        raise ValueError(f"Unknown calibration mode: {mode}")
    return CalibrationModel(mode, params)


def feature_vector(image, view, base, calibrated_fraction, feature_set="sem"):
    image = np.asarray(image)
    threshold, bright = base.parameters[view]
    t = otsu(image) if threshold is None else float(threshold)

    def fraction_above(th):
        mask = image > th
        return float(mask.mean() if bright else (~mask).mean())

    stability = abs(
        fraction_above(min(1.0, t + 0.04)) - fraction_above(max(0.0, t - 0.04))
    )
    noise = float(np.std(image - gaussian_filter(image, 1.0)))
    contrast = float(np.std(image))
    if feature_set == "starter":
        return np.asarray([stability, noise, contrast], dtype=float)
    if feature_set != "sem":
        raise ValueError(f"Unknown feature set: {feature_set}")

    mask = base.predict_mask(image, view)
    p = float(mask.mean())
    total_var = float(np.var(image))
    mean_pos = float(image[mask].mean()) if mask.any() else 0.0
    mean_neg = float(image[~mask].mean()) if (~mask).any() else 0.0
    between = p * (1.0 - p) * (mean_pos - mean_neg) ** 2
    separation = float(between / max(total_var, 1e-12))
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=1)
    boundary_density = float((mask ^ eroded).mean())
    return np.asarray(
        [
            stability,
            noise,
            contrast,
            separation,
            boundary_density,
            float(calibrated_fraction),
        ],
        dtype=float,
    )


@dataclass
class RidgeRiskModel:
    alpha: float = 1.0
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    coefficients: np.ndarray | None = None

    def fit(self, features, target):
        x = np.atleast_2d(np.asarray(features, dtype=float))
        y = np.asarray(target, dtype=float)
        if x.shape[1] == 0 or len(x) != len(y):
            raise ValueError("Invalid risk-model training arrays")
        self.center = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-6)
        z = (x - self.center) / self.scale
        design = np.column_stack([np.ones(len(z)), z])
        penalty = np.diag([1e-8] + [float(self.alpha)] * z.shape[1])
        self.coefficients = np.linalg.solve(
            design.T @ design + penalty, design.T @ y
        )
        return self

    def predict(self, features):
        x = np.atleast_2d(np.asarray(features, dtype=float))
        z = (x - self.center) / self.scale
        design = np.column_stack([np.ones(len(z)), z])
        return np.maximum(0.0, design @ self.coefficients)

    def predict_one(self, features):
        return float(self.predict(np.asarray(features, dtype=float).reshape(1, -1))[0])


@dataclass(frozen=True)
class V1Config:
    method: str = "otsu"
    calibration: str = "offset"
    feature_set: str = "sem"
    risk_alpha: float = 1.0
    stage2_alpha: float = 1.0


@dataclass
class RegionEvidence:
    roi: str
    specimen: str
    low_pred: float
    se_pred: float
    high_pred: float
    risk_low: float
    risk_se: float
    risk_high: float
    stage2_risk: float
    disagreement_pp: float
    low_cost: float
    se_cost: float
    high_cost: float
    low_mask: np.ndarray
    se_mask: np.ndarray
    high_mask: np.ndarray


def view_cost(region, view):
    h, w = region["crop_yxhw"][-2:]
    return float(region["views"][view]["dwell_s"]) * 1e6 * float(h * w)


class V1Model:
    def __init__(
        self,
        config,
        base,
        calibration,
        risk_low,
        risk_se,
        risk_high,
        stage2,
        training_specimens,
    ):
        self.config = config
        self.base = base
        self.calibration = calibration
        self.risk_low = risk_low
        self.risk_se = risk_se
        self.risk_high = risk_high
        self.stage2 = stage2
        self.training_specimens = set(training_specimens)

    def _view_prediction(self, image, view, risk_model):
        mask = self.base.predict_mask(image, view)
        raw = float(mask.mean())
        prediction = self.calibration.apply(view, raw)
        features = feature_vector(
            image, view, self.base, prediction, self.config.feature_set
        )
        risk = risk_model.predict_one(features)
        return prediction, mask, risk

    def evidence(self, region, store):
        """Return image-only evidence for one ROI; no labels are accepted here."""
        roi = region["roi"]
        low_pred, low_mask, risk_low = self._view_prediction(
            store(roi, "bse_low"), "bse_low", self.risk_low
        )
        se_pred, se_mask, risk_se = self._view_prediction(
            store(roi, "se_low"), "se_low", self.risk_se
        )
        high_pred, high_mask, risk_high = self._view_prediction(
            store(roi, "bse_high"), "bse_high", self.risk_high
        )
        disagreement_pp = 100.0 * abs(low_pred - se_pred)
        stage2_risk = self.stage2.predict_one(
            [risk_low, risk_se, disagreement_pp]
        )
        return RegionEvidence(
            roi=roi,
            specimen=region["specimen"],
            low_pred=low_pred,
            se_pred=se_pred,
            high_pred=high_pred,
            risk_low=risk_low,
            risk_se=risk_se,
            risk_high=risk_high,
            stage2_risk=stage2_risk,
            disagreement_pp=disagreement_pp,
            low_cost=view_cost(region, "bse_low"),
            se_cost=view_cost(region, "se_low"),
            high_cost=view_cost(region, "bse_high"),
            low_mask=low_mask,
            se_mask=se_mask,
            high_mask=high_mask,
        )


def _fit_risks_from_records(records, truths, calibration, config, store):
    """Fit single-view and stage-2 risk heads from cross-fitted training records."""
    features = {view: [] for view in VIEWS}
    errors = {view: [] for view in VIEWS}
    for record in records:
        region = record["region"]
        roi = region["roi"]
        base = record["base"]
        for view in VIEWS:
            prediction = calibration.apply(view, record["raw"][view])
            features[view].append(
                feature_vector(
                    store(roi, view),
                    view,
                    base,
                    prediction,
                    config.feature_set,
                )
            )
            errors[view].append(100.0 * abs(prediction - truths[roi]))
    risk_low = RidgeRiskModel(alpha=config.risk_alpha).fit(
        features["bse_low"], errors["bse_low"]
    )
    risk_se = RidgeRiskModel(alpha=config.risk_alpha).fit(
        features["se_low"], errors["bse_low"]
    )
    risk_high = RidgeRiskModel(alpha=config.risk_alpha).fit(
        features["bse_high"], errors["bse_high"]
    )
    stage_x, stage_y = [], []
    for index, record in enumerate(records):
        roi = record["region"]["roi"]
        risk_l = risk_low.predict_one(features["bse_low"][index])
        risk_s = risk_se.predict_one(features["se_low"][index])
        low_pred = calibration.apply("bse_low", record["raw"]["bse_low"])
        se_pred = calibration.apply("se_low", record["raw"]["se_low"])
        disagreement_pp = 100.0 * abs(low_pred - se_pred)
        stage_x.append([risk_l, risk_s, disagreement_pp])
        stage_y.append(100.0 * abs(low_pred - truths[roi]))
    stage2 = RidgeRiskModel(alpha=config.stage2_alpha).fit(stage_x, stage_y)
    return risk_low, risk_se, risk_high, stage2


def fit_v1(regions, store, labels, config, crossfit=True):
    """Fit estimator, calibration and reliability from training regions only.

    When at least two training specimens exist, calibration and reliability
    targets come from specimen-held-out cross-fitting inside the training set.
    With one training specimen (inner loop) they are in-sample, and validation
    is still on an unseen specimen.
    """
    specimens = sorted({r["specimen"] for r in regions})
    truths = {r["roi"]: float(labels(r["roi"]).mean()) for r in regions}
    if crossfit and len(specimens) >= 2:
        records = []
        for held_in in specimens:
            inner_train = [r for r in regions if r["specimen"] != held_in]
            inner_eval = [r for r in regions if r["specimen"] == held_in]
            if not inner_train:
                continue
            base = fit_base(inner_train, store, labels, config.method)
            for region in inner_eval:
                roi = region["roi"]
                raw = {}
                for view in VIEWS:
                    raw[view] = float(base.predict_mask(store(roi, view), view).mean())
                records.append({"region": region, "base": base, "raw": raw})
    else:
        base = fit_base(regions, store, labels, config.method)
        records = []
        for region in regions:
            roi = region["roi"]
            raw = {}
            for view in VIEWS:
                raw[view] = float(base.predict_mask(store(roi, view), view).mean())
            records.append({"region": region, "base": base, "raw": raw})

    raw_by_view = {
        view: {record["region"]["roi"]: record["raw"][view] for record in records}
        for view in VIEWS
    }
    calibration = fit_calibration(raw_by_view, truths, config.calibration)
    risk_low, risk_se, risk_high, stage2 = _fit_risks_from_records(
        records, truths, calibration, config, store
    )
    final_base = fit_base(regions, store, labels, config.method)
    return V1Model(
        config,
        final_base,
        calibration,
        risk_low,
        risk_se,
        risk_high,
        stage2,
        training_specimens=specimens,
    )


@dataclass(frozen=True)
class PolicyParams:
    tau_low: float = 5.0
    tau_se: float = 5.0
    agree_pp: float = 10.0
    tau_high: float = 5.0
    use_se: bool = True
    abstain: bool = True


def decide_sequential(evidence, params):
    cost = evidence.low_cost
    actions = ["bse_low"]
    if evidence.risk_low <= params.tau_low:
        return {
            "prediction_fraction": evidence.low_pred,
            "mask_view": "low",
            "accepted": True,
            "reason": "accept_low",
            "requested": ";".join(actions),
            "cost_proxy": cost,
            "risk_at_stop_pp": evidence.risk_low,
        }
    if params.use_se:
        actions.append("se_low")
        cost += evidence.se_cost
        if (
            evidence.stage2_risk <= params.tau_se
            and evidence.disagreement_pp <= params.agree_pp
        ):
            return {
                "prediction_fraction": evidence.low_pred,
                "mask_view": "low",
                "accepted": True,
                "reason": "accept_se_agreement",
                "requested": ";".join(actions),
                "cost_proxy": cost,
                "risk_at_stop_pp": evidence.stage2_risk,
            }
    actions.append("bse_high")
    cost += evidence.high_cost
    accepted = (not params.abstain) or (evidence.risk_high <= params.tau_high)
    return {
        "prediction_fraction": evidence.high_pred,
        "mask_view": "high",
        "accepted": bool(accepted),
        "reason": "accept_high" if accepted else "abstain_high",
        "requested": ";".join(actions),
        "cost_proxy": cost,
        "risk_at_stop_pp": evidence.risk_high,
    }


def decision_mask(evidence, decision):
    if decision["mask_view"] == "low":
        return evidence.low_mask
    if decision["mask_view"] == "high":
        return evidence.high_mask
    return evidence.se_mask


def fixed_low_decision(evidence):
    return {
        "prediction_fraction": evidence.low_pred,
        "mask_view": "low",
        "accepted": True,
        "reason": "fixed_low",
        "requested": "bse_low",
        "cost_proxy": evidence.low_cost,
        "risk_at_stop_pp": evidence.risk_low,
    }


def fixed_high_decision(evidence):
    return {
        "prediction_fraction": evidence.high_pred,
        "mask_view": "high",
        "accepted": True,
        "reason": "fixed_high",
        "requested": "bse_low;bse_high",
        "cost_proxy": evidence.low_cost + evidence.high_cost,
        "risk_at_stop_pp": evidence.risk_high,
    }


def evaluate_decision(policy_name, evidence, decision, truth_mask, tolerance_pp=5.0):
    reference = float(np.asarray(truth_mask, dtype=bool).mean())
    prediction = float(decision["prediction_fraction"])
    error_pp = 100.0 * abs(prediction - reference)
    return {
        "policy": policy_name,
        "specimen": evidence.specimen,
        "roi": evidence.roi,
        "prediction_fraction": prediction,
        "reference_fraction": reference,
        "error_pp": error_pp,
        "iou": iou(decision_mask(evidence, decision), truth_mask),
        "accepted": bool(decision["accepted"]),
        "reason": decision["reason"],
        "requested": decision["requested"],
        "cost_proxy": float(decision["cost_proxy"]),
        "risk_at_stop_pp": float(decision["risk_at_stop_pp"]),
        "low_risk_pp": float(evidence.risk_low),
        "stage2_risk_pp": float(evidence.stage2_risk),
        "high_risk_pp": float(evidence.risk_high),
        "se_disagreement_pp": float(evidence.disagreement_pp),
    }


def summarize_rows(rows, tolerance_pp=5.0):
    """ROI metrics inside a specimen, then equal-weight macro over specimens."""
    result = {}
    for policy in sorted({row["policy"] for row in rows}):
        selected = [row for row in rows if row["policy"] == policy]
        by_specimen = []
        for specimen in sorted({row["specimen"] for row in selected}):
            group = [row for row in selected if row["specimen"] == specimen]
            accepted = [row for row in group if row["accepted"]]
            wrong_all = sum(
                row["accepted"] and row["error_pp"] > tolerance_pp for row in group
            )
            wrong_accepted = sum(row["error_pp"] > tolerance_pp for row in accepted)
            by_specimen.append(
                {
                    "specimen": specimen,
                    "n_rois": len(group),
                    "coverage": len(accepted) / len(group),
                    "mae_all_pp": float(np.mean([row["error_pp"] for row in group])),
                    "mae_accepted_pp": float(
                        np.mean([row["error_pp"] for row in accepted])
                    )
                    if accepted
                    else None,
                    "iou_accepted": float(np.mean([row["iou"] for row in accepted]))
                    if accepted
                    else None,
                    "wrong_stop_fraction_of_all": wrong_all / len(group),
                    "wrong_stop_fraction_of_accepted": wrong_accepted / len(accepted)
                    if accepted
                    else None,
                    "mean_cost_proxy": float(
                        np.mean([row["cost_proxy"] for row in group])
                    ),
                    "total_cost_proxy": float(
                        np.sum([row["cost_proxy"] for row in group])
                    ),
                }
            )

        def macro(key):
            values = [entry[key] for entry in by_specimen if entry[key] is not None]
            return float(np.mean(values)) if values else None

        result[policy] = {
            "n_rois": len(selected),
            "n_accepted": sum(row["accepted"] for row in selected),
            "per_specimen": by_specimen,
            "coverage": macro("coverage"),
            "mae_all_pp": macro("mae_all_pp"),
            "mae_accepted_pp": macro("mae_accepted_pp"),
            "iou_accepted": macro("iou_accepted"),
            "wrong_stop_fraction_of_all": macro("wrong_stop_fraction_of_all"),
            "wrong_stop_fraction_of_accepted": macro(
                "wrong_stop_fraction_of_accepted"
            ),
            "mean_cost_proxy": macro("mean_cost_proxy"),
            "total_cost_proxy": float(
                np.sum([entry["total_cost_proxy"] for entry in by_specimen])
            ),
        }
    return result


def auroc(scores, positive):
    """Rank-based AUROC with 0.5 for ties; None when one class is absent."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores, method="average")
    return float(
        (ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def config_dict(config):
    return asdict(config)
