"""Out-of-preset model training, probability calibration and repeat utility."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import RobustScaler

from .improvement_features import observation_features, quality_width
from .signals import QUALITY_NAMES
from .simulator import FAMILIES, distort, rng_for


QUALITY_COUNT = len(QUALITY_NAMES)
ACCEPT = 0.20
REJECT = 0.80
NOVELTY = 0.90
INJECTION_PREVALENCE = 0.10


def _raw_score(model, features):
    return logit(np.clip(model.predict_proba(features)[:, 1], 1e-7, 1 - 1e-7))


def _calibration_weights(y):
    current = y.mean()
    return np.where(y == 1, INJECTION_PREVALENCE / current,
                    (1 - INJECTION_PREVALENCE) / (1 - current))


class NoveltyModel:
    def __init__(self, train, cal, objective="generic"):
        self.objective = objective
        if objective == "generic":
            self.scaler = RobustScaler().fit(train)
            self.covariance = LedoitWolf().fit(self.scaler.transform(train))
        elif objective not in {"opening", "opening_center"}:
            raise ValueError(f"Unknown novelty objective {objective}")
        self.reference = np.sort(self._scores(cal))
        if objective == "opening_center":
            valid = np.isfinite(cal[:, -1])
            self.center_reference = np.sort(cal[valid, -1])
            self.joint_reference = np.sort(self._joint(cal[valid])) if np.any(valid) else np.array([])

    def _scores(self, features):
        if self.objective in {"opening", "opening_center"}:
            # Exploratory, one-sided utility from the three pointwise openings
            # already in the observations. The integrated oracle remains hidden.
            return np.mean(features[:, :3], axis=1)
        return self.covariance.mahalanobis(self.scaler.transform(features))

    def _opening_percentile(self, features):
        return np.searchsorted(self.reference, self._scores(features), side="right") / len(self.reference)

    def _joint(self, features):
        center = np.searchsorted(self.center_reference, features[:, -1], side="right") / len(self.center_reference)
        return np.maximum(self._opening_percentile(features), center)

    def percentile(self, features):
        ranked = self._opening_percentile(features)
        if self.objective == "opening_center" and self.joint_reference.size:
            valid = np.isfinite(features[:, -1])
            joint = self._joint(features[valid])
            ranked[valid] = np.searchsorted(self.joint_reference, joint, side="right") / len(self.joint_reference)
        return ranked


@dataclass
class Models:
    quality: object
    quality_scaler: RobustScaler
    calibration: LogisticRegression
    novelty: NoveltyModel
    repeat: object
    repeat_prior: float
    roughness_limit: float
    report: dict
    drift_features: bool = False
    qc_variant: str | None = None
    baseline_quality: "Models | None" = None
    amplitude_free: bool = False

    def features(self, geometry, response):
        return observation_features(geometry, response, drift=self.drift_features, variant=self.qc_variant,
                                    center=self.novelty.objective == "opening_center",
                                    amplitude_free=self.amplitude_free)

    def quality_probability(self, features):
        count = quality_width(self.drift_features, self.qc_variant)
        scaled = self.quality_scaler.transform(features[:, :count])
        logits = _raw_score(self.quality, scaled)
        probability = expit(self.calibration.intercept_[0] + self.calibration.coef_[0, 0] * logits)
        if self.qc_variant is not None:
            base = quality_width(self.drift_features, None)
            missing = features[:, base] == 0
            if np.any(missing):
                probability[missing] = self.baseline_quality.quality_probability(features[missing, :base])
        return probability

    def predict_many(self, features):
        count = quality_width(self.drift_features, self.qc_variant)
        return self.quality_probability(features), self.novelty.percentile(features[:, count:])

    def predict(self, features):
        # The runner usually supplies cached batch predictions via its scorer.
        q, n = self.predict_many(features[None, :])
        return float(q[0]), float(n[0])

    def repeat_probability(self, quality, novelty):
        if self.repeat is None:
            return self.repeat_prior
        coef = self.repeat.coef_[0]
        return float(expit(self.repeat.intercept_[0] + coef[0] * quality + coef[1] * novelty))


def _samples(scene, quota, *, purpose):
    """Draw positions before making any injection or examining any curve."""
    rows, cols = scene.regions.shape
    r, c = np.indices((rows, cols))
    # Physical neighborhoods stay together. The same block index is always assigned
    # to the same partition, including its original and all corrupted versions.
    block = (r * 5 // rows) * 5 + c * 5 // cols
    rng = rng_for("blocks", scene.name)
    blocks = rng.permutation(25)
    parts = (("train", blocks[:15]), ("cal", blocks[15:20]), ("select", blocks[20:]))
    for part, ids in parts:
        positions = np.argwhere(np.isin(block, ids))
        random = rng_for("sample", purpose, scene.name, part)
        selection = random.permutation(len(positions))[:quota[part]]
        for row, col in positions[selection]:
            yield part, int(row), int(col)


def train_models(scenes, quick=False, objective="generic", *, drift=False, qc_variant=None, baseline_quality=None,
                 amplitude_free=False, fault_families=FAMILIES):
    if qc_variant is not None and (drift or baseline_quality is None or baseline_quality.qc_variant is not None
                                   or baseline_quality.drift_features):
        raise ValueError("An isolated QC feature requires the published QC as its fallback")
    quota = {"train": 320, "cal": 120, "select": 120} if quick else {
        "train": 1200, "cal": 400, "select": 400,
    }
    partitions = {key: [] for key in quota}
    pair_cache = []
    count = quality_width(drift, qc_variant)
    families = (*fault_families, "drift") if drift else fault_families

    def features(scene, response):
        return observation_features(scene.geometry, response, drift=drift, variant=qc_variant,
                                    center=objective == "opening_center", amplitude_free=amplitude_free)

    for scene in scenes:
        for part, row, col in _samples(scene, quota, purpose="development"):
            rng = rng_for("development", scene.name, row, col)
            native = scene.cube[row, col]
            clean = features(scene, distort(native, "none", rng))
            family = str(rng.choice(families))
            altered = features(scene, distort(native, family, rng))
            partitions[part].extend(((clean, 0), (altered, 1)))
            if part == "cal":
                # Use both genuinely ambiguous repeats and persistent corruptions.
                # These draws are distinct from the calibration examples above.
                persistent = rng.uniform() < 0.33
                next_family = family if persistent else (
                    str(rng.choice(families)) if rng.uniform() < 0.10 else "none"
                )
                retry = features(scene, distort(native, next_family, rng))
                retry_clean = features(scene, distort(native, "none", rng))
                pair_cache.extend(((altered, retry, next_family == "none"),
                                   (clean, retry_clean, True)))
    arrays = {
        name: (np.stack([x for x, _ in pairs]), np.array([y for _, y in pairs], dtype=int))
        for name, pairs in partitions.items()
    }
    train, train_y = arrays["train"]
    cal, cal_y = arrays["cal"]
    select, select_y = arrays["select"]
    scaling = RobustScaler().fit(train[:, :count])
    q_train, q_cal, q_select = [
        scaling.transform(x[:, :count]) for x in (train, cal, select)
    ]
    models = {
        "logistic": LogisticRegression(alpha=1.0, max_iter=500),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=30, random_state=314,
        ),
    }
    trained = {}
    report = {}
    for name, classifier in models.items():
        classifier.fit(q_train, train_y)
        calibrator = LogisticRegression(alpha=0.01).fit(
            _raw_score(classifier, q_cal)[:, None], cal_y, sample_weight=_calibration_weights(cal_y)
        )
        prediction = calibrator.predict_proba(_raw_score(classifier, q_select)[:, None])[:, 1]
        weights = _calibration_weights(select_y)
        report[name] = {
            "average_precision": float(average_precision_score(select_y, prediction, sample_weight=weights)),
            "brier": float(brier_score_loss(select_y, prediction, sample_weight=weights)),
        }
        trained[name] = (classifier, calibrator)
    gap = report["hist_gradient_boosting"]["average_precision"] - report["logistic"]["average_precision"]
    chosen = "hist_gradient_boosting" if gap >= 0.01 else "logistic"
    quality, calibration = trained[chosen]
    novelty = NoveltyModel(train[train_y == 0, count:], cal[cal_y == 0, count:], objective)
    cutoff = float(np.quantile(train[train_y == 0, 2], 0.95))
    report.update({"selected": chosen, "development_presets": [s.name for s in scenes],
                   "pixels_per_partition": {name: len(x) // 2 for name, (x, _) in arrays.items()},
                   "spike_cutoff": cutoff, "training_families": families, "drift_features": drift})
    if amplitude_free:
        report["amplitude_free"] = True
    result = Models(quality, scaling, calibration, novelty, None, 0.0, cutoff, report, drift,
                    qc_variant, baseline_quality, amplitude_free)
    initial, retry, clean_retry = zip(*pair_cache)
    first_q, first_n = result.predict_many(np.stack(initial))
    next_q, next_n = result.predict_many(np.stack(retry))
    success = np.asarray(clean_retry) & (next_q < ACCEPT) & (next_n >= NOVELTY)
    result.repeat_prior = (1 + np.count_nonzero(success)) / (2 + len(success))
    if np.any(success) and not np.all(success):
        result.repeat = LogisticRegression(alpha=0.1).fit(np.c_[first_q, first_n], success)
    report["repeat_prior"] = result.repeat_prior
    return result
