"""Nested validation for transparent rules and classical classifiers."""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    LeaveOneGroupOut,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from .features import MODEL_FEATURES


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase2"
ORIGINS = np.array(["sample", "instrument", "beam"])
CONTESTED = {"gr", "bio"}
RANDOM_STATE = 20261216


def add_physics_scores(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    change = np.log1p(np.clip(x["noise_corrected_change_end"], 0, None))
    damage = np.log1p(np.clip(x["damage_rate_per_1000_eA2"], 0, None))
    detector = np.clip(x["detector_hot_log"], 0, None) + np.clip(x["detector_column_log"], 0, None)
    x["physics_sample_score"] = (
        1.5 * x["stage_alignment_gain"]
        + x["registered_ncc_end"]
        - 0.25 * change
        - 0.2 * detector
    )
    x["physics_instrument_score"] = (
        detector
        + 0.012 * x["fft_orientation_change_deg"]
        + 1.5 * x["change_abruptness"]
        + 0.5 * x["unlogged_shift_rms_px"]
    )
    x["physics_beam_score"] = (
        x["structural_change_monotonicity"]
        + 0.25 * change
        + 0.10 * damage
        + 0.8 * np.clip(x["fft_high_frequency_loss"], 0, None)
        - 0.7 * x["change_abruptness"]
    )
    return x


HYBRID_FEATURES = MODEL_FEATURES + [
    "physics_sample_score",
    "physics_instrument_score",
    "physics_beam_score",
]


class PhysicsRuleClassifier(ClassifierMixin, BaseEstimator):
    """Small auditable decision list; thresholds are selected inside folds."""

    def __init__(
        self,
        sample_alignment_min: float = 0.10,
        sample_ncc_min: float = 0.75,
        sample_change_max: float = 5.0,
        beam_monotonic_min: float = 0.9,
        beam_change_min: float = 0.5,
        beam_abrupt_max: float = 0.42,
        detector_hot_min: float = 1.0,
        detector_column_min: float = 3.0,
    ):
        self.sample_alignment_min = sample_alignment_min
        self.sample_ncc_min = sample_ncc_min
        self.sample_change_max = sample_change_max
        self.beam_monotonic_min = beam_monotonic_min
        self.beam_change_min = beam_change_min
        self.beam_abrupt_max = beam_abrupt_max
        self.detector_hot_min = detector_hot_min
        self.detector_column_min = detector_column_min

    def fit(self, X, y):
        self.classes_ = ORIGINS.copy()
        return self

    def _labels(self, X: pd.DataFrame) -> np.ndarray:
        x = pd.DataFrame(X)
        detector = (x["detector_hot_log"] >= self.detector_hot_min) | (
            (x["detector_column_log"] >= self.detector_column_min)
            & (x["detector_column_excess_log"] > 0)
        )
        sample = (
            (x["stage_alignment_gain"] >= self.sample_alignment_min)
            | (x["registered_ncc_end"] >= self.sample_ncc_min)
        ) & (x["noise_corrected_change_end"] <= self.sample_change_max)
        beam = (
            (x["structural_change_monotonicity"] >= self.beam_monotonic_min)
            & (x["noise_corrected_change_end"] >= self.beam_change_min)
            & (x["change_abruptness"] <= self.beam_abrupt_max)
        )
        labels = np.full(len(x), "instrument", dtype=object)
        labels[beam.to_numpy()] = "beam"
        labels[sample.to_numpy()] = "sample"
        labels[detector.to_numpy()] = "instrument"
        return labels

    def predict(self, X):
        return self._labels(X)

    def predict_proba(self, X):
        labels = self._labels(X)
        probabilities = np.full((len(labels), 3), 0.05, dtype=float)
        for i, label in enumerate(labels):
            probabilities[i, np.where(ORIGINS == label)[0][0]] = 0.90
        return probabilities


RULE_GRID = {
    "sample_alignment_min": [0.05, 0.10, 0.16],
    "sample_ncc_min": [0.65, 0.80],
    "sample_change_max": [1.0, 5.0, 20.0],
    "beam_monotonic_min": [0.8, 0.9, 1.0],
    "beam_change_min": [0.25, 1.0],
    "beam_abrupt_max": [0.34, 0.42],
}


def numeric_pipeline(model) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("variance", VarianceThreshold()),
            ("select", SelectKBest(score_func=f_classif, k="all")),
            ("model", model),
        ]
    )


def build_estimator(model_name: str, with_metadata: bool, feature_names: list[str]):
    if model_name == "logistic" or model_name == "hybrid":
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        grid = {"select__k": [8, 12, "all"], "model__C": [0.1, 1.0, 10.0]}
    elif model_name == "lda":
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        grid = {"select__k": [8, 12, "all"], "model__shrinkage": ["auto", 0.1, 0.5]}
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(random_state=RANDOM_STATE)
        grid = {
            "select__k": [12, "all"],
            "model__n_estimators": [40, 80],
            "model__learning_rate": [0.05],
            "model__max_depth": [1, 2],
        }
    else:
        raise ValueError(model_name)

    if not with_metadata:
        return numeric_pipeline(model), grid
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                feature_names,
            ),
            ("specimen", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["specimen"]),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        [
            ("preprocess", transformer),
            ("variance", VarianceThreshold()),
            ("select", SelectKBest(score_func=f_classif, k="all")),
            ("model", model),
        ]
    )
    return pipeline, grid


def challenge_metrics(y_true, y_pred, specimen) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    specimen = np.asarray(specimen)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ORIGINS, zero_division=0
    )
    all_f1 = 100 * f1_score(y_true, y_pred, labels=ORIGINS, average="macro", zero_division=0)
    contested = np.isin(specimen, list(CONTESTED))
    contested_f1 = 100 * f1_score(
        y_true[contested], y_pred[contested], labels=ORIGINS, average="macro", zero_division=0
    )
    return {
        "accuracy_percent": 100 * accuracy_score(y_true, y_pred),
        "macro_f1_percent": all_f1,
        "contested_macro_f1_percent": contested_f1,
        "challenge_style_score": (all_f1 + contested_f1) / 2,
        "per_class": {
            origin: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, origin in enumerate(ORIGINS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ORIGINS).tolist(),
    }


def align_probabilities(estimator, probabilities: np.ndarray) -> np.ndarray:
    aligned = np.zeros((len(probabilities), len(ORIGINS)))
    for source, label in enumerate(estimator.classes_):
        aligned[:, np.where(ORIGINS == label)[0][0]] = probabilities[:, source]
    return aligned


def make_search(estimator, grid, inner_cv) -> GridSearchCV:
    return GridSearchCV(
        estimator,
        grid,
        scoring="f1_macro",
        cv=inner_cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def nested_predictions(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    with_metadata: bool,
    protocol: str,
    feature_names_override: list[str] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    feature_names = feature_names_override or (HYBRID_FEATURES if model_name == "hybrid" else MODEL_FEATURES)
    if model_name == "rule":
        estimator = PhysicsRuleClassifier()
        grid = RULE_GRID
    else:
        estimator, grid = build_estimator(model_name, with_metadata, feature_names)
    if protocol == "repeated_stratified":
        outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
        splits = list(outer.split(X, y))
    elif protocol == "leave_one_specimen_out":
        outer = LeaveOneGroupOut()
        splits = list(outer.split(X, y, groups))
    else:
        raise ValueError(protocol)

    sums = np.zeros((len(X), len(ORIGINS)))
    counts = np.zeros(len(X), dtype=int)
    selections = []
    for fold, (train, valid) in enumerate(splits):
        if protocol == "repeated_stratified":
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + fold)
            search = make_search(estimator, grid, inner_cv)
            search.fit(X.iloc[train], y[train])
        else:
            train_groups = groups[train]
            n_groups = min(4, len(np.unique(train_groups)))
            inner_cv = GroupKFold(n_splits=n_groups)
            search = make_search(estimator, grid, inner_cv)
            search.fit(X.iloc[train], y[train], groups=train_groups)
        probabilities = align_probabilities(search.best_estimator_, search.predict_proba(X.iloc[valid]))
        sums[valid] += probabilities
        counts[valid] += 1
        selections.append(
            {
                "fold": fold,
                "best_score": float(search.best_score_),
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )
    if np.any(counts == 0):
        raise RuntimeError("Some cases did not receive an out-of-fold prediction")
    return sums / counts[:, None], selections


def fitted_predictions(
    X: pd.DataFrame,
    y: np.ndarray,
    model_name: str,
    with_metadata: bool,
    feature_names_override: list[str] | None = None,
) -> tuple[np.ndarray, dict]:
    feature_names = feature_names_override or (HYBRID_FEATURES if model_name == "hybrid" else MODEL_FEATURES)
    if model_name == "rule":
        estimator, grid = PhysicsRuleClassifier(), RULE_GRID
    else:
        estimator, grid = build_estimator(model_name, with_metadata, feature_names)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = make_search(estimator, grid, inner)
    search.fit(X, y)
    return align_probabilities(search.best_estimator_, search.predict_proba(X)), search.best_params_


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="Features .* are constant", category=UserWarning)
    warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(RESULTS / "features_v2_all_cases.csv", keep_default_na=False)
    dev = add_physics_scores(data[data.split == "dev"].copy()).reset_index(drop=True)
    y = dev.origin.to_numpy()
    groups = dev.specimen.to_numpy()
    specimen = dev.specimen.to_numpy()
    model_specs = [
        ("rule", False),
        ("logistic", False),
        ("logistic", True),
        ("lda", False),
        ("lda", True),
        ("gradient_boosting", False),
        ("gradient_boosting", True),
        ("hybrid", False),
        ("hybrid", True),
    ]
    metric_rows = []
    prediction_rows = []
    selection_rows = []
    fitted_details = {}
    for model_name, with_metadata in model_specs:
        feature_names = HYBRID_FEATURES if model_name == "hybrid" else MODEL_FEATURES
        columns = feature_names + (["specimen"] if with_metadata and model_name != "rule" else [])
        X = dev[columns]
        tag = f"{model_name}_{'with_specimen' if with_metadata else 'no_specimen'}"
        fitted_prob, best_params = fitted_predictions(X, y, model_name, with_metadata)
        fitted_pred = ORIGINS[np.argmax(fitted_prob, axis=1)]
        fitted_metric = challenge_metrics(y, fitted_pred, specimen)
        fitted_details[tag] = {"best_params": best_params, "metrics": fitted_metric}
        metric_rows.append(
            {"model": tag, "protocol": "fitted_development", **{k: v for k, v in fitted_metric.items() if not isinstance(v, (dict, list))}}
        )
        for protocol in ("repeated_stratified", "leave_one_specimen_out"):
            print(f"Evaluating {tag}: {protocol}", flush=True)
            probabilities, selections = nested_predictions(
                X, y, groups, model_name, with_metadata, protocol
            )
            predictions = ORIGINS[np.argmax(probabilities, axis=1)]
            metrics = challenge_metrics(y, predictions, specimen)
            metric_rows.append(
                {"model": tag, "protocol": protocol, **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}}
            )
            for index, row in dev.iterrows():
                prediction_rows.append(
                    {
                        "case": row["case"],
                        "origin": row["origin"],
                        "specimen": row["specimen"],
                        "model": tag,
                        "protocol": protocol,
                        "prediction": predictions[index],
                        **{f"p_{origin}": probabilities[index, i] for i, origin in enumerate(ORIGINS)},
                    }
                )
            for selected in selections:
                selection_rows.append({"model": tag, "protocol": protocol, **selected})
            (RESULTS / f"metrics_{tag}_{protocol}.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
    pd.DataFrame(metric_rows).to_csv(RESULTS / "model_performance.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(RESULTS / "oof_predictions.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(RESULTS / "nested_model_selections.csv", index=False)
    (RESULTS / "fitted_development_details.json").write_text(
        json.dumps(fitted_details, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(metric_rows).to_string(index=False))


if __name__ == "__main__":
    main()
