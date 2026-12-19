"""Model zoo and leakage-safe meta-estimators for Phase 3B.

Every estimator accepts a pandas DataFrame containing the numeric feature
columns plus a ``specimen`` column.  Numeric columns are selected explicitly by
name (never inferred by dtype).  All fitted state - imputation, scaling,
feature selection, hyperparameters, decision offsets and candidate selection -
is learned only from the data passed to ``fit`` (i.e. the training fold).
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

from src.phase3b.config import ADMISSIBLE_ORIGINS, CONTESTED_SPECIMENS, ORIGINS

RANDOM_STATE = 20261218
ORIGIN_ARRAY = np.array(ORIGINS)


# --------------------------------------------------------------------------- helpers
def aligned_proba(estimator, X) -> np.ndarray:
    """Return probabilities in the fixed ORIGINS column order (absent classes -> 0)."""
    proba = estimator.predict_proba(X)
    out = np.zeros((len(proba), len(ORIGINS)))
    for j, label in enumerate(estimator.classes_):
        out[:, ORIGINS.index(label)] = proba[:, j]
    return out


def admissibility_mask(specimen) -> np.ndarray:
    specimen = np.asarray(specimen)
    mask = np.zeros((len(specimen), len(ORIGINS)))
    for i, s in enumerate(specimen):
        for origin in ADMISSIBLE_ORIGINS.get(s, ORIGINS):
            mask[i, ORIGINS.index(origin)] = 1.0
    return mask


def macro_f1_official(y_true, y_pred) -> float:
    """Official macro-F1 definition (F1 = 0 when TP = 0), fraction scale."""
    f = []
    for origin in ORIGINS:
        tp = np.sum((y_true == origin) & (y_pred == origin))
        fp = np.sum((y_true != origin) & (y_pred == origin))
        fn = np.sum((y_true == origin) & (y_pred != origin))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def challenge_objective(y_true, y_pred, specimen) -> float:
    """Training-fold objective mirroring the official score (mean of all and contested macro-F1)."""
    y_true, y_pred, specimen = map(np.asarray, (y_true, y_pred, specimen))
    contested = np.isin(specimen, CONTESTED_SPECIMENS)
    hard = macro_f1_official(y_true[contested], y_pred[contested]) if contested.any() else 0.0
    return 0.5 * (macro_f1_official(y_true, y_pred) + hard)


# --------------------------------------------------------------------------- preprocessing
def preprocessor(features: list[str], scaler: str = "standard", with_specimen: bool = False) -> ColumnTransformer:
    scalers = {
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        # Yeo-Johnson handles the heavy-tailed detector/drift evidence scores.
        "power": PowerTransformer(method="yeo-johnson", standardize=True),
    }
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scalers[scaler])])
    parts = [("numeric", numeric, list(features))]
    if with_specimen:
        parts.append(("specimen", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["specimen"]))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


def base_model(name: str):
    """Return (sklearn model, hyperparameter grid under the 'model__' prefix)."""
    rs = RANDOM_STATE
    if name == "logistic_l2":
        return LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"), {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0]}
    if name == "logistic_l1":
        return (
            LogisticRegression(penalty="l1", solver="saga", C=1.0, max_iter=20000, class_weight="balanced"),
            {"model__C": [0.1, 0.3, 1.0, 3.0]},
        )
    if name == "logistic_enet":
        return (
            LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, max_iter=20000,
                               class_weight="balanced"),
            {"model__C": [0.1, 0.3, 1.0, 3.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
        )
    if name == "shrinkage_lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), {"model__shrinkage": ["auto", 0.2, 0.5, 0.8]}
    if name == "regularized_qda":
        # QDA estimates a covariance per class (~8 cases per class per fold), so only a
        # heavily regularized, feature-selected variant is statistically admissible.
        return QuadraticDiscriminantAnalysis(reg_param=0.8), {"model__reg_param": [0.5, 0.8, 0.95]}
    if name == "gaussian_nb":
        return GaussianNB(), {"model__var_smoothing": [1e-9, 1e-2, 1e-1]}
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, weights="distance"), {"model__n_neighbors": [3, 5, 7]}
    if name == "linear_svm":
        return (
            SVC(kernel="linear", C=1.0, class_weight="balanced", probability=False, random_state=rs),
            {"model__C": [0.03, 0.1, 0.3, 1.0]},
        )
    if name == "rbf_svm":
        return (
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=False, random_state=rs),
            {"model__C": [0.3, 1.0, 3.0, 10.0], "model__gamma": ["scale", 0.01]},
        )
    if name == "random_forest":
        return (
            RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=rs,
                                   n_jobs=1),
            {"model__max_features": ["sqrt", 0.5]},
        )
    if name == "extra_trees":
        return (
            ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=rs,
                                 n_jobs=1),
            {"model__max_features": ["sqrt", 0.5]},
        )
    if name == "gradient_boosting":
        return (
            GradientBoostingClassifier(n_estimators=80, learning_rate=0.05, max_depth=1, subsample=0.8,
                                       random_state=rs),
            {"model__max_depth": [1, 2]},
        )
    raise ValueError(f"Unknown model {name}")


class SoftmaxSVC(ClassifierMixin, BaseEstimator):
    """SVC whose decision scores are softmax-mapped to class scores (not calibrated probabilities).

    Platt scaling (``probability=True``) runs an internal 5-fold CV that is unreliable on
    ~24 training cases, so the monotone softmax of one-vs-rest scores is used instead.
    """

    def __init__(self, svc=None):
        self.svc = svc

    def fit(self, X, y):
        self.svc_ = clone(self.svc).set_params(decision_function_shape="ovr").fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, X):
        scores = self.svc_.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def make_pipeline(
    model_name: str,
    features: list[str],
    scaler: str = "standard",
    with_specimen: bool = False,
    select_k: list | None = None,
) -> tuple[Pipeline, dict]:
    """Preprocess -> variance filter -> optional SelectKBest -> model, plus its grid."""
    model, grid = base_model(model_name)
    if isinstance(model, SVC):
        model = SoftmaxSVC(model)
        grid = {k.replace("model__", "model__svc__"): v for k, v in grid.items()}
    steps = [
        ("prep", preprocessor(features, scaler, with_specimen)),
        ("variance", VarianceThreshold()),
        ("select", SelectKBest(f_classif, k="all")),
        ("model", model),
    ]
    grid = dict(grid)
    if select_k:
        grid["select__k"] = [k if k == "all" else min(int(k), len(features)) for k in select_k]
    return Pipeline(steps), grid


# --------------------------------------------------------------------------- meta-estimators
class TunedClassifier(ClassifierMixin, BaseEstimator):
    """Inner-CV grid search (training fold only), refit on the full training fold."""

    def __init__(self, estimator=None, grid=None, inner_splits: int = 3, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.grid = grid
        self.inner_splits = inner_splits
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        if not self.grid:
            self.best_estimator_ = clone(self.estimator).fit(X, y)
            self.best_params_ = {}
        else:
            n_splits = max(2, min(self.inner_splits, np.bincount(pd.factorize(y)[0]).min()))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            search = GridSearchCV(clone(self.estimator), self.grid, scoring="f1_macro", cv=cv, refit=True,
                                  n_jobs=1, error_score=np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(X, y)
            self.best_estimator_ = search.best_estimator_
            self.best_params_ = search.best_params_
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class AdmissibilityPrior(ClassifierMixin, BaseEstimator):
    """Apply the README class-admissibility prior (mof -> beam; au/si/sto never beam).

    The base classifier's scores are multiplied by the specimen's admissibility mask and
    renormalised.  ``exclude_trivial_from_training`` optionally drops mof cases (whose class
    is fixed by the prior) from base-model training.
    """

    def __init__(self, base=None, exclude_trivial_from_training: bool = False):
        self.base = base
        self.exclude_trivial_from_training = exclude_trivial_from_training

    def fit(self, X, y):
        y = np.asarray(y)
        keep = np.ones(len(y), dtype=bool)
        if self.exclude_trivial_from_training:
            keep = admissibility_mask(X["specimen"]).sum(axis=1) > 1
        self.base_ = clone(self.base).fit(X[keep], y[keep])
        self.classes_ = ORIGIN_ARRAY.copy()
        return self

    def predict_proba(self, X):
        proba = aligned_proba(self.base_, X)
        mask = admissibility_mask(X["specimen"])
        masked = proba * mask
        total = masked.sum(axis=1, keepdims=True)
        fallback = mask / mask.sum(axis=1, keepdims=True)
        return np.where(total > 1e-12, masked / np.maximum(total, 1e-12), fallback)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class HierarchicalClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage classifier: (1) sample vs. change, (2) instrument vs. beam among changes.

    Physically: stage 1 asks whether anything beyond stage motion and shot noise occurred;
    stage 2 asks whether the change is an abrupt/coordinate-fixed instrument event or a
    dose-driven specimen change.
    """

    def __init__(self, stage1=None, stage2=None):
        self.stage1 = stage1
        self.stage2 = stage2

    def fit(self, X, y):
        y = np.asarray(y)
        changed = np.where(y == "sample", "sample", "change")
        self.stage1_ = clone(self.stage1).fit(X, changed)
        mask = y != "sample"
        self.stage2_ = clone(self.stage2).fit(X[mask], y[mask])
        self.classes_ = ORIGIN_ARRAY.copy()
        return self

    def predict_proba(self, X):
        p1 = self.stage1_.predict_proba(X)
        p_change = p1[:, list(self.stage1_.classes_).index("change")]
        p2 = self.stage2_.predict_proba(X)
        classes2 = list(self.stage2_.classes_)
        out = np.zeros((len(X), 3))
        out[:, 0] = 1 - p_change
        for origin in ("instrument", "beam"):
            if origin in classes2:
                out[:, ORIGINS.index(origin)] = p_change * p2[:, classes2.index(origin)]
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionOffsetClassifier(ClassifierMixin, BaseEstimator):
    """Learn additive log-score offsets (decision thresholds) inside the training fold.

    Inner out-of-fold scores are produced by repeated stratified CV on the training fold;
    offsets for ``instrument`` and ``beam`` (``sample`` fixed at 0) are chosen to maximise the
    official-style objective, with ties broken toward zero offset.  The base estimator is
    then refit on the full training fold.
    """

    def __init__(self, base=None, offsets=(-1.0, -0.5, 0.0, 0.5, 1.0, 1.5), inner_splits: int = 3,
                 inner_repeats: int = 2, random_state: int = RANDOM_STATE):
        self.base = base
        self.offsets = offsets
        self.inner_splits = inner_splits
        self.inner_repeats = inner_repeats
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        specimen = np.asarray(X["specimen"])
        scores = np.zeros((len(y), 3))
        counts = np.zeros(len(y))
        n_splits = max(2, min(self.inner_splits, np.bincount(pd.factorize(y)[0]).min()))
        for r in range(self.inner_repeats):
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state + r)
            for tr, va in cv.split(X, y):
                est = clone(self.base).fit(X.iloc[tr], y[tr])
                scores[va] += np.log(np.clip(aligned_proba(est, X.iloc[va]), 1e-6, 1.0))
                counts[va] += 1
        scores /= counts[:, None]
        best, best_key = (0.0, 0.0), None
        for oi, ob in itertools.product(self.offsets, self.offsets):
            pred = ORIGIN_ARRAY[np.argmax(scores + np.array([0.0, oi, ob]), axis=1)]
            key = (challenge_objective(y, pred, specimen), -(abs(oi) + abs(ob)))
            if best_key is None or key > best_key:
                best, best_key = (oi, ob), key
        self.offsets_ = np.array([0.0, *best])
        self.inner_objective_ = best_key[0]
        self.base_ = clone(self.base).fit(X, y)
        self.classes_ = ORIGIN_ARRAY.copy()
        return self

    def decision_scores(self, X):
        return np.log(np.clip(aligned_proba(self.base_, X), 1e-6, 1.0)) + self.offsets_

    def predict_proba(self, X):
        s = self.decision_scores(X)
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s) * (aligned_proba(self.base_, X) > 0)  # keep inadmissible classes at zero
        total = e.sum(axis=1, keepdims=True)
        return np.where(total > 0, e / np.maximum(total, 1e-300), 1.0 / 3)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SoftVoteEnsemble(ClassifierMixin, BaseEstimator):
    """Unweighted average of member class scores (members fixed a priori, not selected on outcomes)."""

    def __init__(self, members=None):
        self.members = members

    def fit(self, X, y):
        self.members_ = [clone(m).fit(X, y) for m in self.members]
        self.classes_ = ORIGIN_ARRAY.copy()
        return self

    def predict_proba(self, X):
        return np.mean([aligned_proba(m, X) for m in self.members_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SelectBestCandidate(ClassifierMixin, BaseEstimator):
    """Choose among candidate pipelines by inner repeated CV *within the training fold*.

    Evaluating this meta-estimator with an outer CV gives a selection-bias-aware estimate of
    the complete "compare models then pick the best" procedure.
    """

    def __init__(self, candidates=None, inner_splits: int = 3, inner_repeats: int = 2,
                 random_state: int = RANDOM_STATE):
        self.candidates = candidates
        self.inner_splits = inner_splits
        self.inner_repeats = inner_repeats
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        specimen = np.asarray(X["specimen"])
        names = list(self.candidates)
        n_splits = max(2, min(self.inner_splits, np.bincount(pd.factorize(y)[0]).min()))
        totals = {name: 0.0 for name in names}
        for r in range(self.inner_repeats):
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state + 100 + r)
            proba = {name: np.zeros((len(y), 3)) for name in names}
            for tr, va in cv.split(X, y):
                for name in names:
                    est = clone(self.candidates[name]).fit(X.iloc[tr], y[tr])
                    proba[name][va] = aligned_proba(est, X.iloc[va])
            for name in names:
                pred = ORIGIN_ARRAY[np.argmax(proba[name], axis=1)]
                totals[name] += challenge_objective(y, pred, specimen)
        self.inner_scores_ = {k: v / self.inner_repeats for k, v in totals.items()}
        self.selected_ = max(names, key=lambda k: (self.inner_scores_[k], -names.index(k)))
        self.estimator_ = clone(self.candidates[self.selected_]).fit(X, y)
        self.classes_ = ORIGIN_ARRAY.copy()
        return self

    def predict_proba(self, X):
        return aligned_proba(self.estimator_, X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
