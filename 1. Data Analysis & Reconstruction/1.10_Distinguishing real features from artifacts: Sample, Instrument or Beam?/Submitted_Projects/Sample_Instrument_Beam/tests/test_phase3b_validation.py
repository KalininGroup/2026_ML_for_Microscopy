"""Scoring equivalence, class-admissibility prior, leakage prevention and CV behaviour."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from src.phase3b.config import ORIGINS
from src.phase3b.data import Dataset, load_dev
from src.phase3b.models import (
    AdmissibilityPrior,
    DecisionOffsetClassifier,
    HierarchicalClassifier,
    TunedClassifier,
    make_pipeline,
)
from src.phase3b.scoring import full_metrics, official_score, official_scorer
from src.phase3b.validation import outer_splits, run_protocol

FIT_LOG: list[set] = []


class SpyClassifier(ClassifierMixin, BaseEstimator):
    """Records the case IDs seen in fit; predicts uniform scores."""

    def fit(self, X, y):
        self.seen_ = set(X["case_id"]) if "case_id" in X else set()
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        overlap = self.seen_ & set(X["case_id"])
        assert not overlap, f"validation cases seen in training: {overlap}"
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))


def _dev_with_ids() -> Dataset:
    data = load_dev()
    X = data.X.copy()
    X["case_id"] = data.cases
    return Dataset(data.cases, data.specimen, X, data.y, data.feature_names)


def test_official_score_matches_unmodified_scorer():
    rng = np.random.default_rng(0)
    scorer = official_scorer()
    for _ in range(50):
        truth = rng.choice(ORIGINS, 40)
        pred = rng.choice(ORIGINS, 40)
        spec = rng.choice(["gr", "bio", "au", "si", "sto", "mof"], 40)
        rows = [{"case": str(i), "split": "test", "origin": t, "specimen": s} for i, (t, s) in
                enumerate(zip(truth, spec))]
        reference = scorer.score({str(i): p for i, p in enumerate(pred)}, rows)
        ours = official_score(truth, pred, spec)
        assert round(ours["challenge_score"], 1) == reference["final"]
        assert round(ours["macro_f1"], 1) == reference["all"]


def test_full_metrics_confusion_orientation():
    m = full_metrics(["sample", "instrument", "beam"], ["sample", "sample", "beam"], ["gr", "gr", "gr"])
    assert m["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]
    assert m["recall_instrument"] == 0.0 and m["recall_sample"] == 1.0


def test_admissibility_prior_masks_classes():
    data = load_dev()
    X = data.X.copy()
    X["specimen"] = data.specimen
    pipe, grid = make_pipeline("logistic_l2", data.feature_names)
    model = AdmissibilityPrior(TunedClassifier(pipe, grid)).fit(X, data.y)
    proba = model.predict_proba(X)
    mof = data.specimen == "mof"
    no_beam = np.isin(data.specimen, ["au", "si", "sto"])
    assert np.allclose(proba[mof], [0, 0, 1])
    assert np.allclose(proba[no_beam, 2], 0)
    assert np.allclose(proba.sum(axis=1), 1)


def test_outer_folds_disjoint_and_complete():
    data = load_dev()
    for protocol in ("repeated_stratified", "loso", "l2so"):
        splits = outer_splits(protocol, data.y, data.specimen, n_repeats=3)
        for _, tr, va in splits:
            assert not set(tr) & set(va)
            assert len(set(tr) | set(va)) == 30
            if protocol in ("loso", "l2so"):
                assert not set(data.specimen[tr]) & set(data.specimen[va]), "specimen leaked across folds"
        covered = np.concatenate([va for _, _, va in splits])
        assert set(covered) == set(range(30))


def test_splits_deterministic():
    data = load_dev()
    a = outer_splits("repeated_stratified", data.y, data.specimen, n_repeats=3)
    b = outer_splits("repeated_stratified", data.y, data.specimen, n_repeats=3)
    assert all((x[1] == y[1]).all() and (x[2] == y[2]).all() for x, y in zip(a, b))


def test_no_validation_case_reaches_fit_including_wrappers():
    data = _dev_with_ids()
    for estimator in (
        SpyClassifier(),
        AdmissibilityPrior(SpyClassifier()),
        DecisionOffsetClassifier(SpyClassifier(), offsets=(0.0,), inner_repeats=1),
        HierarchicalClassifier(SpyClassifier(), SpyClassifier()),
    ):
        for protocol in ("repeated_stratified", "loso"):
            result = run_protocol(estimator, data, protocol, n_repeats=2, n_jobs=1)
            assert len(result.aggregated) == 30


def test_test_split_has_no_label_path():
    """The test loader must not read the label file; dev labels never cover test cases."""
    import inspect
    from src.phase3b import data as data_module

    source = inspect.getsource(data_module.load_test)
    assert "dev_labels" not in source and "DEV_LABELS" not in source
