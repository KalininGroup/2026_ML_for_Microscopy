"""Feature sets and models: explainable rules, a small classifier trained on synthetic series, and a dev-CV stacker."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORIGINS = np.array(["sample", "instrument", "beam"])

IMAGE = [
    "reg_res_max_z", "reg_far_gain_max",
    "chi_cons_max", "chi_cons_med", "chi_trim_max", "chi_zero_slope",
    "spec_chg_max", "spec_aniso_chg_max", "spec_hk_drop", "spec_peak_drop",
    "det_hot_max", "det_col_persist",
    "tmp_spike_gap",
]
PRIOR = ["pri_knockon_p", "pri_radiolysis_q", "pri_beam_resistant", "pri_is_bio", "pri_is_gr", "pri_log_counts",
         "pri_log_dose_rate"]
MAIN = IMAGE + PRIOR  # 20 features
ABLATIONS = {
    "main": MAIN,
    "image_only": IMAGE + ["pri_beam_resistant", "pri_is_bio", "pri_is_gr", "pri_log_counts"],
    "no_detector": [f for f in MAIN if not f.startswith("det_")],
    "no_spectral": [f for f in MAIN if not f.startswith("spec_")],
    "no_registration_chi": [f for f in MAIN if not (f.startswith("chi_") or f.startswith("reg_"))],
    "plus_mean_excess": MAIN + ["det_mean_excess_z"],  # data-generation artifact; ablation only
}
LOG1P = {"det_hot_max", "det_col_persist", "reg_res_max_z", "spec_chg_max", "spec_aniso_chg_max", "det_mean_excess_z"}


def matrix(df: pd.DataFrame, cols) -> np.ndarray:
    X = []
    for c in cols:
        v = df[c].astype(float).values
        if c in LOG1P:
            v = np.log1p(np.clip(v, 0, None))
        X.append(v)
    X = np.nan_to_num(np.array(X).T, nan=0.0, posinf=50.0, neginf=-50.0)
    return X


def make_model(kind: str = "hgb", seed: int = 0):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    raise ValueError(kind)


class SimModel:
    """Trained on synthetic series only; dev is an external test."""

    def __init__(self, cols=MAIN, kind="hgb", seed=0):
        self.cols, self.kind, self.seed = list(cols), kind, seed

    def fit(self, sim: pd.DataFrame):
        self.m = make_model(self.kind, self.seed).fit(matrix(sim, self.cols), sim["label"].values)
        return self

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        P = self.m.predict_proba(matrix(df, self.cols))
        order = [list(self.m.classes_).index(o) for o in ORIGINS]
        return P[:, order]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return ORIGINS[self.proba(df).argmax(1)]


def allowed_mask(df: pd.DataFrame) -> np.ndarray:
    """Material facts from the challenge README: mof is only beam; au, si, sto are never beam."""
    m = np.ones((len(df), 3), bool)
    sp = df["specimen"].values
    m[sp == "mof", :2] = False
    m[np.isin(sp, ["au", "si", "sto"]), 2] = False
    return m


def apply_facts(P: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    Q = P * allowed_mask(df)
    return Q / Q.sum(1, keepdims=True)
