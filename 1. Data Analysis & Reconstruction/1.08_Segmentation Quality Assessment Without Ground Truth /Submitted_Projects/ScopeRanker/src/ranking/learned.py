"""Learned within-image ranker for multiclass label maps.

The model never sees ground truth at inference. It is *calibrated* on images whose answer is
permitted (FIB-SEM key.csv) and then applied to new images using ground-truth-free features only.
Features are compared inside each image (z-score and rank among that image's candidates), because
the task is to order the candidates of one image, not to compare images with each other.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

INTRINSIC = ["n_components", "n_small_components", "stray_fraction", "boundary_len", "jagged3", "jagged7",
             "frac1", "frac2", "frac3", "frac4", "border_fg"] \
    + [f"{n}{c}" for n in ("ncomp", "perim", "jag") for c in range(5)] \
    + [f"adj{a}{c}" for a in range(5) for c in range(a + 1, 5)]
IMAGE = ["grad_on_boundary", "edge_contrast", "fit_r2", "band_r2"]
RELATIONAL = ["mean_disagree", "min_disagree", "max_disagree", "mean_miou", "max_miou", "sole_dissent",
              "sole_dissent_px", "sole_thick", "dissent_support", "dissent_margin", "majority_agree"]
FEATURE_SETS = {
    "agreement only": ["mean_disagree", "mean_miou", "majority_agree"],
    "image only": IMAGE,
    "intrinsic only": INTRINSIC,
    "relational": RELATIONAL,
    "image + relational": IMAGE + RELATIONAL,
    "all": INTRINSIC + IMAGE + RELATIONAL,
}


def within_image_features(df: pd.DataFrame, cols, group="image_id") -> pd.DataFrame:
    """z-score and centred rank of each feature among the candidates of the same image."""
    g = df.groupby(group, sort=False)
    out = {}
    for c in cols:
        x = df[c].astype(float)
        mu, sd = g[c].transform("mean"), g[c].transform("std").fillna(0)
        out[c + "_z"] = ((x - mu) / (sd + 1e-12)).where(sd > 1e-12, 0.0).fillna(0.0)
        out[c + "_r"] = (g[c].rank(method="average") - (g[c].transform("count") + 1) / 2).fillna(0.0)
    return pd.DataFrame(out, index=df.index)


def fit_ranker(train: pd.DataFrame, y, cols, kind="logistic", group="image_id"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = within_image_features(train, cols, group)
    if kind == "logistic":
        est = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    else:
        est = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.06,
                                             l2_regularization=1.0, random_state=0)
    est.fit(X.to_numpy(), np.asarray(y))
    return {"estimator": est, "cols": list(cols), "columns": list(X.columns), "kind": kind, "group": group}


def score_ranker(model, df: pd.DataFrame) -> np.ndarray:
    """Higher = more likely the best (proofread-like) candidate of its image."""
    X = within_image_features(df, model["cols"], model["group"])[model["columns"]]
    return model["estimator"].predict_proba(X.to_numpy())[:, 1]
