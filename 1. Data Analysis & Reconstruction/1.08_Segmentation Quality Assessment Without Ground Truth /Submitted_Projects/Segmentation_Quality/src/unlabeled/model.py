"""Turning shape cues into one score per candidate (extra-trees forests)."""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .config import DATASETS, MIN_VOXELS, SEED, TRAINING_DIR


# --------------------------------------------------------------------------
# Learning and scoring
# --------------------------------------------------------------------------
def model_input(table, cfg):
    """Cues relative to the other candidates of the same volume, then context."""
    x, volume = table[cfg["cues"]].astype(float), table["volume_id"]
    mean, std = x.groupby(volume).transform("mean"), x.groupby(volume).transform("std")
    columns = [((x - mean) / (std + 1e-9)).fillna(0).to_numpy()]
    if cfg["context"]:
        columns.append(table.groupby("volume_id")[cfg["context"]].transform("median").to_numpy())
    return np.hstack(columns)


def fit_and_score(train, test, prefix, settings=None):
    """Learn from the training table and score the test table. Scores are only
    comparable within one volume.

    Vesicles: the score is the plain average of two models. The first learns only
    from the real candidates and judges their shape. The second also learns from
    copies without some of the vesicles and uses the volume, so it notices when
    whole vesicles are absent. The first alone misses that, and the second alone
    is less accurate on the real candidates.
    """
    cfg = dict(DATASETS[prefix], **(settings or {}))  # settings: e.g. {"leaf": 3, "forests": 1}
    if prefix == "CryoET":
        real = train[train["volume_id"].str.endswith("_0")]  # one group per volume, no copies
        shape = dict(cfg, leaf=2, cues=[c for c in cfg["cues"] if c != "volume"])
        return (forest_score(real, test, shape) + forest_score(train, test, cfg)) / 2
    return forest_score(train, test, cfg)


def forest_score(train, test, cfg):
    target = train["dice"]
    if cfg["target"] == "rank":
        target = target.groupby(train["volume_id"]).rank(pct=True)
    x, score = model_input(train, cfg), 0
    for seed in range(SEED, SEED + cfg["forests"]):
        forest = ExtraTreesRegressor(500, min_samples_leaf=cfg["leaf"], max_features=0.5,
                                     random_state=seed, n_jobs=-1)
        score = score + forest.fit(x, target).predict(model_input(test, cfg)) / cfg["forests"]
    score[(test["volume"] < MIN_VOXELS).to_numpy()] = 0  # empty candidates go last
    return score


def load_training(prefix):
    path = TRAINING_DIR / f"training_{prefix}.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path.name} must be in data/training (or run 'python main.py train')")
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Label-free cross-check: first principal component of the
# within-ROI z-scores. Only its sign is taken from the training labels.
# --------------------------------------------------------------------------
def fit_pca(train, prefix):
    cfg = dict(DATASETS[prefix], context=[])
    z = model_input(train, cfg)
    _, _, vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
    component = vt[0]
    target = train["dice"]
    if cfg["target"] == "rank":
        target = target.groupby(train["volume_id"]).rank(pct=True)
    if np.corrcoef(z @ component, target)[0, 1] < 0:
        component = -component  # higher = better, like the learned score
    return {"component": component, "cues": cfg["cues"]}


def pca_score(pca, test, prefix):
    return model_input(test, dict(DATASETS[prefix], cues=pca["cues"], context=[])) @ pca["component"]


# --------------------------------------------------------------------------
# 3D quality alarm: estimates each candidate's Dice on its own,
# from its raw measures, without comparing it with the other candidates.
# --------------------------------------------------------------------------
GOOD_DICE = 0.8      # start of the "good" bands here
ALARM_SHARE = 0.05   # share of good training candidates allowed below the limit (my pick)


def alarm_input(table, prefix):
    cfg = DATASETS[prefix]
    return table[cfg["cues"] + cfg["context"]].astype(float).fillna(-1).to_numpy()


def alarm_forest(train, prefix):
    forest = ExtraTreesRegressor(500, min_samples_leaf=DATASETS[prefix]["leaf"], max_features=0.5,
                                 random_state=SEED, n_jobs=-1)
    return forest.fit(alarm_input(train, prefix), train["dice"])


def fit_alarm(train, prefix):
    """Regressor and limit. The limit comes from estimates for training sources
    left out in turn, because estimates for seen data are too optimistic."""
    groups = train["source"]
    unseen = pd.Series(np.nan, index=train.index)
    for g in groups.unique():
        test = groups == g
        if test.all():
            break
        unseen[test] = alarm_forest(train[~test], prefix).predict(alarm_input(train[test], prefix))
    good = train["dice"] >= GOOD_DICE
    limit = float(unseen[good].quantile(ALARM_SHARE)) if unseen[good].notna().any() else float("nan")
    return {"forest": alarm_forest(train, prefix), "limit": limit}


def apply_alarm(alarm, test, prefix):
    """Estimated Dice and whether it is below the alarm limit."""
    estimate = alarm["forest"].predict(alarm_input(test, prefix))
    return estimate, estimate < alarm["limit"]
