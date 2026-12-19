"""Turn a row of quality features into one score, with weights learned from copies, never from the ground truth.

Used by T013 (FIB-SEM) and T010 (3D). The design is in `notes/max_combining_draft.md`. In short: a copies table holds
originals of our own predictions (target 1) and changed copies of them (target 0 for label damage, misregistration
and wrong image; target 1 for image nuisances). A shallow gradient-boosted classifier learns to tell them apart from
the features. Its probability of "original" is the score.

Column rule, shared by every feature table:
- id columns: `ID_COLUMNS` (not all need to be present);
- context columns: names start with `ctx_`; they describe the case (size, contrast) and are never scored themselves;
- every other column is a quality feature: higher is better, NaN where it does not apply.

The score of a row depends on that row only, so a frozen model gives `score(image, label)` as in CONTRACTS.md.

    from hack.common import combine
    model = combine.fit(copies)              # copies: DataFrame in the layout above, with `target`
    model.save(path); model = combine.load(path)
    s = model.score(features)                # one float per row, higher is better
    eq = combine.EqualRank.fit(originals)    # baseline with no learned weights
    s0 = eq.score(features)
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

ID_COLUMNS = ("dataset", "volume", "group", "pred_id", "copy_id", "copy_kind", "damage", "level", "target",
              "image_id", "image_change")  # the last two: which image version a copy was scored on (T031)

DEFAULTS = {"max_depth": 2, "max_leaf_nodes": 6, "learning_rate": 0.05, "max_iter": 200, "min_samples_leaf": 20,
            "l2_regularization": 1.0}


def split_columns(columns) -> tuple[list[str], list[str]]:
    """(quality, context) column names, in their table order. Id columns are left out."""
    cols = [c for c in columns if c not in ID_COLUMNS]
    return [c for c in cols if not c.startswith("ctx_")], [c for c in cols if c.startswith("ctx_")]


def _usable(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Columns that are numeric, not all NaN, and not constant."""
    out = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().any() and x.nunique(dropna=True) > 1:
            out.append(c)
    return out


def _matrix(rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Float matrix of `columns`; a column missing from `rows` is all NaN, extra columns are ignored."""
    return rows.reindex(columns=columns).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _table_hash(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:12]


@dataclass
class Combiner:
    """A fitted combiner. `columns` lists the features it reads, quality first; `info` is saved with it."""

    model: HistGradientBoostingClassifier
    quality: list[str]
    context: list[str]
    info: dict = field(default_factory=dict)

    @property
    def columns(self) -> list[str]:
        return self.quality + self.context

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        """Probability that each row is an original (good) prediction, in [0, 1]; higher is better."""
        return self.model.predict_proba(_matrix(rows, self.columns))[:, 1]

    def save(self, path: str | Path) -> Path:
        """Save the model to `path` (.joblib) and a readable sidecar `path` with suffix .json."""
        path = Path(path).with_suffix(".joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        path.with_suffix(".json").write_text(json.dumps(
            {"quality": self.quality, "context": self.context} | self.info, indent=1))
        return path


def load(path: str | Path) -> Combiner:
    path = Path(path).with_suffix(".joblib")
    model = joblib.load(path)
    if model.info.get("sklearn") != sklearn.__version__:
        print(f"warning: {path.name} was fitted with scikit-learn {model.info.get('sklearn')}, "
              f"this is {sklearn.__version__}")
    return model


def fit(copies: pd.DataFrame, *, quality: list[str] | None = None, context: list[str] | None = None,
        seed: int = 0, **params) -> Combiner:
    """Fit on a copies table with a `target` column (1 = should score as good, 0 = as bad).

    Quality features get a monotone +1 constraint (better on a feature never lowers the score); context columns
    get none. NaN is passed through. Classes are balanced, so the mix of copies does not shift the scores.
    `params` override `DEFAULTS` (HistGradientBoostingClassifier arguments).
    """
    if "target" not in copies:
        raise ValueError("the copies table needs a `target` column")
    q_all, c_all = split_columns(copies.columns)
    quality = _usable(copies, quality if quality is not None else q_all)
    context = _usable(copies, context if context is not None else c_all)
    if not quality:
        raise ValueError("no usable quality feature (all NaN or constant)")
    params = DEFAULTS | params
    model = HistGradientBoostingClassifier(
        monotonic_cst=[1] * len(quality) + [0] * len(context), class_weight="balanced", random_state=seed,
        early_stopping=False, **params)
    y = copies["target"].astype(int).to_numpy()
    model.fit(_matrix(copies, quality + context), y)
    info = {"params": params, "seed": seed, "sklearn": sklearn.__version__, "n_rows": len(copies),
            "n_target_1": int(y.sum()), "copies_hash": _table_hash(copies)}
    if "group" in copies:
        info["n_groups"] = int(copies["group"].nunique())
    return Combiner(model, quality, context, info)


@dataclass
class EqualRank:
    """Baseline with no learned weights: the mean, over quality features, of the row's percentile within a frozen
    reference table (usually the originals). NaN features are skipped. Every feature counts the same; features
    that are mostly <= 0 (penalties) are fine, unlike a geometric mean."""

    reference: dict[str, np.ndarray]  # feature -> sorted non-NaN reference values

    @classmethod
    def fit(cls, reference: pd.DataFrame, quality: list[str] | None = None) -> EqualRank:
        quality = _usable(reference, quality if quality is not None else split_columns(reference.columns)[0])
        ref = {}
        for c in quality:
            x = pd.to_numeric(reference[c], errors="coerce").to_numpy(dtype=float)
            ref[c] = np.sort(x[~np.isnan(x)])
        return cls(ref)

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        cols = list(self.reference)
        X = _matrix(rows, cols)
        P = np.full_like(X, np.nan)
        for j, c in enumerate(cols):
            r = self.reference[c]
            ok = ~np.isnan(X[:, j])
            # midrank percentile: ties share the middle of their run
            lo = np.searchsorted(r, X[ok, j], side="left")
            hi = np.searchsorted(r, X[ok, j], side="right")
            P[ok, j] = (lo + hi) / (2 * len(r))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows with every feature NaN
            out = np.nanmean(P, axis=1)
        return np.where(np.isnan(out), 0.5, out)
