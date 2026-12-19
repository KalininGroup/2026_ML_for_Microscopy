"""Checks of a combiner (`hack.common.combine`) before we trust it. None of them reads the ground truth.

- `group_cv`: folds held out by `group`, so no near-copy of a test case is seen in training. Every copy of a
  prediction shares its prediction's group, so it stays in the same fold.
- `leave_kind_out`: train without one kind of copy (a damage, or a copy kind), test on it. If the score only catches
  what it has seen, it learned our damage functions, not quality.
- `partial_dependence`: how the score moves with one feature, the others as they are (optionally per context bin).
- `importance`: permutation importance (drop in AUC when a column is shuffled).
- `spectral_weights`: feature weights with no copies at all, from how the features agree with one another across
  predictions (spectral meta-learner, continuous version). A cross-check of the trained weights.

Metrics:
- `auc`: original-like (target 1) against bad (target 0), over all test rows.
- `pair_acc`: for each prediction, the share of its bad copies that score below its original (ties count half).
  This is closest to picking: the score has to rank a prediction above its own damaged versions.
- `nuisance_drop`: how much lower than its original a copy that should still score as good (image nuisance)
  scores. Near 0 is right.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from hack.common import combine

PRED_KEYS = ["dataset", "volume", "pred_id"]


def _keys(df: pd.DataFrame) -> list[str]:
    return [k for k in PRED_KEYS if k in df]


def pair_accuracy(copies: pd.DataFrame, score: np.ndarray) -> float:
    """Mean over predictions of the share of their target-0 copies scored below their original.

    A copy with no original of its own (`wrong_image`: its pred_id names the source label, "<volume>/<pred_id>")
    is compared with the median original score of the volume it was put on."""
    d = copies.assign(_s=score)
    o = d[d["copy_kind"] == "original"]
    orig = o.groupby(_keys(d))["_s"].first().rename("_o")
    bad = d[d["target"] == 0].join(orig, on=_keys(d), how="left")
    if "volume" in d and bad["_o"].isna().any():
        vol_keys = [k for k in ("dataset", "volume") if k in d]
        med = o.groupby(vol_keys)["_s"].median().rename("_m")
        bad = bad.join(med, on=vol_keys)
        bad["_o"] = bad["_o"].fillna(bad["_m"])
    bad = bad.dropna(subset=["_o"])
    if bad.empty:
        return np.nan
    win = (bad["_o"] > bad["_s"]) + 0.5 * (bad["_o"] == bad["_s"])
    return float(win.groupby([bad[k] for k in _keys(bad)]).mean().mean())


def nuisance_drop(copies: pd.DataFrame, score: np.ndarray) -> float:
    """Mean of (original score - copy score) over copies that should still score as good (target 1, not the
    original, e.g. image nuisances). Near 0 is right; large means the score punishes changes that are not errors."""
    d = copies.assign(_s=score)
    orig = d[d["copy_kind"] == "original"].groupby(_keys(d))["_s"].first().rename("_o")
    ok = d[(d["target"] == 1) & (d["copy_kind"] != "original")].join(orig, on=_keys(d), how="inner")
    return float((ok["_o"] - ok["_s"]).mean()) if len(ok) else np.nan


def _metrics(copies: pd.DataFrame, score: np.ndarray) -> dict:
    y = copies["target"].to_numpy()
    auc = roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan
    return {"auc": auc, "pair_acc": pair_accuracy(copies, score), "nuisance_drop": nuisance_drop(copies, score),
            "n_rows": len(copies), "n_groups": copies["group"].nunique()}


def group_cv(copies: pd.DataFrame, n_folds: int = 5, **params) -> pd.DataFrame:
    """One row per fold and method (`combiner`, `equal_rank`), with `auc` and `pair_acc` on the held-out groups."""
    n_folds = min(n_folds, copies["group"].nunique())
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(copies, groups=copies["group"])):
        train, test = copies.iloc[tr], copies.iloc[te]
        assert not set(train["group"]) & set(test["group"])
        model = combine.fit(train, **params)
        eq = combine.EqualRank.fit(train[train["copy_kind"] == "original"])
        for method, s in (("combiner", model.score(test)), ("equal_rank", eq.score(test))):
            rows.append({"fold": fold, "method": method} | _metrics(test, s))
    return pd.DataFrame(rows)


def leave_kind_out(copies: pd.DataFrame, by: str = "damage", n_folds: int = 5, **params) -> pd.DataFrame:
    """For each kind in column `by` (among non-original copies): train on the other kinds of the training groups,
    test on that kind in the held-out groups. Also reports the same test when the kind was seen in training."""
    kinds = sorted(copies.loc[copies["copy_kind"] != "original", by].dropna().unique())
    n_folds = min(n_folds, copies["group"].nunique())
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(copies, groups=copies["group"])):
        train, test = copies.iloc[tr], copies.iloc[te]
        seen = combine.fit(train, **params)
        for k in kinds:
            is_k_tr = (train[by] == k) & (train["copy_kind"] != "original")
            if is_k_tr.all() or train.loc[~is_k_tr, "target"].nunique() < 2:
                continue
            unseen = combine.fit(train[~is_k_tr], **params)
            t = test[(test["copy_kind"] == "original") | ((test[by] == k) & (test["copy_kind"] != "original"))]
            if (t["copy_kind"] != "original").sum() == 0:
                continue
            for setting, m in (("unseen", unseen), ("seen", seen)):
                rows.append({"fold": fold, by: k, "setting": setting} | _metrics(t, m.score(t)))
    return pd.DataFrame(rows)


def partial_dependence(model: combine.Combiner, rows: pd.DataFrame, feature: str, n_grid: int = 20,
                       by: str | None = None, n_bins: int = 3, grid_from: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean score over `rows` when `feature` is set to each grid value for every row.

    The grid spans the 1-99th percentile of the feature in `grid_from` (default `rows`); pass the whole copies table
    so that values only damaged copies reach are on the grid (on originals many penalties are always 0).
    With `by` (a context column), the rows are split into `n_bins` quantile bins of it and one curve is given per bin:
    this is where "feature X matters for small objects only" shows."""
    src = rows if grid_from is None else grid_from
    x = pd.to_numeric(src[feature], errors="coerce").dropna()
    grid = np.unique(np.quantile(x, np.linspace(0.01, 0.99, n_grid))) if len(x) else np.array([])
    if len(grid) < 2 and len(x):
        grid = np.unique([x.min(), x.max()])
    if by is None:
        parts = [("all", rows)]
    else:
        bins = pd.qcut(pd.to_numeric(rows[by], errors="coerce"), n_bins, duplicates="drop")
        parts = [(str(b), rows[bins == b]) for b in bins.cat.categories]
    out = []
    for name, part in parts:
        if part.empty:
            continue
        for g in grid:
            out.append({"feature": feature, "value": g, "bin": name,
                        "score": float(model.score(part.assign(**{feature: g})).mean())})
    return pd.DataFrame(out)


def context_for_bins(rows: pd.DataFrame, candidates: list[str], n_bins: int = 3) -> str | None:
    """The first of `candidates` that splits `rows` into `n_bins` quantile bins (many context columns are mostly 0)."""
    for c in candidates:
        x = pd.to_numeric(rows[c], errors="coerce")
        if pd.qcut(x, n_bins, duplicates="drop").cat.categories.size == n_bins:
            return c
    return None


def importance(model: combine.Combiner, copies: pd.DataFrame, n_repeats: int = 5, seed: int = 0) -> pd.Series:
    """Drop in AUC when each column is shuffled, sorted. Computed on `copies` (use held-out rows if you can)."""
    X = combine._matrix(copies, model.columns)
    r = permutation_importance(model.model, X, copies["target"].to_numpy(), scoring="roc_auc",
                               n_repeats=n_repeats, random_state=seed)
    return pd.Series(r.importances_mean, index=model.columns).sort_values(ascending=False)


def spectral_weights(rows: pd.DataFrame, quality: list[str] | None = None, min_pairs: int = 20) -> pd.Series:
    """Weights from agreement between features, with no copies and no target.

    Each quality feature is seen as a noisy judge of the same unknown quality. Under that model the off-diagonal of
    the rank correlation matrix is close to rank one, w w^T, and w (the leading eigenvector) measures how well each
    feature follows the shared quality. Use one row per prediction (originals only). Pairs of features observed
    together fewer than `min_pairs` times count as uncorrelated. Signs are kept: a negative weight means the feature
    goes against the others."""
    quality = combine._usable(rows, quality if quality is not None else combine.split_columns(rows.columns)[0])
    X = rows[quality].apply(pd.to_numeric, errors="coerce")
    C = X.corr(method="spearman", min_periods=min_pairs).fillna(0.0).to_numpy().copy()
    np.fill_diagonal(C, 0.0)
    # rank-one fit of the off-diagonal: start from the eigenvector, refit the diagonal a few times
    d = np.zeros(len(quality))
    for _ in range(20):
        vals, vecs = np.linalg.eigh(C + np.diag(d))
        w = vecs[:, -1] * np.sqrt(max(vals[-1], 0.0))
        d = w**2
    w = w if w.sum() >= 0 else -w
    return pd.Series(w, index=quality).sort_values(ascending=False)


def fake_copies(n_groups: int = 30, preds_per_group: int = 3, copies_per_pred: int = 6,
                seed: int = 0) -> pd.DataFrame:
    """A copies table with known answers, for testing a combiner.

    - `q_edge`: drops under every damage (with noise); NaN in 10% of rows (a feature that does not apply).
    - `q_texture`: drops under damage only when `ctx_size` is small (below 0.5): a context-dependent weight.
    - `q_noise`: does not respond to damage.
    - `ctx_size`: object size in [0, 1], fixed per prediction.
    - `image_nuisance` copies (target 1) shift `q_noise` and `q_texture` a little but leave `q_edge` alone.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        g_base = rng.normal(0, 0.3)  # look-alike predictions share a level
        for p in range(preds_per_group):
            size = rng.uniform(0, 1)
            edge0, tex0, noise0 = rng.normal(g_base, 0.3), rng.normal(g_base, 0.3), rng.normal(0, 1)
            for c in range(copies_per_pred + 1):
                kind = "original" if c == 0 else ("image_nuisance" if c % 3 == 0 else "label_damage")
                damage = {"original": "none", "image_nuisance": "noise"}.get(kind, ["grow", "speckle"][c % 2])
                level = 0.0 if kind == "original" else rng.choice([0.5, 1.0])
                hit = level if kind == "label_damage" else 0.0
                edge = edge0 - 1.0 * hit + rng.normal(0, 0.1)
                tex = tex0 - (1.0 * hit if size < 0.5 else 0.0) + rng.normal(0, 0.1) \
                    + (rng.normal(0, 0.3) if kind == "image_nuisance" else 0.0)
                noise = noise0 + rng.normal(0, 0.5)
                rows.append({"dataset": "fake", "volume": f"v{g:03d}", "group": f"g{g:03d}", "pred_id": str(p),
                             "copy_id": c, "copy_kind": kind, "damage": damage, "level": level,
                             "target": int(kind != "label_damage"),
                             "q_edge": np.nan if rng.random() < 0.1 else edge, "q_texture": tex,
                             "q_noise": noise, "ctx_size": size})
    return pd.DataFrame(rows)
