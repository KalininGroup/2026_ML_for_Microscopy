"""Pooled metrics, scene-grouped bootstrap intervals, trust/audit models and
selective (error vs coverage) curves. Fitting happens on synthetic VALIDATION
scenes only; the fitted objects are then frozen and applied unchanged.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atoms_challenge.metrics import selective_curve

COL_FEATURES = [
    "raw_z",
    "prom_snr",
    "in_raw",
    "shift_vs_raw",
    "persistence",
    "boot_scatter",
    "nn_rel",
    "border",
]
AUDIT_FEATURES = ["cand_raw_z", "cand_prom_snr", "cand_gap_rel", "cand_border"]


# ------------------------------------------------------------------ pooling
def pooled(df):
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    return pd.Series(
        dict(
            n_images=len(df),
            tp=tp,
            fp=fp,
            fn=fn,
            precision=tp / max(tp + fp, 1),
            recall=tp / max(tp + fn, 1),
            f1=2 * tp / max(2 * tp + fp + fn, 1),
            mean_err_px=df.matched_distance_sum_px.sum() / max(tp, 1),
            image_fail_rate=(df.f1 < 0.8).mean(),
        )
    )


def by_method(images, extra=()):
    return images.groupby(["method", *extra]).apply(pooled, include_groups=False)


def scene_bootstrap(images, stat, n=500, seed=0):
    """Percentile CI that resamples whole base scenes (all variants together)."""
    rng = np.random.default_rng(seed)
    groups = images.group_id.unique()
    parts = dict(list(images.groupby("group_id")))
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        vals.append(stat(pd.concat([parts[g] for g in pick])))
    return np.percentile(vals, [2.5, 97.5])


def paired_delta_ci(images, a, b, metric="f1", n=500, seed=0):
    """Scene-bootstrap CI of pooled metric(b) - metric(a)."""

    def stat(df):
        pa = pooled(df[df.method == a])
        pb = pooled(df[df.method == b])
        return pb[metric] - pa[metric]

    sub = images[images.method.isin([a, b])]
    return stat(sub), scene_bootstrap(sub, stat, n, seed)


# ------------------------------------------------------------------ models
def _fit(X, y, linear=False):
    """Small gradient-boosted trees (nonlinear, monotone-free, seeded).
    linear=True gives the standardized logistic model used for coefficients."""
    if linear:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    else:
        model = HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=15, learning_rate=0.1, l2_regularization=1.0, random_state=0
        )
    model.fit(X, y)
    return model


def available(cols, feats):
    return [f for f in feats if f in cols and cols[f].notna().all()]


def fit_trust(val_cols, features=COL_FEATURES):
    """One column-trust model per method: P(column is a true detection)."""
    models = {}
    for m, c in val_cols.groupby("method"):
        f = available(c, features)
        if c.tp.nunique() < 2:
            continue
        models[m] = (f, _fit(c[f].to_numpy(), c.tp.to_numpy()))
    return models


def apply_trust(cols, models):
    cols = cols.copy()
    cols["p_true"] = np.nan
    for m, (f, model) in models.items():
        idx = cols.method == m
        if idx.any():
            cols.loc[idx, "p_true"] = model.predict_proba(cols.loc[idx, f].to_numpy())[:, 1]
    return cols


def _flag_threshold(y, p):
    """Threshold maximising F1 of the 'possible missed column' flag."""
    best, thr = -1, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f = p >= t
        tp = (f & y).sum()
        f1 = 2 * tp / max(f.sum() + y.sum(), 1)
        if f1 > best:
            best, thr = f1, t
    return float(thr)


def fit_audit(val_audit, folds=4):
    """Audit model per method + flag threshold chosen on out-of-fold
    (scene-grouped) validation predictions."""
    from sklearn.model_selection import GroupKFold

    models = {}
    for m, a in val_audit.groupby("method"):
        if a.is_missed.nunique() < 2:
            continue
        X, y = a[AUDIT_FEATURES].to_numpy(), a.is_missed.to_numpy()
        oof = np.zeros(len(a))
        for tr, te in GroupKFold(folds).split(X, groups=a.group_id):
            oof[te] = _fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        models[m] = (_fit(X, y), _flag_threshold(y, oof))
    return models


def apply_audit(audit, models):
    audit = audit.copy()
    audit["p_missed"] = np.nan
    audit["flag"] = False
    for m, (model, thr) in models.items():
        idx = audit.method == m
        if idx.any():
            p = model.predict_proba(audit.loc[idx, AUDIT_FEATURES].to_numpy())[:, 1]
            audit.loc[idx, "p_missed"] = p
            audit.loc[idx, "flag"] = p >= thr
    return audit


def estimated_f1(images, cols, audit):
    """Image confidence = F1 predicted from the image itself:
    E[TP] = sum p_true, E[FN] = sum p_missed (audit), N = detections."""
    etp = cols.groupby(["image_id", "method"]).p_true.sum()
    efn = audit.groupby(["image_id", "method"]).p_missed.sum()
    out = images.set_index(["image_id", "method"]).copy()
    out["e_tp"] = etp.reindex(out.index).fillna(0.0)
    out["e_fn"] = efn.reindex(out.index).fillna(0.0)
    denom = out.n_pred + out.e_tp + out.e_fn
    out["est_f1"] = np.where(denom > 0, 2 * out.e_tp / denom.where(denom > 0, 1), 0.0)
    return out.reset_index()


# ------------------------------------------------------------------ curves
def selective(images, conf_col):
    rows = [
        dict(
            image_id=r.image_id,
            image_confidence=float(getattr(r, conf_col)),
            f1=r.f1,
            tp=r.tp,
            fp=r.fp,
            fn=r.fn,
            matched_distance_sum_px=r.matched_distance_sum_px,
        )
        for r in images.itertuples()
    ]
    return pd.DataFrame(selective_curve(rows, fractions=np.linspace(0.05, 1, 20)))


def aurc(images, conf_col):
    """Area under the accepted-failure-rate vs coverage curve (lower is better)."""
    order = images.sort_values([conf_col, "image_id"], ascending=[False, True])
    fail = (order.f1 < 0.8).to_numpy()
    return float(np.mean(np.cumsum(fail) / np.arange(1, len(fail) + 1)))


def column_coverage(cols, score="p_true", fractions=np.linspace(0.1, 1, 10)):
    """Retain the most-trusted fraction of detected columns; report how many
    retained columns are false and the matched position error among them."""
    c = cols.sort_values(score, ascending=False)
    out = []
    for f in fractions:
        k = max(1, int(np.ceil(len(c) * f)))
        r = c.iloc[:k]
        out.append(
            dict(
                coverage=k / len(c),
                false_rate=float((~r.tp).mean()),
                mean_err_px=float(r.err.mean()),
                p90_err_px=float(np.nanpercentile(r.err, 90)),
            )
        )
    return pd.DataFrame(out)


def auroc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def audit_restore(images, audit):
    """Pooled F1 if every audit-flagged candidate were added back as a column.
    A flagged candidate counts as a recovered TP when it lies within 2 px of a
    reference column the method missed (is_missed), otherwise as a new FP."""
    rows = []
    for m, im in images.groupby("method"):
        a = audit[(audit.method == m) & audit.flag]
        if not len(a) and m not in set(audit.method):
            continue
        # one candidate per missed column at most (conservative: count unique hits)
        gain = int(a.is_missed.sum())
        new_fp = int((~a.is_missed).sum())
        tp, fp, fn = im.tp.sum(), im.fp.sum(), im.fn.sum()
        rows.append(
            dict(
                method=m,
                f1=2 * tp / (2 * tp + fp + fn),
                f1_restored=2 * (tp + gain) / (2 * (tp + gain) + fp + new_fp + fn - gain),
                recovered=gain,
                added_false=new_fp,
            )
        )
    return pd.DataFrame(rows)


def audit_restore_rescored(dataset, cols, audit, methods):
    """Exact re-scoring with the starter matcher after adding every audit-flagged
    candidate as a detection (restored columns keep the candidate's position)."""
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.metrics import localization_metrics

    ids = set(cols.image_id)
    rows = [r for r in read_manifest(dataset) if r["image_id"] in ids]
    cg = dict(list(cols.groupby("image_id")))
    ag = dict(list(audit[audit.flag].groupby("image_id")))
    out = []
    for r in rows:
        _, ref = read_sample(dataset, r)
        c, a = cg.get(r["image_id"]), ag.get(r["image_id"])
        for m in methods:
            p = c[c.method == m][["x", "y"]].to_numpy() if c is not None else np.empty((0, 2))
            f = a[a.method == m][["x", "y"]].to_numpy() if a is not None else np.empty((0, 2))
            met = localization_metrics(np.vstack([p, f]), ref)
            out.append(dict(image_id=r["image_id"], group_id=r["group_id"], method=m, n_restored=len(f), **met))
    return pd.DataFrame(out)


def gated(images, threshold, low="raw", high="gauss1"):
    """Per image: use `low` when the measured white-noise sigma <= threshold,
    else `high`. Only image-derived information is used for the choice."""
    sig = images[images.method == "raw"].set_index("image_id").white_sigma
    pick = np.where(sig.reindex(images.image_id).to_numpy() <= threshold, low, high)
    return images[images.method.to_numpy() == pick].assign(method="gated")


def fit_noise_gate(val_images, low="raw", high="gauss1"):
    """Threshold on the measured white-noise sigma that maximises pooled F1 of
    the gated pipeline on validation scenes."""
    sig = np.sort(val_images[val_images.method == "raw"].white_sigma.unique())
    grid = np.quantile(sig, np.linspace(0, 1, 201))
    scores = [pooled(gated(val_images, t, low, high)).f1 for t in grid]
    return float(grid[int(np.argmax(scores))])


def unique_recovery(audit, missed):
    """One-to-one recovery: flagged candidates are matched (starter matcher,
    2 px, maximum cardinality) to the DISTINCT reference columns the pipeline
    missed in the same image. Returns per-method counts."""
    from atoms_challenge.metrics import match_coordinates

    f = audit[audit.flag]
    mg = dict(list(missed.groupby(["image_id", "method"])))
    out = {}
    for (iid, m), g in f.groupby(["image_id", "method"]):
        ref = mg.get((iid, m))
        if ref is None:
            continue
        pairs, _ = match_coordinates(g[["x", "y"]].to_numpy(), ref[["x", "y"]].to_numpy(), 2.0)
        out[(iid, m)] = len(pairs)
    s = pd.Series(out, dtype=float)
    if s.empty:
        return pd.Series(dtype=float), s
    return s.groupby(level=1).sum(), s
