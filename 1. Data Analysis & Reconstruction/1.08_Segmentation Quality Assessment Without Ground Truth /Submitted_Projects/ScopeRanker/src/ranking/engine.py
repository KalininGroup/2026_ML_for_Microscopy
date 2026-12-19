"""Composite quality indicator. An *estimated quality indicator* (0-100, 50 = dataset median),
not a probability of correctness. Weights are priors, not optima; see sensitivity/calibration."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata

# metric -> (group, direction). Metrics inside a group are averaged first so correlated metrics
# (e.g. consensus_dice / mean_pairwise_dice) are not double counted.
METRICS = {
    "consensus_dice": ("agreement", +1), "mean_pairwise_dice": ("agreement", +1),
    "boundary_disagreement": ("agreement", -1),
    "edge_score": ("boundary", +1), "grad_percentile": ("boundary", +1),
    "small_object_fraction": ("structure", -1), "hole_fraction": ("structure", -1), "roughness": ("structure", -1),
    "label_speckle": ("spatial", -1),
    "anomaly_score": ("anomaly", -1),
}
GROUPS = ["agreement", "boundary", "structure", "spatial", "anomaly"]


def robust_stats(df):
    st = {}
    for m in METRICS:
        x = df[m].dropna().to_numpy(float) if m in df else np.array([])
        if len(x) == 0:
            st[m] = (0.0, np.inf)
            continue
        med = np.median(x)
        sc = 1.4826 * np.median(np.abs(x - med))
        if sc < 1e-9:
            sc = x.std()
        st[m] = (med, sc if sc > 1e-9 else np.inf)
    return st


def metric_scores(df, stats, clip=3.0):
    out = pd.DataFrame(index=df.index)
    for m, (g, d) in METRICS.items():
        med, sc = stats[m]
        z = d * (df[m].astype(float) - med) / sc if m in df else np.nan
        out[f"s_{m}"] = 50 + 50 * np.clip(z, -clip, clip) / clip
    return out


def group_scores(ms):
    out = pd.DataFrame(index=ms.index)
    for g in GROUPS:
        cols = [f"s_{m}" for m, (gg, _) in METRICS.items() if gg == g]
        out[f"g_{g}"] = ms[cols].mean(axis=1, skipna=True)
    return out


def composite_from_groups(gdf, weights: dict):
    w = np.array([weights.get(g, 0.0) for g in GROUPS], float)
    G = gdf[[f"g_{g}" for g in GROUPS]].to_numpy(float)
    valid = ~np.isnan(G)
    num = (np.nan_to_num(G) * w).sum(1)
    den = (valid * w).sum(1)
    return pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=gdf.index)


def rank_uncertainty(G, w, n_draws, conc, rng):
    """G: (n_variants, n_groups) with NaN; returns rank mean/5th/95th percentile and P(best) under
    Dirichlet-perturbed group weights."""
    w = np.asarray(w, float)
    W = rng.dirichlet(np.maximum(conc * w / w.sum(), 1e-3), size=n_draws)
    valid = ~np.isnan(G)
    comp = (W @ np.nan_to_num(G).T) / np.maximum(W @ valid.T.astype(float), 1e-9)
    ranks = (-comp).argsort(1).argsort(1) + 1
    return (ranks.mean(0), np.percentile(ranks, 5, axis=0), np.percentile(ranks, 95, axis=0),
            (ranks == 1).mean(0))


def explain(gdf_roi, weights):
    """Contribution of each group relative to the ROI's other variants."""
    w = np.array([weights.get(g, 0.0) for g in GROUPS], float)
    G = gdf_roi[[f"g_{g}" for g in GROUPS]].to_numpy(float)
    valid = ~np.isnan(G)
    wn = valid * w
    wn = wn / np.maximum(wn.sum(1, keepdims=True), 1e-9)
    contrib = wn * (np.nan_to_num(G) - np.nanmean(G, axis=0, keepdims=True).repeat(len(G), 0)) \
        if len(G) > 1 else np.zeros_like(G)
    contrib = np.nan_to_num(contrib)
    texts = []
    for i in range(len(G)):
        order = np.argsort(contrib[i])
        low = [(GROUPS[j], contrib[i, j]) for j in order[:2] if contrib[i, j] < -0.5]
        high = [(GROUPS[j], contrib[i, j]) for j in order[::-1][:2] if contrib[i, j] > 0.5]
        if low:
            texts.append("Pulled down by " + ", ".join(f"{g} ({c:+.1f})" for g, c in low))
        elif high:
            texts.append("Supported by " + ", ".join(f"{g} ({c:+.1f})" for g, c in high))
        else:
            texts.append("Close to peers on all dimensions")
    return contrib, texts


def compute_scores(df, cfg, weights=None):
    rc = cfg["ranking"]
    weights = weights or rc["group_weights"]
    stats = robust_stats(df)
    ms = metric_scores(df, stats, rc["clip_z"])
    gs = group_scores(ms)
    res = pd.concat([df.reset_index(drop=True), ms.reset_index(drop=True), gs.reset_index(drop=True)], axis=1)
    res["composite"] = composite_from_groups(res, weights)
    rng = np.random.default_rng(cfg["anomaly"]["seed"])
    for c in ("rank", "rank_mean", "rank_lo", "rank_hi", "p_best", "explanation"):
        res[c] = np.nan if c != "explanation" else ""
    for c in GROUPS:
        res[f"contrib_{c}"] = np.nan
    for rid, idx in res.groupby("roi_id", sort=False).groups.items():
        sub = res.loc[idx]
        res.loc[idx, "rank"] = rankdata(-sub["composite"].fillna(-1), method="min")
        G = sub[[f"g_{g}" for g in GROUPS]].to_numpy(float)
        rm, lo, hi, pb = rank_uncertainty(G, [weights[g] for g in GROUPS], rc["n_draws"],
                                          rc["dirichlet_concentration"], rng)
        res.loc[idx, ["rank_mean", "rank_lo", "rank_hi", "p_best"]] = np.c_[rm, lo, hi, pb]
        contrib, texts = explain(sub, weights)
        res.loc[idx, [f"contrib_{g}" for g in GROUPS]] = contrib
        res.loc[idx, "explanation"] = texts
    return res


def review_priority(res: pd.DataFrame) -> pd.DataFrame:
    """ROI-level manual-review priority: mean percentile of four heuristic indicators (higher = inspect first)."""
    g = res.groupby("roi_id", sort=False)
    t = pd.DataFrame({
        "mean_disagree_frac": g["disagree_frac"].mean(),
        "best_composite": g["composite"].max(),
        "rank_width": g.apply(lambda d: (d["rank_hi"] - d["rank_lo"]).mean(), include_groups=False),
        "max_anomaly": g["anomaly_score"].max(),
        "snr_proxy": g["img_snr_proxy"].first(),
    })
    def pct(s, invert=False):
        if s.notna().sum() < 2:
            return pd.Series(0.5, index=s.index)
        r = (rankdata(s.fillna(s.median())) - 1) / (len(s) - 1)
        return pd.Series(1 - r if invert else r, index=s.index)
    t["review_priority"] = 100 * pd.concat([pct(t["mean_disagree_frac"]), pct(t["best_composite"], True),
                                            pct(t["rank_width"]), pct(t["max_anomaly"])], axis=1).mean(axis=1)
    return t.sort_values("review_priority", ascending=False).reset_index()


def fit_group_weights(res: pd.DataFrame, gt: pd.DataFrame, metric="dice"):
    """Calibrate group weights (non-negative least squares) against permitted GT.
    Features and target are centred per ROI so only within-ROI ordering is learned."""
    m = res.merge(gt[["roi_id", "variant", metric]], on=["roi_id", "variant"])
    gcols = [f"g_{g}" for g in GROUPS]
    X = m.groupby("roi_id")[gcols].transform(lambda c: c - c.mean()).fillna(0).to_numpy()
    y = (m[metric] - m.groupby("roi_id")[metric].transform("mean")).to_numpy()
    w, _ = nnls(X, y)
    if w.sum() <= 0:
        return {g: 1.0 for g in GROUPS}
    w = w / w.sum() * len(GROUPS)
    return dict(zip(GROUPS, w))
