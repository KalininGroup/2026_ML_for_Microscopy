"""Validation of the ground-truth-free scores against permitted ground truth."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score
from ..ranking import (GROUPS, METRICS, composite_from_groups, fit_group_weights)
from ..quality_metrics.structural import block_mean
from .seg_metrics import all_metrics


def gt_table(specs, cfg) -> pd.DataFrame:
    rows = []
    for s in specs:
        if not s.has_gt:
            continue
        roi = s.load(cfg, with_gt=True)
        for v, m in roi.predictions.items():
            rows.append({"roi_id": roi.roi_id, "variant": v, "file": roi.files.get(v, v), **all_metrics(m, roi.gt)})
    return pd.DataFrame(rows)


def ranking_metrics_per_roi(df, score_col, gt_col="dice", min_variants=3):
    rows = []
    for rid, g in df.groupby("roi_id"):
        g = g.dropna(subset=[score_col, gt_col])
        if len(g) < 2:
            continue
        s, t = g[score_col].to_numpy(float), g[gt_col].to_numpy(float)
        pw, tot = 0.0, 0
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if abs(t[i] - t[j]) < 1e-9:
                    continue
                tot += 1
                ds = s[i] - s[j]
                pw += 0.5 if ds == 0 else float(np.sign(ds) == np.sign(t[i] - t[j]))
        top = int(np.argmax(s))
        r = {"roi_id": rid, "n": len(g), "pairwise_acc": pw / tot if tot else np.nan,
             "regret": float(t.max() - t[top]), "top1_is_best": bool(t[top] >= t.max() - 1e-9)}
        if len(g) >= min_variants and np.ptp(s) > 0 and np.ptp(t) > 0:
            r["spearman"] = float(spearmanr(s, t)[0])
            r["kendall"] = float(kendalltau(s, t)[0])
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(per_roi, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {"n_rois": int(len(per_roi))}
    for c in ("spearman", "kendall", "pairwise_acc", "regret", "top1_is_best"):
        x = per_roi[c].dropna().astype(float).to_numpy() if c in per_roi else np.array([])
        if len(x) == 0:
            out[c] = np.nan; out[f"{c}_ci_lo"] = out[f"{c}_ci_hi"] = np.nan
            continue
        boots = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
        out[c] = float(x.mean()); out[f"{c}_ci_lo"], out[f"{c}_ci_hi"] = np.percentile(boots, [2.5, 97.5])
    return out


def run_validation(scores, gt, cfg) -> pd.DataFrame:
    """Composite vs baselines and ablations. Chance level for Spearman/pairwise accuracy: 0 / 0.5."""
    df = scores.merge(gt[["roi_id", "variant", "dice"]], on=["roi_id", "variant"])
    w = cfg["ranking"]["group_weights"]
    methods = {"composite (equal group weights)": df["composite"]}
    for g in GROUPS:
        methods[f"single group: {g}"] = df[f"g_{g}"]
    for g in GROUPS:
        ww = {k: (0.0 if k == g else v) for k, v in w.items()}
        methods[f"ablation: composite without {g}"] = composite_from_groups(df, ww)
    for m in ("consensus_dice", "edge_score", "small_object_fraction"):
        methods[f"single metric: {m}"] = df[f"s_{m}"]
    rng = np.random.default_rng(0)
    rows = []
    for name, col in methods.items():
        d = df.assign(_s=col.values)
        rows.append({"method": name, **summarise(ranking_metrics_per_roi(d, "_s"))})
    rnd = [summarise(ranking_metrics_per_roi(df.assign(_s=rng.random(len(df))), "_s"), n_boot=50) for _ in range(30)]
    rows.append({"method": "random ranking (30 seeds, mean)",
                 **{k: float(np.nanmean([r[k] for r in rnd])) for k in ("spearman", "pairwise_acc", "regret", "top1_is_best")},
                 "n_rois": rnd[0]["n_rois"]})
    return pd.DataFrame(rows)


def weight_sensitivity(scores, gt, n=200, conc=5.0, seed=0) -> dict:
    df = scores.merge(gt[["roi_id", "variant", "dice"]], on=["roi_id", "variant"])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        w = dict(zip(GROUPS, rng.dirichlet(np.full(len(GROUPS), conc))))
        d = df.assign(_s=composite_from_groups(df, w).values)
        vals.append(summarise(ranking_metrics_per_roi(d, "_s"), n_boot=20)["spearman"])
    v = np.array(vals, float)
    return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "min": float(np.nanmin(v)),
            "max": float(np.nanmax(v)), "n_draws": n}


def calibrated_cv(scores, gt, cfg) -> dict:
    """Leave-one-ROI-out calibration of group weights (no ROI is used to calibrate its own ranking)."""
    rois = sorted(set(scores["roi_id"]) & set(gt["roi_id"]))
    if len(rois) < 4:
        return {"status": "skipped: need >= 4 ROIs with ground truth"}
    parts = []
    for r in rois:
        tr_s = scores[scores.roi_id != r]
        w = fit_group_weights(tr_s, gt[gt.roi_id != r])
        te = scores[scores.roi_id == r].copy()
        te["cal"] = composite_from_groups(te, w).values
        parts.append(te)
    d = pd.concat(parts).merge(gt[["roi_id", "variant", "dice"]], on=["roi_id", "variant"])
    return {"status": "ok", **summarise(ranking_metrics_per_roi(d, "cal"))}


def uncertainty_error_auroc(specs, cfg, max_samples=300_000, seed=0) -> pd.DataFrame:
    """Do disagreement maps highlight voxels where a variant actually errs? (AUROC; 0.5 = no signal.)"""
    from ..pipeline import get_maps
    rng = np.random.default_rng(seed)
    rows = []
    for s in specs:
        if not s.has_gt:
            continue
        roi = s.load(cfg, with_gt=True)
        if len(roi.predictions) < 2:
            continue
        gt = roi.gt
        roi_nogt = s.load(cfg, with_gt=False)
        maps = get_maps(roi_nogt, cfg)
        for v, m in roi.predictions.items():
            err = (m != gt).ravel()
            u = maps["instability"].ravel()
            if err.all() or not err.any():
                continue
            idx = rng.choice(len(err), min(max_samples, len(err)), replace=False)
            rows.append({"roi_id": roi.roi_id, "variant": v, "auroc": float(roc_auc_score(err[idx], u[idx]))})
    return pd.DataFrame(rows)


def compare_anomaly_detectors(specs, cfg, methods=("isolation_forest", "lof", "robust", "ensemble")) -> pd.DataFrame:
    """Which detector's patch scores best track actual patch error? (mean Spearman; evaluation only.)"""
    from ..pipeline import _prep
    from ..uncertainty import disagreement_map
    from ..anomaly_detection import compute_anomaly
    res = {m: [] for m in methods}
    for s in specs:
        if not s.has_gt:
            continue
        roi = s.load(cfg, with_gt=True)
        img, grad, _ = _prep(roi, cfg)
        dmap = disagreement_map(roi.predictions) if len(roi.predictions) > 1 else None
        for m in methods:
            c = {**cfg, "anomaly": {**cfg["anomaly"], "method": m}}
            _, maps, p = compute_anomaly(img, grad, roi.predictions, dmap, c)
            for v, mask in roi.predictions.items():
                e = block_mean(mask != roi.gt, p).ravel()
                a = maps[v].ravel()
                if np.ptp(e) > 0 and np.ptp(a) > 0:
                    res[m].append(spearmanr(a, e)[0])
    return pd.DataFrame([{"method": m, "mean_spearman_patch_error": float(np.mean(v)) if v else np.nan,
                          "n": len(v)} for m, v in res.items()])
