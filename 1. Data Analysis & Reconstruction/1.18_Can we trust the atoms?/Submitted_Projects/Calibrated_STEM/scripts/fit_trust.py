"""Fit the trust layer on the ladder VALIDATION split only.

Models (saved to models/trust.joblib):

* ``agnostic``: P(true column) from raw-evidence + geometry features only (no enhancer
  features). Trained on the pooled candidate tables of raw F* and the *classical*
  enhancers. Applied unchanged to unseen enhancers (U-Net denoiser, heatmap model) to flag
  invented / erased columns.
* ``fused``: P(true column) with all features on the heatmap-model candidate table; used by
  the primary submission (keep p > 0.5).
* image confidence: expected F1 (from out-of-fold calibrated column probabilities) mapped to
  observed image F1 by isotonic regression (out-of-fold, grouped).
* positional sigma: sigma = sqrt((a*crlb)^2 + b^2), fitted by Rayleigh maximum likelihood on
  matched columns.
"""

import json

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from trustatoms.calibrate import ColumnTrustModel, ece, expected_f1
from trustatoms.data import ROOT
from trustatoms.trust import COLUMN_FEATURES

FEAT = ROOT / "outputs" / "features"
AGNOSTIC_FEATURES = [
    "log_glrt_z", "log_finder_z_raw", "in_raw", "in_perm", "amp_rel", "crlb", "chi_local",
    "nn_rel", "n_neigh", "border", "height_raw", "noise_global", "width",
]
import os
CLASSICAL = [e for e in ["raw", "gaussian", "median", "nlm", "tv", "wavelet", "nlm_sigma1", "wavelet_sigma1", "bm3d_sigma1"] if e not in os.environ.get("SKIP_ENH", "").split(",")]


def load(name, split="validation", dataset="ladder-all"):
    d = dict(np.load(FEAT / f"{dataset}__{split}__{name}.npz"))
    f = d["features"]
    if f.shape[1] < len(COLUMN_FEATURES):  # tables built before `heat_std` existed: absent = 0
        d["features"] = np.pad(f, ((0, 0), (0, len(COLUMN_FEATURES) - f.shape[1])))
    n = d["n_cand"]
    d["img"] = np.repeat(np.arange(len(n)), n)
    d["grp"] = np.repeat(d["group_id"], n)
    return d


def image_f1(d, keep):
    y = d["label"].astype(bool)
    n = len(d["n_cand"])
    tp = np.bincount(d["img"], weights=keep & y, minlength=n)
    fp = np.bincount(d["img"], weights=keep & ~y, minlength=n)
    fn = d["n_ref"] - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 1.0)


def image_expected_f1(d, p, keep):
    out = np.zeros(len(d["n_cand"]))
    starts = np.concatenate([[0], np.cumsum(d["n_cand"])])
    for i in range(len(out)):
        s, e = starts[i], starts[i + 1]
        out[i] = expected_f1(p[s:e], keep[s:e])
    return out


def fit_sigma(crlb, err):
    """Rayleigh ML fit of sigma = sqrt((a*crlb)^2 + b^2) on matched columns."""
    m = np.isfinite(crlb) & np.isfinite(err)
    c, e = np.minimum(crlb[m], 5), err[m]

    def nll(t):
        a, b = np.exp(t)
        s2 = (a * c) ** 2 + b**2
        return np.sum(np.log(s2) + e**2 / (2 * s2))

    r = minimize(nll, np.log([1.0, 0.1]), method="Nelder-Mead")
    a, b = np.exp(r.x)
    return float(a), float(b)


def coverage(crlb, err, a, b, qs=(0.5, 0.68, 0.9, 0.95)):
    m = np.isfinite(crlb) & np.isfinite(err)
    s = np.sqrt((a * np.minimum(crlb[m], 5)) ** 2 + b**2)
    # 2D isotropic Gaussian: P(r < k*s) = 1 - exp(-k^2/2)
    return {q: float(np.mean(err[m] < s * np.sqrt(-2 * np.log(1 - q)))) for q in qs}


def main():
    idx = lambda names: [COLUMN_FEATURES.index(f) for f in names]
    report = {}
    # ---- agnostic model, pooled over classical enhancers
    tabs = {e: load(e) for e in CLASSICAL}
    X = np.concatenate([tabs[e]["features"] for e in CLASSICAL])
    y = np.concatenate([tabs[e]["label"] for e in CLASSICAL]).astype(int)
    g = np.concatenate([tabs[e]["grp"] for e in CLASSICAL])
    agn = ColumnTrustModel(feature_idx=idx(AGNOSTIC_FEATURES)).fit(X, y, g)
    report["agnostic"] = {"oof_auroc": roc_auc_score(y, agn.oof), "oof_ece": ece(agn.oof, y), "n": int(len(y))}
    # per-enhancer OOF expected F1 -> observed F1
    ef, of, offs = [], [], 0
    per = {}
    for e in CLASSICAL:
        d = tabs[e]
        p = agn.oof[offs : offs + len(d["label"])]
        offs += len(d["label"])
        keep = d["member"][:, 0].astype(bool)
        f_obs = image_f1(d, keep)
        f_exp = image_expected_f1(d, p, keep)
        per[e] = {"obs_f1_mean": float(f_obs.mean()), "exp_f1_mean": float(f_exp.mean()),
                  "spearman": float(__import__("scipy.stats").stats.spearmanr(f_exp, f_obs)[0]),
                  "hallucination_auroc": float(roc_auc_score(~d["label"][keep].astype(bool), 1 - p[keep]))
                  if (~d["label"][keep].astype(bool)).any() else None}
        ef.append(f_exp)
        of.append(f_obs)
    iso_agn = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate(ef), np.concatenate(of))
    report["agnostic_per_enhancer_val_oof"] = per
    # ---- fused model on heatmap candidates (all features)
    hm = load("unet_heatmap")
    fused = ColumnTrustModel().fit(hm["features"], hm["label"].astype(int), hm["grp"])
    keep_f = fused.oof > 0.5
    f_obs = image_f1(hm, keep_f)
    f_exp = image_expected_f1(hm, fused.oof, keep_f)
    iso_fused = IsotonicRegression(out_of_bounds="clip").fit(f_exp, f_obs)
    report["fused"] = {"oof_auroc": roc_auc_score(hm["label"], fused.oof), "oof_ece": ece(fused.oof, hm["label"]),
                       "val_oof_image_f1_mean": float(f_obs.mean())}
    # also agnostic model applied to heatmap candidates (unseen enhancer, generalisation)
    p_agn_hm = agn.predict(hm["features"])
    keep_h = hm["member"][:, 0].astype(bool)
    report["agnostic_on_heatmap_val"] = {
        "auroc_all_candidates": roc_auc_score(hm["label"], p_agn_hm),
        "hallucination_auroc_kept": float(roc_auc_score(~hm["label"][keep_h], 1 - p_agn_hm[keep_h])),
    }
    # ---- positional sigma per pipeline (matched columns)
    sig = {}
    for name, d, keep in [("fstar", tabs["raw"], tabs["raw"]["member"][:, 1].astype(bool)),
                          ("fused", hm, keep_f), ("heatmap", hm, keep_h)]:
        m = keep & d["label"].astype(bool)
        a, b = fit_sigma(d["crlb"][m], d["err"][m])
        sig[name] = {"a": a, "b": b, "val_coverage": coverage(d["crlb"][m], d["err"][m], a, b)}
    report["sigma"] = sig
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump({"agnostic": agn, "agnostic_features": AGNOSTIC_FEATURES, "iso_agnostic": iso_agn,
                 "fused": fused, "iso_fused": iso_fused, "sigma": sig, "feature_names": COLUMN_FEATURES},
                out / "trust.joblib")
    (ROOT / "configs" / "trust_fit_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
