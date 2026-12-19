import csv
import json
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle
from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, pooled, selective_curve

# --- settings ---
DATA = sys.argv[1] if len(sys.argv) > 1 else "data/prepared/experimental"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "all"
OUT = sys.argv[3] if len(sys.argv) > 3 else "outputs/experimental"
METHODS = ["raw", "gauss1", "gauss2", "nlm", "tv"]
K_REPS = 8             # noise-injection replicates per level, image and method
NOISE_MULTS = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1.0, 2.0, 3.0]   # stress levels, chosen on validation
STABLE_R = 1.0         # px: a replicate re-finds a column if within this distance
TOL = 2.0              # shared matching tolerance (px)
AUDIT_R = 2.0          # px: an enhanced column has raw support if a raw column is this close
SEED = 3
MIN_DIST = 4
THRESH = 0.25
NLM_H = 3.0            # x noise; chosen on synthetic validation only
TV_W = 6.0             # x noise; chosen on synthetic validation only

os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
rows = read_manifest(DATA, None if SPLIT == "all" else SPLIT)
per_image = []
pred_rows = []
audit = []
for row in rows:
    img, ref = read_sample(DATA, row)
    lo, hi = np.percentile(img, [1, 99])
    scaled = (img - lo) / max(hi - lo, 1e-12)
    resid = scaled - gaussian_filter(scaled, 1)
    noise = max(1.4826 * np.median(np.abs(resid - np.median(resid))), 1e-3)
    # noise in the original units, for replicates
    noise_raw = noise * (hi - lo)
    raw_xy = None
    for method in METHODS:
        # --- the same atom finder on raw or enhanced input ---
        reps_xy = []
        levels = [0.0] + [mlt for mlt in NOISE_MULTS for k in range(K_REPS)]
        for k in range(len(levels)):
            x = img if k == 0 else img + rng.normal(0, levels[k] * noise_raw, img.shape)
            if method == "raw":
                res = predict(x, sigma=0.0, min_distance=MIN_DIST, threshold=THRESH)
            elif method == "gauss1":
                res = predict(x, sigma=1.0, min_distance=MIN_DIST, threshold=THRESH)
            elif method == "gauss2":
                res = predict(x, sigma=2.0, min_distance=MIN_DIST, threshold=THRESH)
            elif method == "nlm":
                xs = (x - lo) / max(hi - lo, 1e-12)
                den = denoise_nl_means(xs, h=NLM_H * noise, sigma=noise, patch_size=5, patch_distance=6, fast_mode=True)
                res = predict(den, sigma=0.0, min_distance=MIN_DIST, threshold=THRESH)
            else:
                xs = (x - lo) / max(hi - lo, 1e-12)
                den = denoise_tv_chambolle(xs, weight=TV_W * noise)
                res = predict(den, sigma=0.0, min_distance=MIN_DIST, threshold=THRESH)
            if k == 0:
                base = res
            reps_xy.append(res["xy"])
        xy = base["xy"]
        # --- self-consistency: how often each column is re-found, and how far it moves ---
        stab = np.zeros(len(xy))
        spread = np.full(len(xy), np.nan)
        if len(xy):
            hits = np.zeros(len(xy))
            moves = [[] for _ in range(len(xy))]
            for r in reps_xy[1:]:
                if len(r) == 0:
                    continue
                d, j = cKDTree(r).query(xy)
                ok = d <= STABLE_R
                hits += ok
                for i in np.flatnonzero(ok):
                    moves[i].append(d[i])
            stab = hits / (len(reps_xy) - 1)
            spread = np.array([np.sqrt(np.mean(np.square(m))) if m else np.nan for m in moves])
        img_conf_ours = float(np.mean(stab)) if len(stab) else 0.0
        # --- enhancement audit against the raw finder on the same image ---
        if method == "raw":
            raw_xy = xy
        n_new = 0
        n_lost = 0
        shift = []
        new_flag = np.zeros(len(xy), bool)
        lost_tp = []
        if method != "raw" and raw_xy is not None:
            if len(xy) and len(raw_xy):
                d, j = cKDTree(raw_xy).query(xy)
                new_flag = d > AUDIT_R
                n_new = int(np.sum(new_flag))
                shift = d[d <= AUDIT_R].tolist()
                d2, _ = cKDTree(xy).query(raw_xy)
                n_lost = int(np.sum(d2 > AUDIT_R))
                if len(ref):
                    dr, _ = cKDTree(ref).query(raw_xy[d2 > AUDIT_R]) if n_lost else (np.zeros(0), None)
                    lost_tp = (dr <= TOL).tolist()
            else:
                n_new = len(xy)
                n_lost = len(raw_xy)
        # --- score against the reference (evaluation only) ---
        m = localization_metrics(xy, ref, TOL)
        # per-column truth for the reliability check: is each prediction a true positive?
        is_tp = np.zeros(len(xy), bool)
        err_vec = np.full((len(xy), 2), np.nan)
        if len(xy) and len(ref):
            dd, jj = cKDTree(ref).query(xy)
            is_tp = dd <= TOL
            err_vec = np.where(is_tp[:, None], xy - ref[jj], np.nan)
        per_image.append({"image_id": row["image_id"], "method": method, "group_id": row["group_id"],
                          "split": row["split"], "domain": row["domain"], "noise_level": row["noise_level"],
                          **m, "image_confidence": img_conf_ours,
                          "image_confidence_starter": float(base["image_confidence"]),
                          "n_pred": int(len(xy)), "n_ref": int(len(ref)),
                          "enh_new_columns": n_new, "enh_lost_columns": n_lost,
                          "enh_median_shift_px": float(np.median(shift)) if shift else None})
        audit.append({"image_id": row["image_id"], "method": method,
                      "stability": stab.tolist(), "spread_px": [None if np.isnan(s) else float(s) for s in spread],
                      "is_tp": is_tp.tolist(), "starter_conf": base["confidence"].tolist(),
                      "new_vs_raw": new_flag.tolist(), "lost_raw_is_tp": lost_tp,
                      "err_vec": [[None if np.isnan(a) else float(a) for a in e] for e in err_vec]})
        if len(xy):
            for i in range(len(xy)):
                pred_rows.append({"image_id": row["image_id"], "x": float(xy[i, 0]), "y": float(xy[i, 1]),
                                  "confidence": float(stab[i]), "image_confidence": img_conf_ours, "method": method})
        else:
            pred_rows.append({"image_id": row["image_id"], "x": "", "y": "", "confidence": "",
                              "image_confidence": img_conf_ours, "method": method})
    print(row["image_id"], " ".join("%s F1=%.3f" % (r["method"], r["f1"]) for r in per_image[-len(METHODS):]), flush=True)

# --- summaries: full coverage, and selective curves with our confidence vs the starter's ---
summary = {}
for method in METHODS:
    sel = [r for r in per_image if r["method"] == method]
    sel_starter = [dict(r, image_confidence=r["image_confidence_starter"]) for r in sel]
    summary[method] = {"all": pooled(sel),
                       "selective_ours": selective_curve(sel),
                       "selective_starter": selective_curve(sel_starter),
                       "new_columns": int(sum(r["enh_new_columns"] for r in sel)),
                       "lost_columns": int(sum(r["enh_lost_columns"] for r in sel))}
    a = summary[method]["all"]
    print("%-7s F1 %.4f  P %.4f  R %.4f  err %.3f px  new %d lost %d" % (
        method, a["f1"], a["precision"], a["recall"], a["mean_error_px"] or float("nan"),
        summary[method]["new_columns"], summary[method]["lost_columns"]))
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
json.dump(per_image, open(os.path.join(OUT, "per_image.json"), "w"), indent=1)
json.dump(audit, open(os.path.join(OUT, "columns.json"), "w"))
with open(os.path.join(OUT, "predictions.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["image_id", "x", "y", "confidence", "image_confidence", "method"])
    w.writeheader()
    w.writerows(pred_rows)
print("saved", OUT)

# --- one contract-format CSV per method, for the starter scorer ---
for method in METHODS:
    path = os.path.join(OUT, "predictions_%s.csv" % method)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "x", "y", "confidence", "image_confidence"])
        w.writeheader()
        for r in pred_rows:
            if r["method"] == method:
                w.writerow({k: r[k] for k in ["image_id", "x", "y", "confidence", "image_confidence"]})
print("saved per-method CSVs")
