"""Can we trust the atoms? Core module for our team.

Design
------
* One FROZEN finder for every method: the starter's local-maxima detector (threshold 0.25,
  min_distance 4) on the starter's percentile-normalised intensity scale. The normalisation
  constants always come from the RAW image, so the threshold means the same raw intensity
  for every enhancer (Gaussian smoothing reproduces the official baseline exactly).
* Enhancers only change the image the finder looks at.
* Refinement: 'centroid' (starter's 5x5 centroid on the enhanced image) or
  'rawfit' (2D Gaussian + background fitted on the RAW image at each detected column:
  detect on the enhanced image, measure on the raw data).
* Label-free reliability signals per column and per image.

Usage (from the repo root, in the atoms env):
    python ours/trustatoms.py --data data/prepared/ladder-30 --split validation --out outputs/ours/ladder30-val
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter
from scipy.optimize import least_squares

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates

MIN_DIST, THRESH, TOL = 4, 0.25, 2.0  # frozen finder + shared matching tolerance
FIT_RADIUS = 3                        # 7x7 window for raw Gaussian fits


# --------------------------------------------------------------------------- normalisation
def raw_scale(image):
    """Starter's 1-99 percentile normalisation constants, computed on the RAW image."""
    lo, hi = np.percentile(image, [1, 99])
    return lo, max(hi - lo, 1e-12)


def count_quantum(image):
    """If the image is (scaled) Poisson counts, return the size of one count, else None."""
    nz = image[image > 0]
    if image.min() < 0 or nz.size == 0:
        return None
    q = nz.min()
    ratio = image / q
    return float(q) if np.allclose(ratio, np.round(ratio), atol=1e-3) else None


# --------------------------------------------------------------------------- enhancers
def _anscombe(x):
    return 2.0 * np.sqrt(np.maximum(x, 0) + 3.0 / 8.0)


def _inv_anscombe(d):
    # Closed-form approximation of the exact unbiased inverse (Makitalo & Foi 2011)
    d = np.maximum(d, 1e-3)
    s = np.sqrt(1.5)
    return np.maximum(d**2 / 4 + s / 4 / d - 11 / 8 / d**2 + 5 * s / 8 / d**3 - 1 / 8, 0)


def enhance(image, name, image_id=None):
    """Return the enhanced image in RAW intensity units. name: raw | gauss<sigma> | bm3d | unet."""
    if name == "unet":
        import os
        cache = Path(os.environ.get("ATOMS_UNET_CACHE", "outputs/ours/unet_cache"))
        if image_id is None:
            raise ValueError("unet enhancer needs image_id (outputs are precomputed by 07_unet.py cache)")
        out = np.load(cache / f"{image_id}.npy").astype(float)
        lo, span = raw_scale(image)
        return out * span + lo
    if name == "raw":
        return image.astype(float)
    if name.startswith("gauss"):
        return gaussian_filter(image.astype(float), float(name[5:]))
    if name == "bm3d":
        import bm3d

        q = count_quantum(image)
        if q is not None:  # Poisson counts: variance-stabilise, denoise at sigma=1, invert
            counts = image / q
            return _inv_anscombe(bm3d.bm3d(_anscombe(counts), sigma_psd=1.0)) * q
        lo, span = raw_scale(image)  # fallback: Gaussian-noise assumption on normalised image
        s = (image - lo) / span
        sigma = float(np.std(s - gaussian_filter(s, 1.0)) * 1.2)
        return bm3d.bm3d(s, sigma_psd=max(sigma, 1e-3)) * span + lo
    raise ValueError(f"unknown enhancer {name}")


class ConstantModel:
    """Fallback 'classifier' when the training labels contain one class only: predicts that rate."""

    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


# --------------------------------------------------------------------------- frozen finder
def frozen_find(processed, scaled_raw, min_distance=MIN_DIST, threshold=THRESH):
    """The starter's detector and centroid, applied to an already-processed image.
    Returns centroid xy, peak (row, col) and the starter's per-column confidence."""
    size = 2 * min_distance + 1
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = ((processed == maximum_filter(processed, size=size, mode="reflect"))
            & (processed > threshold) & (processed - floor > 1e-8))
    labels, count = label(mask)
    cands = []
    for k in range(1, count + 1):
        rr, cc = np.where(labels == k)
        j = int(np.argmax(processed[rr, cc]))
        cands.append((processed[rr[j], cc[j]], int(rr[j]), int(cc[j])))
    kept = []
    for _, r, c in sorted(cands, key=lambda t: (-t[0], t[1], t[2])):
        if all((r - a) ** 2 + (c - b) ** 2 >= min_distance**2 for a, b in kept):
            kept.append((r, c))
    resid = scaled_raw - gaussian_filter(scaled_raw, 1)
    noise = np.median(np.abs(resid - np.median(resid))) / 0.6745
    xy, conf = [], []
    for r, c in kept:
        r0, r1 = max(0, r - 2), min(processed.shape[0], r + 3)
        c0, c1 = max(0, c - 2), min(processed.shape[1], c + 3)
        patch = processed[r0:r1, c0:c1]
        w = np.maximum(patch - patch.min(), 0)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        xy.append([(w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()] if w.sum() else [c, r])
        prom = max(float(processed[r, c] - floor[r, c]), 0)
        conf.append(prom / (prom + 3 * noise + 1e-12))
    return np.asarray(xy, float).reshape(-1, 2), np.asarray(conf, float)


# --------------------------------------------------------------------------- raw refinement
def fit_raw(scaled_raw, x0, y0, radius=FIT_RADIUS):
    """Fit amp*exp(-r^2/2s^2)+bg on the raw image around (x0,y0).
    Returns dict with position, width, amplitude, SNR, position uncertainty, ok flag."""
    h, w = scaled_raw.shape
    r, c = int(round(y0)), int(round(x0))
    rs, cs = slice(max(r - radius, 0), min(r + radius + 1, h)), slice(max(c - radius, 0), min(c + radius + 1, w))
    yy, xx = np.mgrid[rs, cs]
    z = scaled_raw[rs, cs].astype(float)
    bad = dict(x=x0, y=y0, sigma=np.nan, amp=np.nan, snr=np.nan, pos_unc=np.nan, ok=False)
    if z.size < 12:
        return bad

    def resid(p):
        a, px, py, s, b = p
        return (a * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * s * s)) + b - z).ravel()

    p0 = [max(z.max() - z.min(), 1e-6), x0, y0, 1.5, z.min()]
    lb = [0, x0 - 2.5, y0 - 2.5, 0.5, -np.inf]
    ub = [np.inf, x0 + 2.5, y0 + 2.5, 4.0, np.inf]
    try:
        sol = least_squares(resid, p0, bounds=(lb, ub))
    except Exception:
        return bad
    a, px, py, s, b = sol.x
    dof = max(z.size - 5, 1)
    s2 = float(np.sum(sol.fun**2) / dof)
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
        pos_unc = float(np.sqrt(max(cov[1, 1], 0) + max(cov[2, 2], 0)))
    except np.linalg.LinAlgError:
        pos_unc = np.nan
    at_bound = np.any(np.isclose(sol.x[:4], lb[:4], atol=1e-6) | np.isclose(sol.x[:4], ub[:4], atol=1e-6))
    snr = float(a / np.sqrt(s2)) if s2 > 0 else np.nan
    ok = bool(sol.success and not at_bound and np.isfinite(pos_unc) and 0 <= px < w and 0 <= py < h)
    return dict(x=float(px) if ok else x0, y=float(py) if ok else y0, sigma=float(s), amp=float(a),
                snr=snr, pos_unc=pos_unc, ok=ok)


# --------------------------------------------------------------------------- one image
def analyse_image(image, enhancers=("raw", "gauss1", "bm3d"), refinements=("centroid", "rawfit"), image_id=None):
    """Run every enhancer through the frozen finder, refine, and compute label-free signals.
    Returns {method: {"xy", "columns" (DataFrame), "features" (dict)}}; no reference labels used."""
    lo, span = raw_scale(image)
    scaled = (image - lo) / span
    raw_xy, _ = frozen_find(scaled, scaled)
    zero_frac = float(np.mean(image == 0))
    out = {}
    for enh in enhancers:
        processed = scaled if enh == "raw" else (enhance(image, enh, image_id) - lo) / span
        xy, conf = frozen_find(processed, scaled)
        fits = [fit_raw(scaled, x, y) for x, y in xy]
        # agreement with the raw detections (label-free)
        pairs, dists = match_coordinates(xy, raw_xy, TOL) if len(xy) and len(raw_xy) else (np.empty((0, 2), int), np.empty(0))
        support = np.zeros(len(xy), bool)
        shift = np.full(len(xy), np.nan)
        if len(pairs):
            support[pairs[:, 0]] = True
            shift[pairs[:, 0]] = dists
        n_e, n_r, n_m = len(xy), len(raw_xy), len(pairs)
        agree_f1 = 2 * n_m / (n_e + n_r) if n_e + n_r else 1.0
        cols = pd.DataFrame(dict(
            x_centroid=xy[:, 0] if n_e else [], y_centroid=xy[:, 1] if n_e else [],
            x_rawfit=[f["x"] for f in fits], y_rawfit=[f["y"] for f in fits],
            base_conf=conf, raw_support=support, raw_shift=shift,
            fit_ok=[f["ok"] for f in fits], fit_snr=[f["snr"] for f in fits],
            fit_sigma=[f["sigma"] for f in fits], pos_unc=[f["pos_unc"] for f in fits],
        ))
        snr = cols.fit_snr.where(cols.fit_ok)
        feats = dict(
            n_det=n_e, n_raw_det=n_r, zero_frac=zero_frac,
            base_image_conf=float(np.median(conf)) if n_e else 0.0,
            agree_f1=agree_f1, frac_raw_support=float(support.mean()) if n_e else 0.0,
            median_raw_shift=float(np.nanmedian(shift)) if np.isfinite(shift).any() else np.nan,
            frac_fit_ok=float(cols.fit_ok.mean()) if n_e else 0.0,
            median_snr=float(snr.median()) if snr.notna().any() else 0.0,
            p10_snr=float(snr.quantile(0.1)) if snr.notna().any() else 0.0,
            median_pos_unc=float(cols.pos_unc.where(cols.fit_ok).median()) if cols.fit_ok.any() else np.nan,
        )
        for ref in refinements:
            pts = cols[[f"x_{ref}", f"y_{ref}"]].to_numpy() if n_e else np.empty((0, 2))
            out[f"{enh}+{ref}"] = dict(xy=pts, columns=cols, features=feats)
    return out


# --------------------------------------------------------------------------- dataset harness
def _one(data, row, enhancers, refinements):
    image, ref = read_sample(data, row)
    pixel = float(row["pixel_size_nm"]) if row["pixel_size_nm"] else None
    res = analyse_image(image, enhancers, refinements, row["image_id"])
    img_rows, col_rows, pred_rows = [], [], []
    for method, r in res.items():
        m = localization_metrics(r["xy"], ref, TOL, pixel)
        img_rows.append(dict(image_id=row["image_id"], group_id=row["group_id"], noise_level=row["noise_level"],
                             domain=row["domain"], method=method, **m, **r["features"]))
        # per-column table with reference matching (labels used ONLY for analysis/training)
        cols = r["columns"].copy()
        cols["matched"] = False
        cols["err_px"] = np.nan
        if len(r["xy"]) and len(ref):
            pairs, d = match_coordinates(r["xy"], ref, TOL)
            cols.loc[pairs[:, 0], "matched"] = True
            cols.loc[pairs[:, 0], "err_px"] = d
        cols.insert(0, "method", method)
        cols.insert(0, "image_id", row["image_id"])
        cols["noise_level"] = row["noise_level"]
        cols["group_id"] = row["group_id"]
        col_rows.append(cols)
        conf = r["features"]["base_image_conf"]
        pts = r["xy"]
        if len(pts):
            pred_rows += [dict(image_id=row["image_id"], method=method, x=float(x), y=float(y),
                               confidence=float(c), image_confidence=conf)
                          for (x, y), c in zip(pts, r["columns"].base_conf)]
        else:
            pred_rows.append(dict(image_id=row["image_id"], method=method, x="", y="", confidence="", image_confidence=conf))
    return img_rows, pd.concat(col_rows, ignore_index=True), pred_rows


def run(data, split, out, enhancers, refinements, n_jobs=-1, limit=None):
    from joblib import Parallel, delayed

    rows = read_manifest(data, split)
    if limit:
        rows = rows[:limit]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    results = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(data, r, enhancers, refinements) for r in rows)
    images = pd.DataFrame([x for r in results for x in r[0]])
    columns = pd.concat([r[1] for r in results], ignore_index=True)
    preds = pd.DataFrame([x for r in results for x in r[2]])
    images.to_csv(out / "images.csv", index=False)
    columns.to_csv(out / "columns.csv", index=False)
    preds.to_csv(out / "predictions.csv", index=False)
    pooled = images.groupby("method")[["tp", "fp", "fn", "matched_distance_sum_px"]].sum()
    pooled["f1"] = 2 * pooled.tp / (2 * pooled.tp + pooled.fp + pooled.fn)
    pooled["mean_err_px"] = pooled.matched_distance_sum_px / pooled.tp
    pooled["image_fail_rate"] = images.groupby("method").f1.apply(lambda s: (s < 0.8).mean())
    (out / "run.json").write_text(json.dumps(dict(data=str(data), split=split, n_images=len(rows),
                                                  enhancers=list(enhancers), refinements=list(refinements),
                                                  min_distance=MIN_DIST, threshold=THRESH, tolerance=TOL,
                                                  fit_radius=FIT_RADIUS, seconds=round(time.time() - t, 1)), indent=2))
    print(f"\n{len(rows)} images in {time.time() - t:.0f} s -> {out}\n")
    print(pooled[["f1", "mean_err_px", "image_fail_rate", "tp", "fp", "fn"]].round(4).to_string())
    return images, columns


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--enhancers", default="raw,gauss0.5,gauss1,gauss1.5,gauss2,bm3d")
    ap.add_argument("--refinements", default="centroid,rawfit")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (quick test)")
    a = ap.parse_args()
    run(a.data, a.split, a.out, a.enhancers.split(","), a.refinements.split(","), a.n_jobs, a.limit)
