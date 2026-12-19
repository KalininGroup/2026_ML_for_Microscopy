"""Reusable workflow blocks shared by the polymer and wire pipelines.

(The brass pipeline, written first, inlines the same logic with extra
brass-specific diagnostics.)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import bsd, stats


SIGN_AMBIGUOUS = {"pca_curl_uncalibrated", "sem2surface_external"}


def _mean(folds, key, sub):
    v = [f[key][sub] for f in folds if f.get(key) is not None]
    return float(np.mean(v)) if v else None


def geometry_benchmark(quads, H, px_um, region, saved_height=None, extra_heights=None, sig=2.0, exclude=None,
                       n_blocks=4, guard=6):
    """Benchmark 4-quadrant BSD height methods against a registered AFM map.

    Three scores per method, from least to most AFM help:

    * ``reference_free_r``  nothing fitted to the AFM: both maps are levelled by
      their own quadratic, prediction keeps its own scale (and sign).
    * ``height_r``          scale + quadratic background fitted to AFM on
      checkerboard training blocks, scored on held-out blocks.
    * ``half_field_r``      same fit on one contiguous half, scored on the other
      half (spatial extrapolation; for the calibrated method the slope model
      is also trained on that half only).
    * ``half_field_reference_free_r``  new-field score: slope model (if any)
      trained on one half; on the unseen half both maps are levelled by their
      own quadratic and nothing is fitted to the AFM there.

    A ``background_only_quadratic`` row (no BSD at all) shows how much of the
    AFM-assisted score the fitted background alone already explains.
    """
    dec = bsd.decompose(quads)
    vb = dec["valid"]
    rel = dec["reliable"]
    Hs = ndi.gaussian_filter(np.nan_to_num(H), sig)
    gyr, gxr = np.gradient(Hs, px_um)
    feats = [ndi.gaussian_filter(np.nan_to_num(dec[k]), sig) for k in "ABR"]
    w_rel = rel.astype(float)
    qf = {k: np.nan_to_num(v) for k, v in quads.items()}
    _, gxp, gyp, pca_info = bsd.pca_slopes(qf, vb)
    gxp, gyp = ndi.gaussian_filter(gxp, sig), ndi.gaussian_filter(gyp, sig)
    gxa, gya = bsd.geometric_slopes(feats[0], feats[1])
    fixed_h = {"label_geometry_naive": bsd.poisson_dct(gxa, gya, px_um),
               "pca_curl_uncalibrated": bsd.poisson_dct(gxp, gyp, px_um)}
    for k, v in (extra_heights or {}).items():
        fixed_h[k] = np.nan_to_num(v)
    if saved_height is not None:
        fixed_h["instrument_saved_SfS"] = np.nan_to_num(saved_height)
    excl = np.zeros_like(region) if exclude is None else exclude
    splits = {"checkerboard": [bsd.block_split(H.shape, region, n_blocks, par, guard) for par in (0, 1)],
              "half_field": [bsd.half_split(H.shape, region, 1, par, guard) for par in (0, 1)]}
    res = {}
    heights, extras = {}, {}
    for split, folds in splits.items():
        for k, (tr, te) in enumerate(folds):
            mcal = bsd.fit_slope_model(feats, gxr, gyr, tr & rel)
            gxc, gyc = bsd.apply_slope_model(mcal, feats)
            allh = dict(fixed_h)
            allh["afm_calibrated_ABR"] = bsd.weighted_ls(gxc, gyc, w_rel, px_um)
            bg = bsd.background_only_metrics(H, tr, te)
            res.setdefault("background_only_quadratic", {}).setdefault(split, []).append({"h": bg})
            for name, h in allh.items():
                rec = {"h": bsd.height_metrics(h, H, tr, te, 2, True)}
                if split == "half_field":
                    # new-field score: both maps levelled by their own quadratic over the unseen half only
                    rec["free"] = {"r": bsd.reference_free_r(h, H, te, te)}
                if split == "checkerboard":
                    rec["free"] = {"r": bsd.reference_free_r(h, H, region, te)}
                    if excl.any():
                        rec["hx"] = bsd.height_metrics(h, H, tr & ~excl, te & ~excl, 2, True)
                    if name == "afm_calibrated_ABR":
                        rec["s"] = bsd.slope_metrics(gxc, gyc, gxr, gyr, te & rel)
                    if k == 0:
                        rec["bands"] = bsd.bandpass_corr(h, H, region)
                        heights[name] = h
                res.setdefault(name, {}).setdefault(split, []).append(rec)
            if split == "checkerboard" and k == 0:
                extras.update(cal_slopes=(gxc, gyc), split0=(tr, te), det=bsd.detector_azimuths(mcal))
    full_model = bsd.fit_slope_model(feats, gxr, gyr, region & rel)
    table = {}
    for name, r in res.items():
        cb, hf = r["checkerboard"], r["half_field"]
        row = {"height_r": _mean(cb, "h", "pearson_r"), "height_rmse_nm": _mean(cb, "h", "rmse_um") * 1000,
               "fitted_scale": _mean(cb, "h", "scale"), "ref_rms_nm": cb[0]["h"]["ref_rms_um"] * 1000,
               "half_field_r": _mean(hf, "h", "pearson_r"), "half_field_rmse_nm": _mean(hf, "h", "rmse_um") * 1000}
        if name != "background_only_quadratic":
            fr = _mean(cb, "free", "r")
            row["reference_free_r"] = abs(fr) if name in SIGN_AMBIGUOUS else fr
            hfr = _mean(hf, "free", "r")
            row["half_field_reference_free_r"] = abs(hfr) if name in SIGN_AMBIGUOUS else hfr
            row["sign_ambiguous"] = name in SIGN_AMBIGUOUS
            row["bands_r"] = cb[0]["bands"]
        if cb[0].get("hx") is not None:
            row["excl_r"] = _mean(cb, "hx", "pearson_r")
            row["excl_rmse_nm"] = _mean(cb, "hx", "rmse_um") * 1000
        if cb[0].get("s") is not None:
            row["slope_r_gx"] = _mean(cb, "s", "r_gx")
            row["slope_r_gy"] = _mean(cb, "s", "r_gy")
            row["normal_angle_err_median_deg"] = _mean(cb, "s", "median_normal_angle_err_deg")
        table[name] = row
    info = {"pca_orientation": pca_info, "detector_response": extras["det"], "smoothing_sigma_px": sig,
            "full_field_slope_model": {"cx": full_model["cx"].tolist(), "cy": full_model["cy"].tolist()},
            "eval": (f"checkerboard {n_blocks}x{n_blocks} blocks and contiguous left/right halves, 2 folds each, "
                     f"{guard}-px guard band on every block boundary (rows and columns); scale + quadratic "
                     "background (and the calibrated slope model) fitted on training pixels only. "
                     "reference_free_r fits nothing to the AFM; |r| is reported for sign-ambiguous methods.")}
    return {"table": table, "heights": heights, "info": info, "dec": dec, "pca_slopes": (gxp, gyp),
            "ref_slopes": (gxr, gyr), **extras}


def transfer_calibration(model, quads, H, px_um, region, sig=2.0, guard=6):
    """Apply a slope model calibrated on ANOTHER field/sample, with no refit."""
    model = {"cx": np.asarray(model["cx"]), "cy": np.asarray(model["cy"])}
    dec = bsd.decompose(quads)
    feats = [ndi.gaussian_filter(np.nan_to_num(dec[k]), sig) for k in "ABR"]
    gx, gy = bsd.apply_slope_model(model, feats)
    h = bsd.weighted_ls(gx, gy, dec["reliable"].astype(float), px_um)
    folds = [bsd.half_split(H.shape, region, 1, par, guard) for par in (0, 1)]
    hm = [bsd.height_metrics(h, H, tr, te, 2, True) for tr, te in folds]
    bg = [bsd.background_only_metrics(H, tr, te) for tr, te in folds]
    return {"reference_free_r": bsd.reference_free_r(h, H, region, region),
            "half_field_r": float(np.mean([m["pearson_r"] for m in hm])),
            "half_field_rmse_nm": float(np.mean([m["rmse_um"] for m in hm]) * 1000),
            "fitted_scale": float(np.mean([m["scale"] for m in hm])),
            "background_only_half_field_r": float(np.mean([m["pearson_r"] for m in bg]))}


def evidence_z(img, mask, valid, **kw):
    o, z, n = stats.perm_z(img, mask, valid, **kw)
    return {"contrast": o, "z": z, "n_null": n}


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((a & b).sum() / max((a | b).sum(), 1))


def object_match(pred_lab, ref_lab, min_iou=0.3):
    """One-to-one object matching (Hungarian on IoU, threshold `min_iou`).

    Each reference object can be credited to at most one prediction and vice
    versa, so over-segmenting a domain cannot inflate precision.
    Returns dict with tp, n_pred, n_ref, precision, recall, f1, matched IoUs.
    """
    from scipy.optimize import linear_sum_assignment
    pid = np.unique(pred_lab[pred_lab > 0])
    rid = np.unique(ref_lab[ref_lab > 0])
    if len(pid) == 0 or len(rid) == 0:
        return {"tp": 0, "n_pred": int(len(pid)), "n_ref": int(len(rid)), "precision": 0.0, "recall": 0.0, "f1": 0.0}
    both = (pred_lab > 0) & (ref_lab > 0)
    pi = np.searchsorted(pid, pred_lab[both])
    ri = np.searchsorted(rid, ref_lab[both])
    inter = np.zeros((len(pid), len(rid)))
    np.add.at(inter, (pi, ri), 1)
    pa = np.array([(pred_lab == i).sum() for i in pid], float)
    ra = np.array([(ref_lab == i).sum() for i in rid], float)
    iou_m = inter / (pa[:, None] + ra[None, :] - inter)
    r_, c_ = linear_sum_assignment(-iou_m)
    ok = iou_m[r_, c_] >= min_iou
    tp = int(ok.sum())
    prec, rec = tp / len(pid), tp / len(rid)
    return {"tp": tp, "n_pred": int(len(pid)), "n_ref": int(len(rid)), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "min_iou": min_iou,
            "median_iou_of_matches": float(np.median(iou_m[r_, c_][ok])) if tp else None}
