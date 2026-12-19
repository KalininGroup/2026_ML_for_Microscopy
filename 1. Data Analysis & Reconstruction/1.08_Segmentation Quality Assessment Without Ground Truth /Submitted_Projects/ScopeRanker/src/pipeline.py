"""End-to-end ground-truth-free analysis. Ground truth is never loaded here."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from .preprocessing import normalise, gradient_magnitude, image_quality
from .quality_metrics import structural_metrics, boundary_metrics, spatial_metrics, agreement_metrics
from .uncertainty import (disagreement_map, local_instability, deviation_map, boundary_support_map,
                          uncertainty_regions, categorise)
from .anomaly_detection import compute_anomaly, upsample_grid
from .ranking import compute_scores, review_priority


def _prep(roi, cfg):
    p = cfg["preprocessing"]
    img = normalise(roi.image, p["p_low"], p["p_high"])
    grad = gradient_magnitude(img, p["smooth_sigma"])
    step = max(1, grad.size // 1_000_000)
    return img, grad, np.sort(grad.ravel()[::step])


def analyse_roi(roi, cfg) -> list:
    assert roi.gt is None, "Ground truth must not be present during inference"
    img, grad, gsorted = _prep(roi, cfg)
    masks = roi.predictions
    iq = image_quality(img, cfg["preprocessing"]["smooth_sigma"])
    agree = agreement_metrics(masks)
    dmap = disagreement_map(masks) if len(masks) > 1 else None
    union = np.any(list(masks.values()), axis=0)
    dfrac = float((dmap > 0).sum() / max(union.sum(), 1)) if dmap is not None else float("nan")
    ascore, _, _ = compute_anomaly(img, grad, masks, dmap, cfg)
    p3 = cfg["spatial"]["patch_2d" if roi.ndim == 2 else "patch_3d"]
    rows = []
    for v, m in masks.items():
        row = {"roi_id": roi.roi_id, "variant": v, "file": roi.files.get(v, v),
               "n_variants": len(masks), "ndim": roi.ndim, "disagree_frac": dfrac}
        row.update({f"img_{k}": x for k, x in iq.items()})
        row.update(structural_metrics(m, cfg["structure"]["min_object_voxels"]))
        row.update(boundary_metrics(m, grad, gsorted, cfg["boundary"]["shift"]))
        row.update(spatial_metrics(m, p3))
        row.update(agree[v])
        row["anomaly_score"] = ascore[v]
        rows.append(row)
    return rows


def get_maps(roi, cfg) -> dict:
    """Spatial maps for visual inspection (uncertainty, disagreement, anomaly, boundary support)."""
    img, grad, _ = _prep(roi, cfg)
    masks = roi.predictions
    dmap = disagreement_map(masks) if len(masks) > 1 else np.zeros(img.shape, np.float32)
    inst = local_instability(dmap, cfg["uncertainty"]["instability_size"])
    _, amaps, p = compute_anomaly(img, grad, masks, dmap if len(masks) > 1 else None, cfg)
    out = {"image_norm": img, "gradient": grad, "disagreement": dmap, "instability": inst,
           "regions": uncertainty_regions(inst, cfg["uncertainty"]["region_threshold"],
                                          cfg["uncertainty"]["min_region_voxels"]),
           "deviation": {}, "anomaly": {}, "boundary_support": {}}
    for v, m in masks.items():
        out["deviation"][v] = deviation_map(m, [o for k, o in masks.items() if k != v])
        out["anomaly"][v] = upsample_grid(amaps[v], p, img.shape)
        out["boundary_support"][v] = boundary_support_map(m, grad)
    return out


def analyse_dataset(specs, cfg, progress=None):
    rows, warns = [], {}
    for i, s in enumerate(specs):
        roi = s.load(cfg, with_gt=False)
        if roi.meta["warnings"]:
            warns[s.roi_id] = roi.meta["warnings"]
        rows += analyse_roi(roi, cfg)
        if progress:
            progress(i + 1, len(specs))
    raw = pd.DataFrame(rows)
    scores = compute_scores(raw, cfg)
    scores["category"] = categorise(scores)
    pri = review_priority(scores)
    return {"raw": raw, "scores": scores, "priority": pri, "warnings": warns}
