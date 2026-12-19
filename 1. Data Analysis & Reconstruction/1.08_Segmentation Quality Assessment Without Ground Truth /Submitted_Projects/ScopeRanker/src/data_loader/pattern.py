"""Map an unfamiliar folder layout to ROIs using glob + regex rules (no code changes needed per dataset)."""
from __future__ import annotations
import re
from pathlib import Path
from .roi import ROISpec

DEFAULT_ROI_REGEX = r"([^/\\]+?)\.[A-Za-z0-9]+$"       # file name without extension
DEFAULT_VARIANT_REGEX = r"([^/\\]+)/[^/\\]+$"          # name of the parent folder


def _group(rel: str, rx: str):
    m = re.search(rx, rel)
    if not m:
        return None
    return m.group(1) if m.groups() else m.group(0)


def specs_from_patterns(root, image_glob, pred_glob, gt_glob="", roi_regex=DEFAULT_ROI_REGEX,
                        variant_regex=DEFAULT_VARIANT_REGEX):
    """Returns (specs, report). Globs are relative to root and may use ** for subfolders.
    roi_regex: group 1 of the match on the relative path identifies the ROI (applied to images, predictions, GT).
    variant_regex: group 1 on a prediction's relative path names the segmentation variant."""
    root = Path(root)
    roi_regex = roi_regex.strip() or DEFAULT_ROI_REGEX

    def files(g):
        return sorted(p for p in root.glob(g.strip()) if p.is_file()) if g.strip() else []

    def rel(p):
        return p.relative_to(root).as_posix()

    imgs, gts, preds, unmatched, dup = {}, {}, {}, [], 0
    for p in files(image_glob):
        rid = _group(rel(p), roi_regex)
        if rid:
            imgs[rid] = p
    for p in files(gt_glob):
        rid = _group(rel(p), roi_regex)
        if rid:
            gts[rid] = p
    for p in files(pred_glob):
        rid = _group(rel(p), roi_regex)
        v = _group(rel(p), variant_regex) if variant_regex.strip() else p.stem
        if rid is None or v is None:
            unmatched.append(rel(p))
            continue
        if v in preds.setdefault(rid, {}):
            dup += 1
        preds[rid][v] = p
    specs = [ROISpec(rid, str(imgs[rid]), {v: str(p) for v, p in sorted(preds[rid].items())},
                     str(gts[rid]) if rid in gts else None,
                     file_names={v: rel(p) for v, p in sorted(preds[rid].items())})
             for rid in sorted(imgs) if rid in preds]
    report = {"image_files": len(imgs), "prediction_files": sum(len(x) for x in preds.values()),
              "rois_ready": len(specs), "rois_with_ground_truth": sum(s.has_gt for s in specs),
              "images_without_predictions": sorted(set(imgs) - set(preds))[:8],
              "prediction_rois_without_image": sorted(set(preds) - set(imgs))[:8],
              "unmatched_prediction_files": unmatched[:8], "duplicate_variant_keys": dup}
    return specs, report
