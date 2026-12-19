"""Stand-ins for modules other tasks own, with the contract signatures.

The plan (section 0) says: code against the contracts, and use a stub until the
real module is on dev. train.py and runner.py import the real module first and
fall back to these, so nothing has to change when T1, T2 or T5 merge:

    labels.py, data.py   -> T1 (Andrei)
    metrics.py           -> T2 (Andrei)
    logbook.py           -> T5 (David)

Delete this file once all three are merged.
"""

import json
import os

import numpy as np
from PIL import Image

# ---- labels.py (T1) ----------------------------------------------------------
FERRITE, MARTENSITE, IGNORE = 0, 1, 255


# ---- data.py (T1, plan 3.2) --------------------------------------------------
def data_root():
    return os.environ.get("MH3_DATA", "data")


def load_split(path):
    with open(path) as fh:
        split = json.load(fh)
    return {k: [str(i) for i in split[k]] for k in ("train", "val", "test")}


def load_pair(sample_id):
    root = os.path.join(data_root(), "processed")
    image = np.array(Image.open(os.path.join(root, "images", f"{sample_id}.png")).convert("L"))
    mask = np.array(Image.open(os.path.join(root, "masks", f"{sample_id}.png")))
    if image.shape != mask.shape:
        raise ValueError(f"{sample_id}: image {image.shape} vs mask {mask.shape}")
    bad = set(np.unique(mask).tolist()) - {FERRITE, MARTENSITE, IGNORE}
    if bad:
        raise ValueError(f"{sample_id}: mask has values {sorted(bad)} outside {{0, 1, 255}}")
    return image, mask


# ---- metrics.py (T2, plan 3.3) -----------------------------------------------
def _frac(mask, valid):
    n = valid.sum()
    return float((mask[valid] == MARTENSITE).sum() / n) if n else float("nan")


def score_set(preds, gts):
    inter = np.zeros(2, np.int64)
    union = np.zeros(2, np.int64)
    tp = fp = fn = 0
    per_image, errs = [], []
    for sid in sorted(gts, key=str):
        gt, pred = gts[sid], preds[sid]
        valid = gt != IGNORE
        for c in (FERRITE, MARTENSITE):
            p, t = (pred == c) & valid, (gt == c) & valid
            inter[c] += int((p & t).sum())
            union[c] += int((p | t).sum())
        p, t = (pred == MARTENSITE) & valid, (gt == MARTENSITE) & valid
        tp += int((p & t).sum())
        fp += int((p & ~t).sum())
        fn += int((~p & t).sum())
        u = int((p | t).sum())
        iou_m = float((p & t).sum() / u) if t.any() else float("nan")
        fp_, fg = _frac(pred, valid), _frac(gt, valid)
        per_image.append({"id": sid, "iou_martensite": iou_m, "frac_pred": fp_, "frac_gt": fg})
        if not (np.isnan(fp_) or np.isnan(fg)):
            errs.append(100.0 * (fp_ - fg))
    iou = inter / np.maximum(union, 1)
    return {
        "iou_ferrite": float(iou[0]),
        "iou_martensite": float(iou[1]),
        "miou": float(iou.mean()),
        "precision_martensite": tp / max(tp + fp, 1),
        "recall_martensite": tp / max(tp + fn, 1),
        "frac_err_pp": float(np.mean(errs)) if errs else float("nan"),
        "frac_mae_pp": float(np.mean(np.abs(errs))) if errs else float("nan"),
        "n_images": len(gts),
        "per_image": per_image,
    }


def error_map(image, pred, gt):
    rgb = np.repeat(image[..., None], 3, axis=2).astype(np.uint8)
    rgb[(gt == MARTENSITE) & (pred != MARTENSITE)] = (255, 0, 0)      # missed martensite
    rgb[(gt == FERRITE) & (pred == MARTENSITE)] = (0, 0, 255)         # false martensite
    rgb[gt == IGNORE] = (255, 255, 0)                                  # ignore
    return rgb


# ---- logbook.py (T5, plan 3.6) -----------------------------------------------
def _logbook_path(track, results_dir=None):
    results_dir = results_dir or os.environ.get("MH3_RESULTS", "results")
    return os.path.join(results_dir, "logbook", f"{track}.jsonl")


def append_row(track, row, results_dir=None):
    path = _logbook_path(track, results_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def read_rows(track, results_dir=None):
    path = _logbook_path(track, results_dir)
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
