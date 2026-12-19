"""Cross-view agreement, fusion and image-level reliability scores.

Everything here is inference-time only: no reference coordinates are used.
Detection and matching reuse the unmodified official starter functions.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

STARTER_SRC = Path(__file__).resolve().parents[2] / "starter" / "src"
if str(STARTER_SRC) not in sys.path:
    sys.path.insert(0, str(STARTER_SRC))

from atoms_challenge.baseline import predict  # noqa: E402  (official detector)
from atoms_challenge.metrics import match_coordinates  # noqa: E402  (official matcher)

# Fixed official detector configuration (baseline.py defaults / run.py CLI defaults).
DETECTOR = {"min_distance": 4, "threshold": 0.25}
VIEWS = {"raw": 0.0, "gaussian": 1.0}  # Gaussian sigma in px per view
FUSION_RADIUS = 2.0  # cross-view matching radius (px), distinct role from GT tolerance
TAU = 0.5  # px, pre-registered scale for C_combined and column stability

# Candidate detection strategies. Union == filtered union with t=0 (confidences >= 0).
# simplicity: lower is simpler; used only for the final tie-break.
CANDIDATES = [
    {"name": "gaussian_only", "policy": "gaussian_only", "t": None, "simplicity": 0},
    {"name": "union", "policy": "filtered_union", "t": 0.0, "simplicity": 1},
    {"name": "filtered_union_t0.5", "policy": "filtered_union", "t": 0.5, "simplicity": 2},
    {"name": "filtered_union_t0.7", "policy": "filtered_union", "t": 0.7, "simplicity": 3},
    {"name": "filtered_union_t0.85", "policy": "filtered_union", "t": 0.85, "simplicity": 4},
]
F1_TOLERANCE = 0.002  # pragmatic decision threshold, not a significance test
ERROR_TIE_TOLERANCE_PX = 0.001  # mean errors within this are "effectively tied"


def detect_views(image):
    """Run the fixed official atom finder on the raw and Gaussian views."""
    out = {}
    for view, sigma in VIEWS.items():
        r = predict(image, sigma, DETECTOR["min_distance"], DETECTOR["threshold"])
        out[view] = {"xy": r["xy"], "confidence": r["confidence"],
                     "image_confidence": r["image_confidence"]}
    return out


def cross_view_match(raw_xy, gauss_xy, radius=FUSION_RADIUS):
    """One-to-one max-cardinality, then min-total-distance matching (official solver).

    Raw is always passed as the first argument so results are deterministic.
    Returns pairs (k,2) [raw_idx, gauss_idx], distances (k,), unmatched raw / gauss idx.
    """
    raw_xy = np.asarray(raw_xy, float).reshape(-1, 2)
    gauss_xy = np.asarray(gauss_xy, float).reshape(-1, 2)
    pairs, dist = match_coordinates(raw_xy, gauss_xy, tolerance=radius)
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    order = np.argsort(pairs[:, 0], kind="stable")
    pairs, dist = pairs[order], np.asarray(dist, float)[order]
    raw_un = np.setdiff1d(np.arange(len(raw_xy)), pairs[:, 0])
    gauss_un = np.setdiff1d(np.arange(len(gauss_xy)), pairs[:, 1])
    return pairs, dist, raw_un, gauss_un


def fuse(views, candidate, match=None):
    """Return fused coordinates, per-point official confidence, and point source labels.

    gaussian_only : all Gaussian detections.
    filtered_union: matched -> Gaussian coordinate; unmatched single-view detections kept
                    only if their own view's per-column confidence >= t (t=0 -> union).
    """
    g, r = views["gaussian"], views["raw"]
    if candidate["policy"] == "gaussian_only":
        n = len(g["xy"])
        return g["xy"].reshape(-1, 2), np.asarray(g["confidence"], float), np.array(["gaussian"] * n, dtype=object)
    if candidate["policy"] != "filtered_union":
        raise ValueError(candidate["policy"])
    t = candidate["t"]
    pairs, _, raw_un, gauss_un = match if match is not None else cross_view_match(r["xy"], g["xy"])
    matched_set = set(pairs[:, 1].tolist())
    xy, conf, src = [], [], []
    for j in range(len(g["xy"])):  # keep Gaussian order for determinism
        if j in matched_set:
            xy.append(g["xy"][j]); conf.append(g["confidence"][j]); src.append("matched")
        elif g["confidence"][j] >= t:
            xy.append(g["xy"][j]); conf.append(g["confidence"][j]); src.append("gaussian_only")
    for i in raw_un:
        if r["confidence"][i] >= t:
            xy.append(r["xy"][i]); conf.append(r["confidence"][i]); src.append("raw_only")
    return (np.asarray(xy, float).reshape(-1, 2), np.asarray(conf, float),
            np.asarray(src, dtype=object))


def image_scores(views, match=None, tau=TAU):
    """Image-level reliability scores (inference-time, no references)."""
    r, g = views["raw"], views["gaussian"]
    nr, ng = len(r["xy"]), len(g["xy"])
    pairs, dist, _, _ = match if match is not None else cross_view_match(r["xy"], g["xy"])
    m = len(pairs)
    agreement = 2.0 * m / (nr + ng) if (nr + ng) else 0.0
    med = float(np.median(dist)) if m else math.nan
    combined = agreement * math.exp(-med / tau) if m else 0.0
    return {"n_raw": nr, "n_gaussian": ng, "n_matched": m,
            "n_raw_only": nr - m, "n_gaussian_only": ng - m,
            "agreement": agreement, "median_displacement_px": med,
            "mean_displacement_px": float(np.mean(dist)) if m else math.nan,
            "combined": combined,
            "official_gaussian": float(g["image_confidence"]),
            "official_raw": float(r["image_confidence"])}


def column_stability(distance, tau=TAU):
    return np.exp(-np.asarray(distance, float) / tau)


def select_candidate(results, f1_tol=F1_TOLERANCE, err_tol=ERROR_TIE_TOLERANCE_PX):
    """Agreed deterministic rule; independent of input order.

    results: list of {"name", "simplicity", "f1", "mean_error_px" (None if undefined)}.
    1) F1_max; 2) keep F1 >= F1_max - f1_tol; 3) lowest mean error (undefined = +inf);
    4) errors within err_tol of the minimum are tied -> lowest simplicity, then name.
    """
    rs = sorted(results, key=lambda r: (r["simplicity"], r["name"]))
    f1_max = max(r["f1"] for r in rs)
    eligible = [r for r in rs if r["f1"] >= f1_max - f1_tol - 1e-12]
    err = lambda r: math.inf if r["mean_error_px"] is None else float(r["mean_error_px"])
    e_min = min(err(r) for r in eligible)
    tied = [r for r in eligible if err(r) <= e_min + err_tol] if math.isfinite(e_min) else eligible
    chosen = min(tied, key=lambda r: (r["simplicity"], r["name"]))
    return chosen["name"], {"f1_max": f1_max, "eligible": [r["name"] for r in eligible],
                            "min_mean_error_px": e_min, "error_tied": [r["name"] for r in tied],
                            "selected": chosen["name"]}


def merge_identical(policy_outputs):
    """Group candidates whose fused coordinates are identical on every image.

    policy_outputs: {name: {image_id: xy}}; returns list of groups (lists of names).
    """
    names = list(policy_outputs)
    groups = []
    for n in names:
        for grp in groups:
            ref = policy_outputs[grp[0]]
            if all(np.array_equal(ref[k], policy_outputs[n][k]) for k in ref):
                grp.append(n)
                break
        else:
            groups.append([n])
    return groups


# ---------------------------------------------------------------- CSV helpers
def view_rows(image_id, views):
    """Cache rows (official schema + method) for both views; blank row if empty."""
    rows = []
    for view in VIEWS:
        v = views[view]
        if len(v["xy"]) == 0:
            rows.append({"image_id": image_id, "method": view, "x": "", "y": "",
                         "confidence": "", "image_confidence": v["image_confidence"]})
        for (x, y), c in zip(v["xy"], v["confidence"]):
            rows.append({"image_id": image_id, "method": view, "x": float(x), "y": float(y),
                         "confidence": float(c), "image_confidence": v["image_confidence"]})
    return rows


def load_view_cache(path):
    """Inverse of view_rows: {image_id: {view: {xy, confidence, image_confidence}}}."""
    out = {}
    with Path(path).open(newline="") as fh:
        for row in csv.DictReader(fh):
            v = out.setdefault(row["image_id"], {}).setdefault(
                row["method"], {"xy": [], "confidence": [], "image_confidence": float(row["image_confidence"])})
            if row["x"] != "":
                v["xy"].append([float(row["x"]), float(row["y"])])
                v["confidence"].append(float(row["confidence"]))
    for views in out.values():
        for v in views.values():
            v["xy"] = np.asarray(v["xy"], float).reshape(-1, 2)
            v["confidence"] = np.asarray(v["confidence"], float)
    return out


def prediction_rows(image_id, xy, conf, image_confidence):
    """Official prediction CSV rows; exactly one blank-coordinate row if no detections."""
    if not math.isfinite(image_confidence):
        raise ValueError("image_confidence must be finite")
    if len(xy) == 0:
        return [{"image_id": image_id, "x": "", "y": "", "confidence": "",
                 "image_confidence": image_confidence}]
    return [{"image_id": image_id, "x": float(x), "y": float(y), "confidence": float(c),
             "image_confidence": image_confidence} for (x, y), c in zip(xy, conf)]


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
