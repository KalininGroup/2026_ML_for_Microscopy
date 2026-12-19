"""Shared plumbing for validation and final evaluation (caching, scoring, diagnostics)."""
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import core
from . import reliability as rel
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402

GT_TOLERANCE = 2.0  # official evaluation tolerance (px)


def detect_split(dataset, split, cache_csv):
    """Run both views once per image and cache them; reuse the cache if present."""
    rows = read_manifest(dataset, split)
    cache_csv = Path(cache_csv)
    t0 = time.time()
    if cache_csv.exists():
        views = core.load_view_cache(cache_csv)
        reused = True
    else:
        views, out = {}, []
        for r in rows:
            image, _ = read_sample(dataset, r)
            views[r["image_id"]] = core.detect_views(image)
            out += core.view_rows(r["image_id"], views[r["image_id"]])
        core.write_csv(cache_csv, out, ["image_id", "method", "x", "y", "confidence", "image_confidence"])
        views = core.load_view_cache(cache_csv)  # use exactly what was cached
        reused = False
    missing = {r["image_id"] for r in rows} - set(views)
    if missing:
        raise RuntimeError(f"cache missing images: {sorted(missing)[:3]}")
    return rows, views, {"seconds": round(time.time() - t0, 2), "reused_cache": reused}


def all_matches(views):
    return {k: core.cross_view_match(v["raw"]["xy"], v["gaussian"]["xy"]) for k, v in views.items()}


def all_scores(views, matches):
    return {k: core.image_scores(v, matches[k]) for k, v in views.items()}


def method_outputs(views, matches):
    """Fused outputs for every candidate plus the raw reference view."""
    out = {}
    for c in core.CANDIDATES:
        out[c["name"]] = {k: core.fuse(v, c, matches[k]) for k, v in views.items()}
    out["raw"] = {k: (v["raw"]["xy"], v["raw"]["confidence"], np.array(["raw"] * len(v["raw"]["xy"]), dtype=object))
                  for k, v in views.items()}
    return out


def write_predictions(path, manifest_rows, outputs, image_conf):
    pred = []
    for r in manifest_rows:
        xy, conf, _ = outputs[r["image_id"]]
        pred += core.prediction_rows(r["image_id"], xy, conf, float(image_conf[r["image_id"]]))
    core.write_csv(path, pred, ["image_id", "x", "y", "confidence", "image_confidence"])


def score_method(dataset, split, manifest_rows, outputs, image_conf, outdir):
    """Official evaluation of one method; adds pooled median matched error."""
    outdir = Path(outdir)
    write_predictions(outdir / "predictions.csv", manifest_rows, outputs, image_conf)
    summary, per = rel.run_official(dataset, split, outdir / "predictions.csv", outdir / "official_eval")
    dists = []
    for r in manifest_rows:
        _, truth = read_sample(dataset, r)
        xy = outputs[r["image_id"]][0]
        if len(xy) and len(truth):
            dists.extend(match_coordinates(xy, truth, GT_TOLERANCE)[1].tolist())
    pooled = dict(summary["methods"][next(iter(summary["methods"]))]["all_images"])
    pooled["median_error_px"] = float(np.median(dists)) if dists else None
    pooled["n_failures"] = int(sum(r["f1"] < rel.MIN_F1 for r in per))
    pooled["n_zero_detection_images"] = int(sum(len(outputs[r["image_id"]][0]) == 0 for r in manifest_rows))
    return pooled, per


def nn_diagnostic(outputs):
    """Near-duplicate check: fused points whose nearest fused neighbour is close."""
    res = {"n_points": 0, "nn_lt_2px": 0, "nn_lt_4px": 0, "raw_only_points": 0,
           "raw_only_nn_lt_2px": 0, "raw_only_nn_lt_4px": 0}
    for xy, _, src in outputs.values():
        res["n_points"] += len(xy)
        res["raw_only_points"] += int((src == "raw_only").sum())
        if len(xy) < 2:
            continue
        d = cdist(xy, xy)
        np.fill_diagonal(d, np.inf)
        nn = d.min(1)
        ro = src == "raw_only"
        res["nn_lt_2px"] += int((nn < 2).sum()); res["nn_lt_4px"] += int((nn < 4).sum())
        res["raw_only_nn_lt_2px"] += int((nn[ro] < 2).sum()); res["raw_only_nn_lt_4px"] += int((nn[ro] < 4).sum())
    return res


def _q(a):
    a = np.asarray(a, float)
    if not len(a):
        return None
    return {"n": int(len(a)), "min": float(a.min()), "p05": float(np.percentile(a, 5)),
            "p25": float(np.percentile(a, 25)), "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)), "max": float(a.max()), "mean": float(a.mean())}


def confidence_distributions(views, matches, thresholds=(0.0, 0.5, 0.7, 0.85)):
    """Raw vs Gaussian per-column and image-level official confidence distributions."""
    col = {"raw": [], "gaussian": []}
    un = {"raw_only": [], "gaussian_only": []}
    img = {"raw": [], "gaussian": []}
    zero = {"raw": 0, "gaussian": 0}
    for k, v in views.items():
        _, _, ru, gu = matches[k]
        for view in ("raw", "gaussian"):
            col[view] += v[view]["confidence"].tolist()
            img[view].append(v[view]["image_confidence"])
            zero[view] += int(len(v[view]["xy"]) == 0)
        un["raw_only"] += v["raw"]["confidence"][ru].tolist()
        un["gaussian_only"] += v["gaussian"]["confidence"][gu].tolist()
    allc = np.array(col["raw"] + col["gaussian"], float)
    return {"per_column": {k: _q(a) for k, a in col.items()},
            "unmatched_per_column": {k: _q(a) for k, a in un.items()},
            "unmatched_retained_fraction": {k: {str(t): (float(np.mean(np.asarray(a) >= t)) if a else None)
                                                for t in thresholds} for k, a in un.items()},
            "image_level": {k: _q(a) for k, a in img.items()},
            "zero_detection_images": zero,
            "all_finite": bool(np.isfinite(allc).all()), "all_nonnegative": bool((allc >= 0).all())}


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
