"""Replay scans line by line through a detector and score it the official way.

Streaming uses the organizers' harness (rows handed out one at a time as read-only
copies). Scoring calls the organizers' own metrics.py, so our numbers use exactly
their formulas. We add rates and a per-class breakdown on top.
"""

import importlib
import time

import numpy as np

from . import paths  # noqa: F401  (puts the organizers' code on sys.path)
from .io import CLASS_NAMES, load_scan
from evaluation import harness, metrics  # organizers' code

# Fields a detector may see. sample_source / sample_category are left out on
# purpose: the blind test strips them, so nothing we build may depend on them.
INFO_FIELDS = ("scan_id", "pixel_size_nm", "fov_nm", "nominal_R0_nm", "nominal_alpha_deg",
               "n_lines", "n_columns", "scan_angle_deg")


def load_factory(spec):
    """Import "package.module:ClassName"."""
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def blind_info(entry):
    return {key: entry[key] for key in INFO_FIELDS if key in entry}


def run_one(job):
    """Stream one scan. Returns what scoring needs (no images)."""
    spec, entry = job
    trace, retrace = load_scan(entry)
    started = time.perf_counter()
    result = harness.run_scan(load_factory(spec), trace, retrace, blind_info(entry))
    seconds = time.perf_counter() - started
    return {"scan_id": entry["scan_id"],
            "p_deg": result["p_deg"].astype(np.float64),
            "final_class_probs": result["class_probs"][-1],
            "radius_rmse": radius_error(entry, result["outputs"].get("tip_radius_per_line")),
            "seconds": seconds}


def true_radius(entry):
    """Cap radius per line from the label's tip parameters (classes 1 and 2 only, as scored)."""
    from simulator.tips import CLASSES, radius_per_line, tip_schedule
    label = entry["label"]
    if label["degradation_class"] not in metrics.RADIUS_CLASSES:
        return None
    schedule = tip_schedule(CLASSES[label["degradation_class"]], label["onset_line"],
                            n_lines=entry["n_lines"], **label["tip_params"])
    return radius_per_line(schedule).astype(np.float64)


def radius_error(entry, predicted):
    """Official radius RMSE of one scan; a detector without a radius output gets the
    nominal radius on every line, as in the organizers' score.py."""
    truth = true_radius(entry)
    if truth is None:
        return None
    if predicted is None:
        predicted = np.full(truth.shape, float(entry.get("nominal_R0_nm", 2.0)))
    return metrics.radius_rmse(predicted, truth, entry["label"]["onset_line"])


def to_records(entries, runs):
    """Join detector outputs with labels in the shape metrics.score_scans wants."""
    by_id = {run["scan_id"]: run for run in runs}
    records = []
    for entry in entries:
        run = by_id[entry["scan_id"]]
        records.append({"scan_id": entry["scan_id"],
                        "degradation_class": entry["label"]["degradation_class"],
                        "onset_line": entry["label"]["onset_line"],
                        "n_lines": int(run["p_deg"].size),
                        "p_deg": run["p_deg"],
                        "final_class_probs": run["final_class_probs"],
                        "radius_rmse": run.get("radius_rmse")})
    return records


def calibrate_tau(records, target_far=0.05):
    """Official rule: smallest tau whose false-alarm rate on clean scans <= target."""
    peaks = [float(np.max(r["p_deg"])) for r in records if r["degradation_class"] == 0]
    return metrics.calibrate_threshold(peaks, target_far)


def score(records, tau, target_far=0.05):
    """Official report plus the rates and per-class breakdown we want to track."""
    report = metrics.score_scans(records, tau, target_far)
    rows = report.pop("per_scan")
    degraded = [r for r in rows if r["degradation_class"] > 0]
    outcomes = report["trigger_outcomes_degraded"]
    n = max(len(degraded), 1)
    report["missed_rate_degraded"] = outcomes["missed"] / n
    report["premature_rate_degraded"] = outcomes["premature"] / n
    by_class = {}
    for c in range(1, metrics.N_CLASSES):
        mine = [r for r in degraded if r["degradation_class"] == c]
        lat = np.array([r["latency_lines"] for r in mine], dtype=float)
        by_class[CLASS_NAMES[c]] = {
            "n": len(mine),
            "valid": sum(r["outcome"] == "valid" for r in mine),
            "premature": sum(r["outcome"] == "premature" for r in mine),
            "missed": sum(r["outcome"] == "missed" for r in mine),
            "latency_mean": float(lat.mean()) if lat.size else None,
            "latency_median": float(np.median(lat)) if lat.size else None}
    report["by_class"] = by_class
    report["per_scan"] = rows
    return report


def oracle_records(entries):
    """NOT a detector: a lower bound built from the labels.

    It flags exactly at first_observable_line, the first line where the damaged
    image differs from the healthy one by more than 0.3 nm, and never flags scans
    where that never happens. No real detector can be expected to do better.
    """
    records = []
    for entry in entries:
        label = entry["label"]
        p_deg = np.zeros(entry["n_lines"])
        if label["degradation_class"] > 0 and label["first_observable_line"] >= 0:
            p_deg[label["first_observable_line"]:] = 1.0
        probs = np.zeros(metrics.N_CLASSES)
        probs[label["degradation_class"]] = 1.0
        records.append({"scan_id": entry["scan_id"],
                        "degradation_class": label["degradation_class"],
                        "onset_line": label["onset_line"], "n_lines": entry["n_lines"],
                        "p_deg": p_deg, "final_class_probs": probs})
    return records
