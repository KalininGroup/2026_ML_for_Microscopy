"""Held-out evaluation from cached probability maps (experiments of PREREGISTRATION.md).

    python -m ours.evaluate e1 --data data/processed --cache-root cache/probs --seeds 0 \\
        --out results/e1 --baseline-dirs results/public results/public_otsu
    python -m ours.evaluate e2 --data data/processed --cache-root cache/probs --seeds 0 1 2 \\
        --out results/e2

E1 (Table 1). For each seed, each outer fold of the starter's Dataset.folds() and each
view, the fraction of the cached map (mean probability over the 8 test-time transforms
of the 1024 crop, written by ours.predict) above SETTINGS["threshold"] is compared with
the label fraction. Each view is one forced-answer policy, unet_<view>, with every
region accepted. Rows use the starter's row format and go through the starter's own
summarize(), so the aggregation (regions within a specimen, then specimens) is the
starter's. This module reads index.json, the labels, the cached maps and the starter's
baseline summary.json files. It never opens an image.

E2 (Table 2). The same maps, fused over five fixed view sets (bse_low first) by the
preregistered rule of PREREGISTRATION.md section 5 (ours.fuse), all views from the same
fold and seed. Same cache checks, same summarize(), same cost source as E1.

E3 (reliability check, PREREGISTRATION.md section 7). Per outer fold and state, a small
ridge model (ours.reliability) predicts the error of the state's fused estimate from
image-only features. It is selected and fitted on the fold's 8 cross-fitted calibration
regions (inner caches, training labels only), frozen, and only then applied to the outer
maps of the held-out regions; held-out labels are opened last, to score it.

    python -m ours.evaluate e3 --data data/processed --cache-root cache/probs --seeds 0 1 2 \\
        --inner-seed 0 --out results/e3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, ThresholdModel, iou

from . import fuse
from . import reliability as rel
from .common import (
    REPO_ROOT,
    SETTINGS,
    VIEWS,
    LeakageError,
    cache_dir,
    code_sha256,
    index_sha256,
    now_stamps,
    resolve_fold,
    sha256_file,
)

PREREG_PATH = REPO_ROOT / "PREREGISTRATION.md"
TOLERANCE_PP = rel.TOLERANCE_PP  # 5 pp, starter = section 6 tolerance; "within 5 pp" means error_pp <= 5
TIGHT_PP = 2.0  # every region within 2 pp -> the preregistered simulated-noise stress test
KILL_PP = 14.26  # H1 fails at 14.26 pp or more (the training-mean control)
TARGET_PP = 5.0  # H1 target: at or below 5 pp
H6_ORDER = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")  # predicted held-out error: worst, middle, best
CONTROLS = ("training_mean", "always_low", "always_high", "random_upgrade", "quality_gate")
EXPECTED_CONTROLS_PP = {  # docs/baseline-results.md, forced answer, 2 decimals
    "fitted": dict(zip(CONTROLS, (14.26, 20.06, 20.97, 19.48, 22.35))),
    "otsu": dict(zip(CONTROLS, (14.26, 15.67, 14.41, 14.43, 15.09))),
}
IOU_SENTENCE = "IoU is limited by view-to-label offsets of up to about 20 pixels in some regions."
COST_UNITS = "dwell_microseconds_times_registered_crop_pixels (the starter's Replay proxy; not time or dose)"
CSV_FIELDS = (
    "seed", "fold", "specimen", "roi", "view", "policy", "threshold",
    "predicted_fraction", "reference_fraction", "error_pp", "signed_error_pp", "iou",
    "cost_single_view", "cost_with_bse_low", "replay_requests",
)

# E2: fixed view sets, in this order; the reference (bse_low) is always first
VIEW_SETS = (
    ("bse_low",),
    ("bse_low", "se_low"),
    ("bse_low", "bse_high"),
    ("bse_low", "se_low", "bse_high"),
    ("bse_low", "se_low", "bse_high", "se_high"),
)
ADDED_VIEWS = VIEW_SETS[-1][1:]
SE_FREE_WITH = {"se_low": "bse_low", "se_high": "bse_high"}  # SE view free with the BSE view of the same dwell
LABEL_SENTENCE = ("The masks were drawn using both SE and BSE contrast, so a gain from fusing them "
                  "may partly reflect how the labels were made.")
E2_CSV_FIELDS = (
    "seed", "fold", "specimen", "roi", "view_set_index", "view_set", "n_views", "threshold",
    "mode", "predicted_fraction", "reference_fraction", "error_pp", "signed_error_pp", "iou",
    "diagnostic_fraction_mean", "diagnostic_error_pp", "diagnostic_signed_error_pp",
    *(f"fraction_{v}" for v in VIEW_SETS[-1]),
    *(f"{v}_{k}" for v in ADDED_VIEWS for k in ("dy", "dx", "peak", "ok", "reason")),
    "cost_charged", "cost_se_free", "cost_charged_low_units", "cost_se_free_low_units",
)


def policy_name(view: str) -> str:
    return f"unet_{view}"


def view_cost(region: dict, view: str) -> float:
    """Replay's charge for one view: dwell_s * 1e6 * crop pixel count (same expression)."""
    return float(float(region["views"][view]["dwell_s"]) * 1e6 * np.prod(region["crop_yxhw"][-2:]))


def carbide_mask(prob, threshold: float | None = None) -> np.ndarray:
    """p > threshold, strictly; the threshold defaults to SETTINGS["threshold"]."""
    t = SETTINGS["threshold"] if threshold is None else threshold
    return np.asarray(prob, dtype=np.float32) > t


def macro_mean(records: list[dict], key: str) -> float:
    """Mean over regions within each specimen, then over specimens (summarize()'s weighting)."""
    specimens = sorted({r["specimen"] for r in records})
    return float(np.mean([np.mean([r[key] for r in records if r["specimen"] == s]) for s in specimens]))


# ------------------------------------------------------------------ inputs


def check_prereg(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"refusing to evaluate: {path} does not exist. The preregistration must be "
            "fixed before any held-out evaluation."
        )
    return {"path": str(path), "sha256": sha256_file(path)}


def outer_folds(dataset: Dataset) -> list[tuple]:
    """(fold, held-out specimen, training regions, held-out regions) per starter fold."""
    return [(f"outer_{s}", s, train, test) for s, train, test in dataset.folds()]


def expected_cache_files(cache_root, seed: int, folds) -> list[Path]:
    files = []
    for fold, _, _, test in folds:
        d = cache_dir(cache_root, fold, seed)
        files.append(d / "meta.json")
        files += [d / f"{r['roi']}__{v}.npy" for r in test for v in VIEWS]
    return files


def seeds_with_cache(cache_root, seeds, folds, allow_missing_seeds: bool) -> tuple[list, list]:
    """Seeds to evaluate and seeds skipped. Any missing file is an error, except that with
    allow_missing_seeds a seed whose files are all absent is skipped."""
    evaluated, skipped, errors = [], [], []
    for seed in seeds:
        files = expected_cache_files(cache_root, seed, folds)
        missing = [f for f in files if not f.exists()]
        if not missing:
            evaluated.append(seed)
        elif len(missing) == len(files) and allow_missing_seeds:
            skipped.append(seed)
        elif len(missing) == len(files):
            errors.append(f"seed {seed}: all {len(files)} cache files absent under {cache_root} "
                          "(--allow-missing-seeds skips a seed that has not been run)")
        else:
            errors.append(f"seed {seed}: {len(missing)} of {len(files)} cache files missing:\n"
                          + "\n".join(f"      {f}" for f in missing))
    if errors:
        raise SystemExit("incomplete cache, nothing evaluated:\n  " + "\n  ".join(errors))
    if not evaluated:
        raise SystemExit(f"no requested seed has a cache under {cache_root}: {list(seeds)}")
    return evaluated, skipped


def check_meta(path: Path, fold: str, seed: int, train, test, index_sha: str) -> dict:
    meta = json.loads(path.read_text(encoding="utf-8"))
    test_rois = sorted(r["roi"] for r in test)
    train_rois = sorted(r["roi"] for r in train)
    trained = sorted(meta.get("training_rois", []))
    problems = []
    if meta.get("fold") != fold or meta.get("seed") != seed:
        problems.append(f"meta.json is fold {meta.get('fold')!r} seed {meta.get('seed')!r}")
    if sorted(meta.get("predict_rois", [])) != test_rois:
        problems.append(f"predict_rois {meta.get('predict_rois')} != held-out regions {test_rois}")
    if set(trained) & set(test_rois):
        problems.append(f"model trained on held-out regions {sorted(set(trained) & set(test_rois))}")
    if trained != train_rois:
        problems.append(f"training_rois {trained} != the fold's training regions {train_rois}")
    if meta.get("data_index_sha256") != index_sha:
        problems.append("data_index_sha256 differs from the index.json of --data")
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems))
    return meta


def load_baselines(dirs, specimens=None, synthetic=None) -> list[dict]:
    """The five starter controls (forced answer) from each baseline summary.json."""
    out = []
    for d in dirs:
        path = Path(d) / "summary.json"
        if not path.is_file():
            raise SystemExit(f"baseline summary not found: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        method = doc.get("method")
        if synthetic is not None and doc.get("synthetic_demo") != synthetic:
            raise SystemExit(f"{path}: synthetic_demo={doc.get('synthetic_demo')} but the data "
                             f"has synthetic={synthetic}; refusing to mix them in one table")
        if doc.get("tolerance_pp") != TOLERANCE_PP:
            raise SystemExit(f"{path}: tolerance_pp {doc.get('tolerance_pp')} != {TOLERANCE_PP}")
        policies = doc.get("policies", {})
        absent = [c for c in CONTROLS if c not in policies]
        if absent:
            raise SystemExit(f"{path}: policies {absent} absent (found {sorted(policies)})")
        controls = {}
        for name in CONTROLS:
            p = policies[name]
            per = p["per_specimen"]
            if specimens is not None and [x["specimen"] for x in per] != list(specimens):
                raise SystemExit(f"{path}: {name} specimens {[x['specimen'] for x in per]} "
                                 f"!= data specimens {list(specimens)}")
            if any(x["coverage"] != 1.0 for x in per):
                raise SystemExit(f"{path}: {name} is not a forced answer (coverage < 1)")
            # published numbers are for the real data; not checked on the synthetic demo
            expected = None if doc.get("synthetic_demo") else EXPECTED_CONTROLS_PP.get(method, {}).get(name)
            controls[name] = {
                "macro_mae_pp": p["mae_pp"],
                "per_specimen_mae_pp": {x["specimen"]: x["mae_pp"] for x in per},
                "macro_iou": p["iou"],
                "n_rois": p["n_rois"],
                # coverage 1, so within = n - (error > tolerance); summarize's tolerance is 5 pp
                "regions_within_5pp": int(sum(
                    x["n_rois"] - round(x["wrong_stop_fraction_of_all"] * x["n_rois"]) for x in per)),
                "cost_proxy": p["cost_proxy"],
                "expected_mae_pp_2dp": expected,
                "reproduces_expected": None if expected is None
                else abs(round(p["mae_pp"], 2) - expected) < 1e-9,
            }
        out.append({"dir": str(d), "method": method, "controls": controls})
    return out


@dataclass
class RunInputs:
    prereg: dict
    run_time: dict
    dataset: Dataset
    index_sha: str
    folds: list
    specimens: list
    seeds: list  # requested, duplicates removed
    evaluated: list
    skipped: list


def start_run(data, cache_root, seeds, allow_missing_seeds: bool, prereg) -> RunInputs:
    """Guards shared by every experiment: the preregistration must exist (checked before
    anything is read), outer folds only, and a complete cache for each evaluated seed."""
    prereg_info = check_prereg(prereg)  # before anything is read
    run_time = now_stamps()
    dataset = Dataset(data)  # reads index.json only; .image() is never called here
    index_sha = index_sha256(data)
    folds = outer_folds(dataset)
    seeds = list(dict.fromkeys(int(s) for s in seeds))
    evaluated, skipped = seeds_with_cache(cache_root, seeds, folds, allow_missing_seeds)
    return RunInputs(prereg_info, run_time, dataset, index_sha, folds,
                     [s for _, s, _, _ in folds], seeds, evaluated, skipped)


def held_out_labels(dataset: Dataset, folds) -> dict:
    return {r["roi"]: dataset.label(r["roi"]) for _, _, _, test in folds for r in test}


def fold_caches(folds, cache_root, seed: int, index_sha: str):
    """(fold, held-out specimen, held-out regions, cache folder, checked meta.json) per fold."""
    for fold, held_out, train, test in folds:
        d = cache_dir(cache_root, fold, seed)
        meta = check_meta(d / "meta.json", fold, seed, train, test, index_sha)
        yield fold, held_out, test, d, meta


def cache_provenance(meta: dict) -> dict:
    return {k: meta.get(k) for k in ("checkpoint", "checkpoint_sha256", "created")}


def region_truth(region: dict, labels: dict) -> tuple[np.ndarray, float]:
    """The region's label (checked against the crop shape) and its reference fraction."""
    truth = labels[region["roi"]]
    shape = tuple(region["crop_yxhw"][-2:])
    if truth.shape != shape:
        raise SystemExit(f"label of {region['roi']}: shape {truth.shape} != crop {shape}")
    return truth, float(truth.mean())


def load_checked_map(d: Path, region: dict, view: str, entries: dict, threshold: float):
    """One cached map and its mask, checked: float16, crop shape, values in [0, 1], and its
    fraction equal to the one meta.json recorded when the map was written."""
    roi = region["roi"]
    shape = tuple(region["crop_yxhw"][-2:])
    meta_key = f"fraction_p{int(round(threshold * 100))}"
    path = d / f"{roi}__{view}.npy"
    prob = np.load(path, allow_pickle=False)
    if prob.dtype != np.float16 or prob.shape != shape:
        raise SystemExit(f"{path}: {prob.dtype} {prob.shape}, expected float16 {shape}")
    if not np.all(np.isfinite(prob)) or prob.min() < 0 or prob.max() > 1:
        raise SystemExit(f"{path}: values outside [0, 1]")
    mask = carbide_mask(prob, threshold)
    predicted = float(mask.mean())
    entry = entries.get(f"{roi}__{view}", {})
    if meta_key not in entry:
        raise SystemExit(f"{d / 'meta.json'}: no {meta_key} for {roi}__{view}")
    if abs(entry[meta_key] - predicted) > 1e-12:
        raise SystemExit(f"{path}: fraction {predicted} != meta.json {meta_key} "
                         f"{entry[meta_key]} (map and meta.json disagree)")
    return prob, mask


def seed_spread(values: list, seeds: list) -> dict:
    return {"seeds": seeds, "macro_mae_pp": values, "mean": float(np.mean(values)),
            "min": min(values), "max": max(values), "range": max(values) - min(values)}


# -------------------------------------------------------------- evaluation


def evaluate_seed(folds, cache_root, seed: int, labels: dict, index_sha: str):
    """Starter-format rows (for summarize), CSV records and cache provenance of one seed."""
    threshold = SETTINGS["threshold"]
    rows, records, provenance = [], [], {}
    for fold, held_out, test, d, meta in fold_caches(folds, cache_root, seed, index_sha):
        provenance[fold] = cache_provenance(meta)
        entries = meta.get("entries", {})
        for region in test:
            roi = region["roi"]
            truth, reference = region_truth(region, labels)
            low_cost = view_cost(region, "bse_low")
            for view in VIEWS:
                _, mask = load_checked_map(d, region, view, entries, threshold)
                predicted = float(mask.mean())
                error = abs(predicted - reference) * 100
                region_iou = iou(mask, truth)
                cost = view_cost(region, view)
                rows.append({  # the starter's row format (benchmark.run); summarize() reads it
                    "held_out_specimen": held_out,
                    "specimen": region["specimen"],
                    "roi": roi,
                    "policy": policy_name(view),
                    "prediction_fraction": predicted,
                    "reference_fraction": reference,
                    "error_pp": error,
                    "iou": region_iou,
                    "accepted": True,
                    "cost_proxy": cost,
                    "requested": view,
                })
                records.append({
                    "seed": seed,
                    "fold": fold,
                    "specimen": region["specimen"],
                    "roi": roi,
                    "view": view,
                    "policy": policy_name(view),
                    "threshold": threshold,
                    "predicted_fraction": predicted,
                    "reference_fraction": reference,
                    "error_pp": error,
                    "signed_error_pp": (predicted - reference) * 100,
                    "iou": region_iou,
                    "cost_single_view": cost,
                    # a real Replay always acquires bse_low first, then the view
                    "cost_with_bse_low": cost if view == "bse_low" else low_cost + cost,
                    "replay_requests": "bse_low" if view == "bse_low" else f"bse_low;{view}",
                })
    return rows, records, provenance


def view_summary(starter: dict, records: list[dict], view: str) -> dict:
    policy = policy_name(view)
    s = starter[policy]
    recs = [r for r in records if r["view"] == view]
    worst = max(recs, key=lambda r: r["error_pp"])
    per_specimen = []
    for entry in s["per_specimen"]:
        group = [r for r in recs if r["specimen"] == entry["specimen"]]
        per_specimen.append({
            "specimen": entry["specimen"],
            "n_rois": entry["n_rois"],
            "mae_pp": entry["mae_pp"],
            "iou": entry["iou"],
            "mean_signed_error_pp": float(np.mean([r["signed_error_pp"] for r in group])),
            "max_error_pp": max(r["error_pp"] for r in group),
            "regions_within_5pp": int(sum(r["error_pp"] <= TOLERANCE_PP for r in group)),
            "regions_within_2pp": int(sum(r["error_pp"] <= TIGHT_PP for r in group)),
        })
    return {
        "policy": policy,
        "n_regions": len(recs),
        "coverage": s["coverage"],
        "macro_mae_pp": s["mae_pp"],
        "macro_iou": s["iou"],
        "mean_signed_error_pp": macro_mean(recs, "signed_error_pp"),
        "max_region_error_pp": worst["error_pp"],
        "max_region_error_roi": worst["roi"],
        "regions_within_5pp": int(sum(r["error_pp"] <= TOLERANCE_PP for r in recs)),
        "regions_within_2pp": int(sum(r["error_pp"] <= TIGHT_PP for r in recs)),
        "cost_single_view": s["cost_proxy"],
        "cost_with_bse_low": macro_mean(recs, "cost_with_bse_low"),
        "per_specimen": per_specimen,
        "starter_summarize": s,
    }


def make_verdict(per_seed: dict, records_by_seed: dict) -> dict:
    if 0 not in records_by_seed:
        return {"evaluated": False, "reason": "seed 0 was not evaluated"}
    v = per_seed["0"][policy_name("bse_low")]
    mae = v["macro_mae_pp"]
    by_specimen = {x["specimen"]: x["mae_pp"] for x in v["per_specimen"]}
    h6 = set(by_specimen) == set(H6_ORDER)
    order = list(H6_ORDER) if h6 else sorted(by_specimen)
    regions = sorted((r for r in records_by_seed[0] if r["view"] == "bse_low"),
                     key=lambda r: (order.index(r["specimen"]), r["roi"]))
    return {
        "evaluated": True,
        "seed": 0,
        "policy": policy_name("bse_low"),
        "macro_mae_pp": mae,
        "kill_threshold_pp": KILL_PP,
        "kill_check": "PASS" if mae < KILL_PP else "FAIL",
        "target_pp": TARGET_PP,
        "target_met": mae <= TARGET_PP,
        "all_regions_within_2pp": v["regions_within_2pp"] == v["n_regions"],
        "regions_within_5pp": v["regions_within_5pp"],
        "regions_within_2pp": v["regions_within_2pp"],
        "n_regions": v["n_regions"],
        "h6_order": order,
        "h6_specimen_mae_pp": [by_specimen[s] for s in order],
        "h6_predicted_order_holds": (by_specimen[order[0]] > by_specimen[order[1]] > by_specimen[order[2]])
        if h6 else None,
        "mean_signed_error_pp": {view: per_seed["0"][policy_name(view)]["mean_signed_error_pp"]
                                 for view in VIEWS},
        "bse_low_regions": [{k: r[k] for k in ("specimen", "roi", "predicted_fraction", "reference_fraction",
                                               "error_pp", "signed_error_pp", "iou")} for r in regions],
    }


# ---------------------------------------------------------------- reports


def _f(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def format_table1(summary: dict) -> str:
    specimens = summary["specimens"]
    seed = summary["primary_seed"]
    n = summary["n_regions"]
    head = (["Predictor", "Macro MAE (pp)"] + [f"MAE {s} (pp)" for s in specimens]
            + ["Macro IoU", "Regions within 5 pp", "Cost", "Cost incl. bse_low first"])
    lines = ["# Table 1 (E1): carbide area fraction, leave one specimen out", ""]
    if summary["synthetic_demo"]:
        lines += ["**SYNTHETIC DATA: software check, not evidence.**", ""]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for b in summary["baselines"]:
        for name, c in b["controls"].items():
            lines.append("| " + " | ".join(
                [f"starter {b['method']}: {name}", _f(c["macro_mae_pp"])]
                + [_f(c["per_specimen_mae_pp"][s]) for s in specimens]
                + [_f(c["macro_iou"], 3), f"{c['regions_within_5pp']}/{c['n_rois']}",
                   f"{c['cost_proxy']:,.0f}", f"{c['cost_proxy']:,.0f}"]) + " |")
    for view in VIEWS:
        v = summary["per_seed"][str(seed)][policy_name(view)]
        mae = {x["specimen"]: x["mae_pp"] for x in v["per_specimen"]}
        lines.append("| " + " | ".join(
            [f"{policy_name(view)} (seed {seed})", _f(v["macro_mae_pp"])]
            + [_f(mae[s]) for s in specimens]
            + [_f(v["macro_iou"], 3), f"{v['regions_within_5pp']}/{v['n_regions']}",
               f"{v['cost_single_view']:,.0f}", f"{v['cost_with_bse_low']:,.0f}"]) + " |")
    lines += [
        "",
        f"Forced answer: all {n} regions answered (coverage 1). MAE and IoU are means over the "
        "regions of a specimen, then over specimens (the starter's summarize()). Within 5 pp means "
        "error <= 5 pp.",
        f"U-Net rows: outer models, seed {seed}; mask = p > {SETTINGS['threshold']} of the cached "
        "mean probability over 8 test-time transforms, standard 1024 crop; one view per row.",
        f"Cost: {COST_UNITS}; mean over regions of a specimen, then specimens. Starter rows already "
        "pay for bse_low. U-Net rows: 'Cost' is the single view; a Replay always acquires bse_low "
        "first, which gives the last column.",
        IOU_SENTENCE,
    ]
    if summary.get("over_seeds"):
        parts = [f"{p} {o['mean']:.2f} ({o['min']:.2f}-{o['max']:.2f})" for p, o in summary["over_seeds"].items()]
        lines.append(f"Macro MAE (pp) over seeds {summary['seeds_evaluated']}, mean (min-max): " + "; ".join(parts) + ".")
    for b in summary["baselines"]:
        bad = [k for k, c in b["controls"].items() if c["reproduces_expected"] is False]
        if bad:
            lines.append(f"Warning: starter {b['method']} ({b['dir']}) does not reproduce the "
                         f"published numbers for {bad}.")
    lines.append(prereg_footer(summary))
    return "\n".join(lines) + "\n"


def prereg_footer(summary: dict) -> str:
    prereg = summary["preregistration"]
    return (f"{Path(prereg['path']).name} sha256 {prereg['sha256']}; evaluated "
            f"{summary['run_time']['local']} ({summary['run_time']['utc']} UTC).")


def format_verdict(summary: dict) -> str:
    v = summary["verdict"]
    out = []
    if summary["synthetic_demo"]:
        out.append("SYNTHETIC DATA: software check, not evidence")
    if not v["evaluated"]:
        return "\n".join(out + [f"E1 verdict: not evaluated ({v['reason']})"])
    mae = v["macro_mae_pp"]
    if v["kill_check"] == "FAIL":
        decision = "H1 fails (preregistered rescue: retrain with intensity inversion, as a deviation)"
    elif v["target_met"]:
        decision = "target met"
    else:
        decision = f"between {TARGET_PP:g} and {KILL_PP} pp: continue"
    out += [
        f"=== E1 verdict: {v['policy']}, outer models, seed 0, all {v['n_regions']} regions answered ===",
        f"macro all-region MAE      {mae:.2f} pp",
        f"kill check (< {KILL_PP} pp)   {v['kill_check']}",
        f"target (<= {TARGET_PP:g} pp)        {'MET' if v['target_met'] else 'NOT MET'}  -> {decision}",
        f"regions within 5 pp       {v['regions_within_5pp']}/{v['n_regions']}; within 2 pp "
        f"{v['regions_within_2pp']}/{v['n_regions']}"
        + ("  -> every region within 2 pp: add the simulated-noise stress test on bse_low"
           if v["all_regions_within_2pp"] and v["target_met"] else ""),
        "per-specimen MAE, H6 order (predicted worst -> best):",
    ]
    out += [f"    {s:14s} {m:6.2f} pp" for s, m in zip(v["h6_order"], v["h6_specimen_mae_pp"])]
    holds = v["h6_predicted_order_holds"]
    out.append("    predicted strict order holds: "
               + ("n/a (specimen names differ from H6)" if holds is None else ("yes" if holds else "no")))
    out.append("mean signed error (pred - ref, macro), seed 0:")
    out.append("    " + "   ".join(f"{view} {e:+.2f}" for view, e in v["mean_signed_error_pp"].items()))
    out.append("bse_low per region, seed 0:")
    out.append(f"    {'specimen':14s} {'roi':34s} {'pred':>7s} {'ref':>7s} {'err pp':>7s} {'signed':>7s} {'IoU':>6s}")
    for r in v["bse_low_regions"]:
        out.append(f"    {r['specimen']:14s} {r['roi']:34s} {r['predicted_fraction']:7.4f} "
                   f"{r['reference_fraction']:7.4f} {r['error_pp']:7.2f} {r['signed_error_pp']:+7.2f} "
                   f"{r['iou']:6.3f}")
    return "\n".join(out)


# --------------------------------------------------------------------- E1


def write_csv(path: Path, fields, records) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)


def write_json(path: Path, doc) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_outputs(out, fields, records, summary: dict, table_name: str, table: str) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "roi_results.csv", fields, records)
    write_json(out / "summary.json", summary)
    (out / table_name).write_text(table, encoding="utf-8")
    return out


def run_e1(data, cache_root, seeds, out, baseline_dirs=(), allow_missing_seeds=False,
           prereg=PREREG_PATH) -> dict:
    run = start_run(data, cache_root, seeds, allow_missing_seeds, prereg)
    folds, evaluated, skipped = run.folds, run.evaluated, run.skipped
    baselines = load_baselines(baseline_dirs, run.specimens, run.dataset.synthetic)
    labels = held_out_labels(run.dataset, folds)

    per_seed, records_by_seed, provenance, all_records = {}, {}, {}, []
    for seed in evaluated:
        rows, records, provenance[str(seed)] = evaluate_seed(folds, cache_root, seed, labels, run.index_sha)
        starter = summarize(rows, TOLERANCE_PP)
        assert sorted(starter) == sorted(policy_name(v) for v in VIEWS)
        per_seed[str(seed)] = {policy_name(v): view_summary(starter, records, v) for v in VIEWS}
        records_by_seed[seed] = records
        all_records += records

    over_seeds = {}
    if len(evaluated) > 1:
        for view in VIEWS:
            maes = [per_seed[str(s)][policy_name(view)]["macro_mae_pp"] for s in evaluated]
            over_seeds[policy_name(view)] = seed_spread(maes, evaluated)

    summary = {
        "experiment": "E1",
        "description": "Fraction of p > threshold per view, outer models, forced answer, "
                       "aggregated by the starter's summarize()",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "run_time": run.run_time,
        "data": str(data),
        "data_index_sha256": run.index_sha,
        "cache_root": str(cache_root),
        "threshold": SETTINGS["threshold"],
        "tolerance_pp": TOLERANCE_PP,
        "views": list(VIEWS),
        "specimens": run.specimens,
        "n_regions": sum(len(test) for _, _, _, test in folds),
        "seeds_requested": run.seeds,
        "seeds_evaluated": evaluated,
        "seeds_skipped_all_files_absent": skipped,
        "primary_seed": 0 if 0 in evaluated else evaluated[0],
        "cost_units": COST_UNITS,
        "cost_note": "cost_single_view = the view's own charge; a real Replay always acquires "
                     "bse_low first, so cost_with_bse_low = bse_low + view (bse_low alone for bse_low)",
        "aggregation": "starter summarize(): mean over regions within a specimen, then over "
                       "specimens; mean signed error uses the same weighting",
        "within_rule": "error_pp <= 5 (and <= 2)",
        "iou_note": IOU_SENTENCE,
        "cache_checks": "per fold and seed: meta.json fold/seed, predict_rois = held-out regions, "
                        "training_rois = the fold's training regions (disjoint from held-out), "
                        "data_index_sha256 = --data index.json, each map's fraction = meta.json's",
        "cache_provenance": provenance,
        "code_sha256": code_sha256(),
        "per_seed": per_seed,
        "over_seeds": over_seeds,
        "baselines": baselines,
        "verdict": make_verdict(per_seed, records_by_seed),
    }

    out = write_outputs(out, CSV_FIELDS, all_records, summary, "table1.md", format_table1(summary))
    for b in baselines:
        for name, c in b["controls"].items():
            if c["reproduces_expected"] is False:
                print(f"WARNING: starter {b['method']} {name} MAE {c['macro_mae_pp']:.2f} pp != "
                      f"published {c['expected_mae_pp_2dp']} ({b['dir']})")
    if skipped:
        print(f"skipped seeds with no cache at all: {skipped}")
    print(format_verdict(summary))
    print(f"wrote {out / 'roi_results.csv'}, {out / 'summary.json'}, {out / 'table1.md'}")
    return summary


# --------------------------------------------------------------------- E2


def set_name(views) -> str:
    return "+".join(views)


def set_cost(region: dict, views, se_free: bool = False) -> float:
    """Sum of the views' Replay charges (view_cost, as in E1). With se_free an SE view costs
    nothing when the BSE view of the same dwell is in the set."""
    return float(sum(0.0 if se_free and SE_FREE_WITH.get(v) in views else view_cost(region, v)
                     for v in views))


def evaluate_seed_e2(folds, cache_root, seed: int, labels: dict, index_sha: str):
    """Starter-format rows for the preregistered fused estimate and for the diagnostic
    fraction mean, CSV records and cache provenance of one seed."""
    threshold = SETTINGS["threshold"]
    rows, diag_rows, records, provenance = [], [], [], {}
    for fold, held_out, test, d, meta in fold_caches(folds, cache_root, seed, index_sha):
        provenance[fold] = cache_provenance(meta)
        entries = meta.get("entries", {})
        for region in test:
            roi = region["roi"]
            truth, reference = region_truth(region, labels)
            maps = {v: load_checked_map(d, region, v, entries, threshold)[0] for v in VIEWS}
            low_cost = view_cost(region, "bse_low")
            for k, views in enumerate(VIEW_SETS, 1):
                name = set_name(views)
                f = fuse.fuse_views({v: maps[v] for v in views}, fuse.REFERENCE, threshold)
                fmean = float(np.mean([f.per_view_fractions[v] for v in views]))
                error = abs(f.fraction - reference) * 100
                diag_error = abs(fmean - reference) * 100
                region_iou = None if f.fused_map is None else iou(f.fused_map > threshold, truth)
                charged, se_free = set_cost(region, views), set_cost(region, views, se_free=True)
                base = {
                    "held_out_specimen": held_out,
                    "specimen": region["specimen"],
                    "roi": roi,
                    "policy": name,
                    "reference_fraction": reference,
                    "accepted": True,
                    "cost_proxy": charged,
                    "requested": ";".join(views),
                }
                rows.append({**base, "prediction_fraction": f.fraction, "error_pp": error, "iou": region_iou})
                diag_rows.append({**base, "prediction_fraction": fmean, "error_pp": diag_error, "iou": None})
                rec = {
                    "seed": seed,
                    "fold": fold,
                    "specimen": region["specimen"],
                    "roi": roi,
                    "view_set_index": k,
                    "view_set": name,
                    "n_views": len(views),
                    "threshold": threshold,
                    "mode": f.mode,
                    "predicted_fraction": f.fraction,
                    "reference_fraction": reference,
                    "error_pp": error,
                    "signed_error_pp": (f.fraction - reference) * 100,
                    "iou": region_iou,
                    "diagnostic_fraction_mean": fmean,
                    "diagnostic_error_pp": diag_error,
                    "diagnostic_signed_error_pp": (fmean - reference) * 100,
                    "cost_charged": charged,
                    "cost_se_free": se_free,
                    "cost_charged_low_units": charged / low_cost,
                    "cost_se_free_low_units": se_free / low_cost,
                }
                for v in VIEW_SETS[-1]:
                    rec[f"fraction_{v}"] = f.per_view_fractions.get(v)
                for v in ADDED_VIEWS:
                    s = f.shifts.get(v)
                    for key in ("dy", "dx", "peak", "ok", "reason"):
                        rec[f"{v}_{key}"] = None if s is None else getattr(s, key)
                records.append(rec)
    return rows, diag_rows, records, provenance


def error_stats(recs: list[dict], err: str, signed: str) -> dict:
    worst = max(recs, key=lambda r: r[err])
    return {
        "mean_signed_error_pp": macro_mean(recs, signed),
        "regions_within_5pp": int(sum(r[err] <= TOLERANCE_PP for r in recs)),
        "regions_within_2pp": int(sum(r[err] <= TIGHT_PP for r in recs)),
        "max_region_error_pp": worst[err],
        "max_region_error_roi": worst["roi"],
    }


def view_set_summary(views, main: dict, diag: dict, with_map: dict | None, recs: list[dict]) -> dict:
    """One view set of one seed. main / diag / with_map: the starter's summarize() of the
    preregistered rows, the diagnostic rows, and the rows that have a fused map."""
    iou_by_specimen = {x["specimen"]: x for x in (with_map or {}).get("per_specimen", [])}
    per_specimen = []
    for entry in main["per_specimen"]:
        group = [r for r in recs if r["specimen"] == entry["specimen"]]
        m = iou_by_specimen.get(entry["specimen"])
        per_specimen.append({
            "specimen": entry["specimen"],
            "n_rois": entry["n_rois"],
            "mae_pp": entry["mae_pp"],
            **error_stats(group, "error_pp", "signed_error_pp"),
            "n_pixel": sum(r["mode"] == "pixel" for r in group),
            "n_fraction_mean": sum(r["mode"] == "fraction_mean" for r in group),
            "iou": None if m is None else m["iou"],
            "n_rois_with_fused_map": 0 if m is None else m["n_rois"],
        })
    return {
        "view_set": set_name(views),
        "views": list(views),
        "n_regions": len(recs),
        "coverage": main["coverage"],
        "macro_mae_pp": main["mae_pp"],
        "per_specimen_mae_pp": {x["specimen"]: x["mae_pp"] for x in main["per_specimen"]},
        **error_stats(recs, "error_pp", "signed_error_pp"),
        "n_pixel": sum(r["mode"] == "pixel" for r in recs),
        "n_fraction_mean": sum(r["mode"] == "fraction_mean" for r in recs),
        "n_single": sum(r["mode"] == "single" for r in recs),
        "macro_iou": None if with_map is None else with_map["iou"],
        "n_regions_with_fused_map": sum(r["iou"] is not None for r in recs),
        "cost_charged": main["cost_proxy"],
        "cost_se_free": macro_mean(recs, "cost_se_free"),
        "cost_charged_low_units": macro_mean(recs, "cost_charged_low_units"),
        "cost_se_free_low_units": macro_mean(recs, "cost_se_free_low_units"),
        "per_specimen": per_specimen,
        "starter_summarize": main,
        "diagnostic_fraction_mean": {
            "note": "diagnostic, not the preregistered estimate: mean of the per-view fractions "
                    "for every region, whether or not the alignment passed",
            "macro_mae_pp": diag["mae_pp"],
            "per_specimen_mae_pp": {x["specimen"]: x["mae_pp"] for x in diag["per_specimen"]},
            **error_stats(recs, "diagnostic_error_pp", "diagnostic_signed_error_pp"),
            "starter_summarize": diag,
        },
    }


def h2_numbers(per_seed: dict, evaluated: list) -> dict:
    """Numbers for H2 only (no verdict): gain of adding se_low (set 2) and bse_high (set 3)
    over bse_low alone (set 1), extra cost in low-view units, gain per extra unit charged."""
    s1, s2, s3 = (set_name(VIEW_SETS[i]) for i in range(3))
    out = {}
    for seed in evaluated:
        p = per_seed[str(seed)]
        entry = {}
        for view, name in (("se_low", s2), ("bse_high", s3)):
            gain = p[s1]["macro_mae_pp"] - p[name]["macro_mae_pp"]
            extra = {conv: p[name][f"cost_{conv}_low_units"] - p[s1][f"cost_{conv}_low_units"]
                     for conv in ("charged", "se_free")}
            entry[f"gain_{view}_pp"] = gain
            entry[f"extra_cost_{view}_low_units"] = extra
            entry[f"gain_per_extra_low_unit_charged_{view}"] = (
                None if extra["charged"] == 0 else gain / extra["charged"])
        out[str(seed)] = entry
    set1 = [per_seed[str(s)][s1]["macro_mae_pp"] for s in evaluated]
    return {
        "note": "numbers only; no pass/fail verdict for H2 is computed here",
        "definitions": {
            "gain_se_low_pp": f"macro MAE({s1}) - macro MAE({s2})",
            "gain_bse_high_pp": f"macro MAE({s1}) - macro MAE({s3})",
            "extra_cost_*_low_units": "cost of the set minus cost of bse_low alone, in low-view "
                                      "units, charged and SE free",
            "gain_per_extra_low_unit_charged_*": "gain / extra charged cost (null if that is zero)",
        },
        "per_seed": out,
        "set1_macro_mae_pp_by_seed": dict(zip(map(str, evaluated), set1)),
        "set1_macro_mae_range_over_seeds_pp": max(set1) - min(set1) if len(set1) > 1 else None,
    }


def format_table2(summary: dict) -> str:
    specimens = summary["specimens"]
    seed = summary["primary_seed"]
    n = summary["n_regions"]
    per = summary["per_seed"][str(seed)]
    head = (["View set", "Macro MAE (pp)"] + [f"MAE {s} (pp)" for s in specimens]
            + ["Mean signed error (pp)", "Regions within 5 pp", "Pixel-fused regions", "Macro IoU",
               "Cost charged", "Cost with SE free"])
    lines = ["# Table 2 (E2): multi-view fusion, leave one specimen out", ""]
    if summary["synthetic_demo"]:
        lines += ["**SYNTHETIC DATA: software check, not evidence.**", ""]
    lines += [f"Outer models, seed {seed}; forced answer, all {n} regions.", ""]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k, views in enumerate(VIEW_SETS, 1):
        v = per[set_name(views)]
        pixel = "n/a (one view)" if len(views) == 1 else f"{v['n_pixel']}/{v['n_regions']}"
        miou = "n/a" if v["macro_iou"] is None else f"{v['macro_iou']:.3f} ({v['n_regions_with_fused_map']}/{n})"
        lines.append("| " + " | ".join(
            [f"{k}. {set_name(views)}", _f(v["macro_mae_pp"])]
            + [_f(v["per_specimen_mae_pp"][s]) for s in specimens]
            + [f"{v['mean_signed_error_pp']:+.2f}", f"{v['regions_within_5pp']}/{v['n_regions']}", pixel, miou,
               f"{v['cost_charged_low_units']:.2f} ({v['cost_charged']:,.0f})",
               f"{v['cost_se_free_low_units']:.2f} ({v['cost_se_free']:,.0f})"]) + " |")
    lines.append("")
    if summary["over_seeds"]:
        parts = [f"{k}. {name} {o['mean']:.2f} ({o['min']:.2f}-{o['max']:.2f})"
                 for k, (name, o) in enumerate(summary["over_seeds"].items(), 1)]
        lines.append(f"Macro MAE (pp) over seeds {summary['seeds_evaluated']}, mean (min-max): "
                     + "; ".join(parts) + ".")
    else:
        lines.append(f"Macro MAE over seeds: only seed {seed} was evaluated.")
    lines += [
        "",
        f"Diagnostic, not the preregistered estimate: mean of the per-view fractions for every "
        f"region, whether or not the alignment passed (seed {seed}).",
        "",
        "| View set | Fraction-mean MAE (pp) |",
        "|---|---|",
    ]
    for k, views in enumerate(VIEW_SETS, 1):
        lines.append(f"| {k}. {set_name(views)} | "
                     f"{_f(per[set_name(views)]['diagnostic_fraction_mean']['macro_mae_pp'])} |")
    t = SETTINGS["threshold"]
    lines += [
        "",
        f"Forced answer: all {n} regions answered (coverage 1). MAE, IoU, signed error and cost are "
        "means over the regions of a specimen, then over specimens (the starter's summarize()). "
        "Within 5 pp means error <= 5 pp; signed error = predicted - reference.",
        f"Fusion (PREREGISTRATION.md section 5): each added view's probability map is aligned to the "
        f"bse_low map by the integer shift with the highest normalised cross-correlation within "
        f"+-{fuse.MAX_SHIFT} px, and if every pair's peak is at least {fuse.MIN_PEAK} and not on the "
        f"edge of the search window the aligned maps are averaged per pixel (border pixels not "
        f"covered by a shifted view use the mean of the views that do cover them) and the fraction "
        f"is the share of fused pixels with p > {t}. If any pair fails that test, the estimate is "
        f"the mean of the per-view fractions and no fused map is produced (no IoU for that region).",
        "No signed-bias correction is applied.",
        LABEL_SENTENCE,
        IOU_SENTENCE,
        "Macro IoU uses only the regions that have a fused map (pixel-fused, or the single view for "
        "set 1); their number is in parentheses.",
        f"Cost: low-view units = the set's cost divided by the same region's bse_low cost, averaged "
        f"as above; in parentheses the raw cost in {COST_UNITS}. Charged: every view "
        "pays its own charge, as Replay charges. SE free: se_low costs nothing when bse_low is in "
        "the set and se_high nothing when bse_high is in the set (as if recorded in the same scan).",
        prereg_footer(summary),
    ]
    return "\n".join(lines) + "\n"


def format_e2_console(summary: dict) -> str:
    out = []
    if summary["synthetic_demo"]:
        out.append("SYNTHETIC DATA: software check, not evidence")
    out.append(f"=== E2: multi-view fusion, outer models, all {summary['n_regions']} regions answered ===")
    out.append(f"{'seed':>4s}  {'view set':40s} {'MAE pp':>7s} {'pixel':>5s} {'fmean':>5s} "
               f"{'single':>6s} {'diag MAE':>8s}")
    for seed in summary["seeds_evaluated"]:
        for views in VIEW_SETS:
            v = summary["per_seed"][str(seed)][set_name(views)]
            out.append(f"{seed:>4d}  {set_name(views):40s} {v['macro_mae_pp']:7.2f} {v['n_pixel']:5d} "
                       f"{v['n_fraction_mean']:5d} {v['n_single']:6d} "
                       f"{v['diagnostic_fraction_mean']['macro_mae_pp']:8.2f}")
    h2 = summary["h2"]
    out.append("H2 numbers (no verdict): gain = MAE(bse_low) - MAE(set); extra cost in low-view units")
    for seed, e in h2["per_seed"].items():
        for view in ("se_low", "bse_high"):
            x = e[f"extra_cost_{view}_low_units"]
            per_unit = e[f"gain_per_extra_low_unit_charged_{view}"]
            out.append(f"    seed {seed} +{view:8s} gain {e[f'gain_{view}_pp']:+.3f} pp; extra charged "
                       f"{x['charged']:.3f}, SE free {x['se_free']:.3f}; gain per unit charged "
                       + ("n/a" if per_unit is None else f"{per_unit:+.4f} pp"))
    r = h2["set1_macro_mae_range_over_seeds_pp"]
    out.append("    range over seeds of bse_low macro MAE: " + ("n/a (one seed)" if r is None else f"{r:.3f} pp"))
    return "\n".join(out)


def run_e2(data, cache_root, seeds, out, allow_missing_seeds=False, prereg=PREREG_PATH) -> dict:
    run = start_run(data, cache_root, seeds, allow_missing_seeds, prereg)
    folds, evaluated = run.folds, run.evaluated
    labels = held_out_labels(run.dataset, folds)

    per_seed, provenance, all_records = {}, {}, []
    for seed in evaluated:
        rows, diag_rows, records, provenance[str(seed)] = evaluate_seed_e2(
            folds, cache_root, seed, labels, run.index_sha)
        main = summarize(rows, TOLERANCE_PP)
        diag = summarize(diag_rows, TOLERANCE_PP)
        with_map = summarize([r for r in rows if r["iou"] is not None], TOLERANCE_PP)
        assert sorted(main) == sorted(set_name(v) for v in VIEW_SETS)
        per_seed[str(seed)] = {
            set_name(v): view_set_summary(v, main[set_name(v)], diag[set_name(v)], with_map.get(set_name(v)),
                                          [r for r in records if r["view_set"] == set_name(v)])
            for v in VIEW_SETS
        }
        all_records += records

    over_seeds, over_seeds_diag = {}, {}
    if len(evaluated) > 1:
        for v in VIEW_SETS:
            name = set_name(v)
            over_seeds[name] = seed_spread([per_seed[str(s)][name]["macro_mae_pp"] for s in evaluated], evaluated)
            over_seeds_diag[name] = seed_spread(
                [per_seed[str(s)][name]["diagnostic_fraction_mean"]["macro_mae_pp"] for s in evaluated], evaluated)

    summary = {
        "experiment": "E2",
        "description": "Preregistered multi-view fusion (PREREGISTRATION.md section 5) over fixed "
                       "view sets, outer models, forced answer, aggregated by the starter's summarize()",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "run_time": run.run_time,
        "data": str(data),
        "data_index_sha256": run.index_sha,
        "cache_root": str(cache_root),
        "threshold": SETTINGS["threshold"],
        "tolerance_pp": TOLERANCE_PP,
        "reference_view": fuse.REFERENCE,
        "max_shift_px": fuse.MAX_SHIFT,
        "min_peak": fuse.MIN_PEAK,
        "view_sets": [list(v) for v in VIEW_SETS],
        "specimens": run.specimens,
        "n_regions": sum(len(test) for _, _, _, test in folds),
        "seeds_requested": run.seeds,
        "seeds_evaluated": evaluated,
        "seeds_skipped_all_files_absent": run.skipped,
        "primary_seed": 0 if 0 in evaluated else evaluated[0],
        "fusion_rule": "each added view's map is aligned to bse_low by the integer shift at the peak of "
                       "the zero-mean NCC within +-max_shift px; if every pair's peak is finite, >= "
                       "min_peak and not on the edge of the window, the fused map is the per-pixel mean "
                       "over the views covering the pixel (the reference covers all) and fraction = "
                       "mean(fused > threshold) (mode pixel); otherwise fraction = mean of the per-view "
                       "fractions and no fused map (mode fraction_mean); one view: mode single",
        "diagnostic_note": "diagnostic_fraction_mean = mean of the per-view fractions for every region "
                           "regardless of alignment; not the preregistered estimate",
        "bias_correction": "none (no signed-bias correction is applied)",
        "label_note": LABEL_SENTENCE,
        "cost_units": COST_UNITS,
        "cost_note": "cost_charged = sum of the views' Replay charges; cost_se_free = the same, but "
                     "se_low is free when bse_low is in the set and se_high when bse_high is; "
                     "*_low_units = cost / the region's bse_low cost, then averaged like the rest",
        "aggregation": "starter summarize(): mean over regions within a specimen, then over "
                       "specimens; mean signed error and costs use the same weighting; macro IoU is "
                       "summarize() over the regions that have a fused map only",
        "within_rule": "error_pp <= 5 (and <= 2)",
        "iou_note": IOU_SENTENCE,
        "cache_checks": "as E1: per fold and seed: meta.json fold/seed, predict_rois = held-out "
                        "regions, training_rois = the fold's training regions (disjoint from held-out), "
                        "data_index_sha256 = --data index.json, each map's fraction = meta.json's",
        "cache_provenance": provenance,
        "code_sha256": code_sha256(),
        "per_seed": per_seed,
        "over_seeds": over_seeds,
        "over_seeds_diagnostic_fraction_mean": over_seeds_diag,
        "h2": h2_numbers(per_seed, evaluated),
    }

    out = write_outputs(out, E2_CSV_FIELDS, all_records, summary, "table2.md", format_table2(summary))
    if run.skipped:
        print(f"skipped seeds with no cache at all: {run.skipped}")
    print(format_e2_console(summary))
    print(f"wrote {out / 'roi_results.csv'}, {out / 'summary.json'}, {out / 'table2.md'}")
    return summary


# --------------------------------------------------------------------- E3

STARTER_METHOD = "fitted"  # the starter benchmark's default --method, which builds its quality_gate
E3_MODELS = ("chosen", "disagree_frac", "starter", "m0")
E3_MODEL_LABELS = {"chosen": "chosen", "disagree_frac": "disagree_frac alone",
                   "starter": "starter features (3)", "m0": "M0"}
PHASES = ("fit", "apply", "score")
N_CALIBRATION = 8  # calibration regions per fold: 2 training specimens x 4 regions
FUSION_MODES = ("single", "pixel", "fraction_mean")
MODE_RARE_BELOW = 2  # mode_rare: the mode occurs in fewer than 2 of the fold's calibration rows
PRE_SCORE_FILES = ("calibration.csv", "risk_models.json", "heldout_predictions.csv")
SPECIMEN_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # fixed order, sorted specimens
SPECIMEN_MARKERS = ("o", "s", "^", "D", "v")


def pred_key(model: str) -> str:
    return f"predicted_error_{model}_pp"


def accept_key(model: str) -> str:
    return f"accept_{model}"


E3_CAL_FIELDS = (
    "fold", "held_out_specimen", "state_index", "state", "calibration_specimen", "roi", "inner_model",
    "estimate", "mode", "reference_fraction", "error_pp", "signed_error_pp",
    *rel.FEATURES, *rel.STARTER_FEATURES, "starter_threshold_model",
)
E3_PREDICTION_FIELDS = (  # heldout_predictions.csv: written before any held-out label is read
    "seed", "fold", "held_out_specimen", "state_index", "state", "roi", "estimate", "mode", "mode_rare",
    *rel.FEATURES, *rel.STARTER_FEATURES, "chosen_model",
    *(k for m in E3_MODELS for k in (pred_key(m), accept_key(m))),
    *(f"extrapolated_{f}" for f in rel.FEATURES),
)
E3_TRUTH_FIELDS = ("reference_fraction", "error_pp", "signed_error_pp", "within_tolerance",
                   *(f"correct_{m}" for m in E3_MODELS))
E3_HELDOUT_FIELDS = (*E3_PREDICTION_FIELDS, *E3_TRUTH_FIELDS)  # heldout.csv: scored
SPEARMAN_NOTE = (
    "Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and "
    "actual error among a fold's regions) is the ranking number, since each fold has its own risk model. "
    "The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not "
    "a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold "
    "mean is n/a if any fold's value is undefined.")
CALIBRATION_NOTE = (
    "Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted "
    "regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted "
    "by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S.")
MISMATCH_NOTE = (
    "Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so "
    "calibration errors are probably larger than held-out errors and limits fitted on them are cautious.")
STARTER_NOTE = (
    f"Starter features are a comparison only and never selectable: the three ThresholdModel('{STARTER_METHOD}') "
    "features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's "
    "QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration "
    "region, on both training specimens for a held-out region).")
RIDGE_NOTE = (
    "Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised "
    "features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 "
    "on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted "
    f"error = max(0, x . coef) in pp. Accept if the predicted error is at most {TOLERANCE_PP:g} pp.")
SELECTION_NOTE = (
    "Per fold and state, from its calibration regions only: candidates are every existing selectable "
    "feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre "
    "and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to "
    "fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs "
    "lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration "
    "error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is "
    "refitted on all calibration regions.")
FRACTION_MEAN_NOTE = (
    "Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode "
    "pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused "
    "map) each is the mean of that feature over the state's own unshifted per-view maps.")


def seed_note(inner_seed: int) -> str:
    return f"spread over outer seeds, risk models fitted on inner seed {inner_seed}"


def state_views(states) -> list[str]:
    """Every view used by the states, in order of first appearance."""
    return list(dict.fromkeys(v for s in states for v in s))


class E3Access:
    """The only way e3 reads labels, images and cached maps for one outer fold; it holds the
    Dataset privately. Phases run forward only: fit (calibration tables, selection, every
    fitted model), apply (held-out features and predicted errors), score (held-out labels).
    Every read is checked and logged:
      label   fit: the two training specimens only; score: the held-out specimen only;
              apply: none, so nothing can be fitted once the apply phase has started
      image   fit: the training specimens only; apply: the held-out specimen only
      inner   fit only: inner_X with X a training specimen, regions of the other training
              specimen only (never inner_<held-out>, never a held-out region)
      outer   apply only: this fold's outer maps of the held-out regions
    Anything else raises LeakageError."""

    def __init__(self, dataset, fold, held_out, train, test, cache_root, inner_seed,
                 inner_meta: dict, outer_meta: dict, threshold: float):
        self._dataset, self.fold, self.held_out = dataset, fold, held_out
        self.train, self.test = list(train), list(test)
        self.train_specimens = sorted({r["specimen"] for r in train})
        self.cache_root, self.inner_seed, self.threshold = cache_root, inner_seed, threshold
        self._region = {r["roi"]: r for r in dataset.regions}
        self._inner_meta, self._outer_meta = inner_meta, outer_meta  # fold -> meta; seed -> meta
        self.phase = PHASES[0]
        self.log: list[tuple] = []  # (phase, kind, roi, detail)

    def advance(self, phase: str) -> None:
        if PHASES.index(phase) != PHASES.index(self.phase) + 1:
            raise ValueError(f"{self.fold}: cannot go from phase {self.phase} to {phase}")
        self.phase = phase

    def require(self, phase: str) -> None:
        self._check(self.phase == phase, f"this step belongs to the {phase} phase")

    def _specimen(self, roi):
        return self._region[roi]["specimen"] if roi in self._region else None

    def _check(self, ok: bool, what: str) -> None:
        if not ok:
            raise LeakageError(f"refused in {self.fold}, {self.phase} phase: {what}")

    def label(self, roi: str) -> np.ndarray:
        s = self._specimen(roi)
        self._check((self.phase == "fit" and s in self.train_specimens)
                    or (self.phase == "score" and s == self.held_out), f"label of {roi} (specimen {s})")
        self.log.append((self.phase, "label", roi, ""))
        return self._dataset.label(roi)

    def image(self, roi: str, view: str) -> np.ndarray:
        s = self._specimen(roi)
        self._check((self.phase == "fit" and s in self.train_specimens)
                    or (self.phase == "apply" and s == self.held_out), f"image {roi}__{view} (specimen {s})")
        self.log.append((self.phase, "image", roi, view))
        return self._dataset.image(roi, view)

    def inner(self, model_specimen: str, roi: str, view: str):
        """(map, meta entry) of a region predicted by inner_<model_specimen>."""
        s = self._specimen(roi)
        self._check(self.phase == "fit" and model_specimen in self.train_specimens
                    and s in self.train_specimens and s != model_specimen,
                    f"inner_{model_specimen} map of {roi} (specimen {s})")
        fold = f"inner_{model_specimen}"
        self.log.append((self.phase, "inner", roi, f"{fold}:{view}"))
        return self._load(cache_dir(self.cache_root, fold, self.inner_seed), self._inner_meta[fold], roi, view)

    def outer(self, seed: int, roi: str, view: str):
        """(map, meta entry) of a held-out region predicted by this fold's outer model."""
        s = self._specimen(roi)
        self._check(self.phase == "apply" and s == self.held_out, f"{self.fold} seed {seed} map of {roi} (specimen {s})")
        self.log.append((self.phase, "outer", roi, f"seed{seed}:{view}"))
        return self._load(cache_dir(self.cache_root, self.fold, seed), self._outer_meta[seed], roi, view)

    def _load(self, d: Path, meta: dict, roi: str, view: str):
        entries = meta.get("entries", {})
        prob, _ = load_checked_map(d, self._region[roi], view, entries, self.threshold)
        return prob, entries[f"{roi}__{view}"]


def check_e3_entries(meta: dict, d: Path, rois, views) -> None:
    entries = meta.get("entries", {})
    for roi in rois:
        for view in views:
            members = entries.get(f"{roi}__{view}", {}).get("member_fraction_p50")
            if not (isinstance(members, list) and len(members) == rel.N_TTA
                    and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in members)):
                raise SystemExit(f"{d / 'meta.json'}: {roi}__{view} lacks {rel.N_TTA} member_fraction_p50 "
                                 "values in [0, 1]")


def e3_caches(run: RunInputs, cache_root, inner_seed: int, views) -> tuple[dict, dict]:
    """Every cache E3 reads, checked before anything is computed: the inner caches (complete,
    meta.json as E1 checks it, with the inner fold's training and predicted regions) and the
    outer meta.json of every evaluated seed (outer completeness is checked by start_run)."""
    specs = [resolve_fold(run.dataset, f"inner_{s}") for s in run.specimens]
    errors = []
    for spec in specs:
        d = cache_dir(cache_root, spec.fold, inner_seed)
        files = [d / "meta.json"] + [d / f"{roi}__{v}.npy" for roi in spec.predict_rois for v in VIEWS]
        missing = [f for f in files if not f.exists()]
        if missing:
            errors.append(f"{spec.fold} seed {inner_seed}: {len(missing)} of {len(files)} cache files missing:\n"
                          + "\n".join(f"      {f}" for f in missing))
    if errors:
        raise SystemExit("incomplete cache, nothing evaluated:\n  " + "\n  ".join(errors))
    inner = {}
    for spec in specs:
        d = cache_dir(cache_root, spec.fold, inner_seed)
        inner[spec.fold] = check_meta(d / "meta.json", spec.fold, inner_seed, spec.train_regions,
                                      spec.predict_regions, run.index_sha)
        check_e3_entries(inner[spec.fold], d, spec.predict_rois, views)
    outer = {}
    for fold, _, train, test in run.folds:
        outer[fold] = {}
        for seed in run.evaluated:
            d = cache_dir(cache_root, fold, seed)
            outer[fold][seed] = check_meta(d / "meta.json", fold, seed, train, test, run.index_sha)
            check_e3_entries(outer[fold][seed], d, [r["roi"] for r in test], views)
    return inner, outer


def checked_reference(access: E3Access, region: dict) -> float:
    truth = access.label(region["roi"])
    shape = tuple(region["crop_yxhw"][-2:])
    if truth.shape != shape:
        raise SystemExit(f"label of {region['roi']}: shape {truth.shape} != crop {shape}")
    return float(truth.mean())


def starter_features(model: ThresholdModel, access: E3Access, roi: str) -> dict:
    features = model.predict(access.image(roi, "bse_low"), "bse_low").features
    return dict(zip(rel.STARTER_FEATURES, map(float, features)))


def e3_calibration(access: E3Access, states, threshold: float) -> list[dict]:
    """Step 1, one fold: every calibration region (a region of one training specimen
    predicted by the inner model of the other) at every state: estimate, error, features,
    and the starter's features (threshold model fitted on the other training specimen)."""
    access.require("fit")
    if len(access.train_specimens) != 2:
        raise SystemExit(f"{access.fold}: E3 needs exactly two training specimens, got {access.train_specimens}")
    views = state_views(states)
    rows = []
    for specimen in access.train_specimens:  # sorted, as QualityGate.fit
        other = next(s for s in access.train_specimens if s != specimen)
        threshold_model = ThresholdModel(STARTER_METHOD).fit(
            [r for r in access.train if r["specimen"] == other], access.image, access.label)
        for region in (r for r in access.train if r["specimen"] == specimen):
            roi = region["roi"]
            starter = starter_features(threshold_model, access, roi)
            reference = checked_reference(access, region)
            loaded = {v: access.inner(other, roi, v) for v in views}
            maps = {v: m for v, (m, _) in loaded.items()}
            entries = {v: e for v, (_, e) in loaded.items()}
            for k, state in enumerate(states, 1):
                est = rel.state_features(maps, entries, state, threshold)
                rows.append({
                    "fold": access.fold,
                    "held_out_specimen": access.held_out,
                    "state_index": k,
                    "state": rel.state_name(state),
                    "calibration_specimen": specimen,
                    "roi": roi,
                    "inner_model": f"inner_{other}",
                    "estimate": est.fraction,
                    "mode": est.mode,
                    "reference_fraction": reference,
                    "error_pp": abs(est.fraction - reference) * 100,
                    "signed_error_pp": (est.fraction - reference) * 100,
                    **{f: est.features.get(f) for f in rel.FEATURES},
                    **starter,
                    "starter_threshold_model": f"ThresholdModel('{STARTER_METHOD}') fitted on {other}",
                })
    return sorted(rows, key=lambda r: r["state_index"])  # stable: regions keep their order


def e3_heldout_threshold_model(access: E3Access) -> ThresholdModel:
    """Step 2, one fold: the starter's threshold model for the held-out regions' starter
    features, fitted on both training specimens (as QualityGate does for held-out regions).
    Fitted in the fit phase like every other model; the apply phase only predicts with it."""
    access.require("fit")
    return ThresholdModel(STARTER_METHOD).fit(access.train, access.image, access.label)


def check_calibration_rows(rows: list[dict]) -> None:
    """Exactly N_CALIBRATION distinct regions of one fold and state, all from the fold's two
    training specimens, each predicted by the inner model of the other training specimen."""
    groups = {(r["fold"], r["held_out_specimen"], r["state"]) for r in rows}
    rois = {r["roi"] for r in rows}
    if len(groups) != 1 or len(rows) != N_CALIBRATION or len(rois) != N_CALIBRATION:
        raise ValueError(f"calibration rows: need {N_CALIBRATION} distinct regions of one fold and state, "
                         f"got {len(rows)} rows, {len(rois)} distinct regions, groups {sorted(groups)}")
    held_out = rows[0]["held_out_specimen"]
    specimens = {r["calibration_specimen"] for r in rows}
    bad = [r["roi"] for r in rows if r["calibration_specimen"] == held_out
           or r["inner_model"] not in {f"inner_{s}" for s in specimens - {r["calibration_specimen"]}}]
    if len(specimens) != 2 or held_out in specimens or bad:
        raise LeakageError(f"calibration rows of {rows[0]['fold']}: specimens {sorted(specimens)} (held out "
                           f"{held_out}); rows not from the other training specimen's inner model: {bad}")


def e3_fit(rows: list[dict]) -> dict:
    """Step 2, one fold and state, from its calibration rows only: the selection and the
    comparison models (disagree_frac alone, the starter's three features, M0)."""
    check_calibration_rows(rows)
    y = np.array([r["error_pp"] for r in rows], dtype=float)
    available = [f for f in rel.FEATURES if rows[0][f] is not None]
    table = {f: np.array([r[f] for r in rows], dtype=float) for f in available}
    starter = {f: np.array([r[f] for r in rows], dtype=float) for f in rel.STARTER_FEATURES}
    sel = rel.select_model(table, y)
    starter_errors = rel.loo_errors(starter, y, rel.STARTER_FEATURES)
    models = {"chosen": sel.model, "m0": rel.fit_model(table, y, ()),
              "starter": rel.fit_model(starter, y, rel.STARTER_FEATURES)}
    loo = {"chosen": sel.scores[sel.model.features], "m0": sel.scores[()],
           "starter": float(np.mean(starter_errors))}
    if rel.FALLBACK_FEATURE in available:
        models["disagree_frac"] = rel.fit_model(table, y, (rel.FALLBACK_FEATURE,))
        loo["disagree_frac"] = sel.scores[(rel.FALLBACK_FEATURE,)]
    return {"selection": sel, "models": models, "loo": loo, "starter_loo_errors": starter_errors,
            "available": available, "ranges": rel.calibration_range(table),
            "rois": [r["roi"] for r in rows], "errors": y, "mode_counts": mode_counts(rows),
            "n_selectable": len(rel.candidates(available)) + (sel.fallback == ())}


def mode_counts(rows) -> dict:
    return {m: sum(r["mode"] == m for r in rows) for m in FUSION_MODES}


def e3_state_doc(state, fit: dict) -> dict:
    sel, models = fit["selection"], fit["models"]

    def scored(key, errors):
        return {"loo_score_pp": float(np.mean(errors)), "loo_abs_errors_pp": [float(e) for e in errors],
                "model": models[key].to_dict()}

    return {
        "state": list(state),
        "has_disagreement": rel.has_disagreement(state),
        "available_features": fit["available"],
        "calibration_rois": fit["rois"],
        "calibration_error_pp": [float(e) for e in fit["errors"]],
        "calibration_range": {f: list(r) for f, r in fit["ranges"].items()},
        "fallback": rel.model_name(sel.fallback),
        "chosen": {
            "model": sel.model.to_dict(),
            "loo_score_pp": fit["loo"]["chosen"],
            "fallback_used": sel.fallback_used,
            "reason": sel.reason,
            "best_candidate": None if sel.best is None else rel.model_name(sel.best),
            "best_candidate_loo_score_pp": None if sel.best is None else sel.scores[sel.best],
        },
        "candidates": [{"features": list(c), "loo_score_pp": sel.scores[c],
                        "loo_abs_errors_pp": [float(e) for e in sel.loo_errors[c]]}
                       for c in rel.candidates(fit["available"])],
        "m0": scored("m0", sel.loo_errors[()]),
        "disagree_frac_alone": (scored("disagree_frac", sel.loo_errors[(rel.FALLBACK_FEATURE,)])
                                if "disagree_frac" in models else None),
        "starter": {"features": list(rel.STARTER_FEATURES), **scored("starter", fit["starter_loo_errors"])},
    }


def e3_risk_models_doc(run: RunInputs, inner_seed: int, inner_meta: dict, states, access: dict,
                       fits: dict) -> dict:
    """risk_models.json: built from the calibration fits only (no time stamp, so it depends on
    nothing but the inputs it was fitted on)."""
    folds = {}
    for fold, a in access.items():
        other = {s: next(x for x in a.train_specimens if x != s) for s in a.train_specimens}
        folds[fold] = {
            "held_out_specimen": a.held_out,
            "training_specimens": a.train_specimens,
            "calibration_regions": [{"roi": r["roi"], "specimen": r["specimen"],
                                     "inner_model": f"inner_{other[r['specimen']]}"} for r in a.train],
            "states": {rel.state_name(s): e3_state_doc(s, fits[fold][rel.state_name(s)]) for s in states},
        }
    return {
        "experiment": "E3",
        "description": "Risk models selected and fitted per outer fold and state on the fold's cross-fitted "
                       "calibration regions only; written before any held-out map or label is read",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "data_index_sha256": run.index_sha,
        "inner_seed": inner_seed,
        "inner_cache_provenance": {fold: cache_provenance(m) for fold, m in inner_meta.items()},
        "threshold": SETTINGS["threshold"],
        "tolerance_pp": TOLERANCE_PP,
        "states": [list(s) for s in states],
        "features": list(rel.FEATURES),
        "starter_features": list(rel.STARTER_FEATURES),
        "starter_method": STARTER_METHOD,
        "calibration_set": CALIBRATION_NOTE,
        "ridge": RIDGE_NOTE,
        "selection": SELECTION_NOTE,
        "tie_eps": rel.TIE_EPS,
        "map_features_note": FRACTION_MEAN_NOTE,
        "folds": folds,
    }


def e3_heldout(access: E3Access, seeds, states, fits: dict, threshold: float) -> list[dict]:
    """Step 3, one fold: features and predicted errors of the held-out regions from the
    fold's outer maps, every seed and state, with the frozen models (the starter's threshold
    model included, fitted in step 2: fits[...]["heldout_threshold_model"]). No label is read."""
    access.require("apply")
    views = state_views(states)
    threshold_model = fits[rel.state_name(states[0])]["heldout_threshold_model"]
    starter = {r["roi"]: starter_features(threshold_model, access, r["roi"]) for r in access.test}
    rows = []
    for seed in seeds:
        for region in access.test:
            roi = region["roi"]
            loaded = {v: access.outer(seed, roi, v) for v in views}
            maps = {v: m for v, (m, _) in loaded.items()}
            entries = {v: e for v, (_, e) in loaded.items()}
            for k, state in enumerate(states, 1):
                est = rel.state_features(maps, entries, state, threshold)
                fit = fits[rel.state_name(state)]
                values = {**est.features, **starter[roi]}
                row = {
                    "seed": seed,
                    "fold": access.fold,
                    "held_out_specimen": access.held_out,
                    "state_index": k,
                    "state": rel.state_name(state),
                    "roi": roi,
                    "estimate": est.fraction,
                    "mode": est.mode,
                    "mode_rare": fit["mode_counts"].get(est.mode, 0) < MODE_RARE_BELOW,
                    **{f: est.features.get(f) for f in rel.FEATURES},
                    **starter[roi],
                    "chosen_model": fit["models"]["chosen"].name,
                }
                for m in E3_MODELS:
                    model = fit["models"].get(m)
                    predicted = None if model is None else model.predict(values)
                    row[pred_key(m)] = predicted
                    row[accept_key(m)] = None if predicted is None else rel.accepted(predicted, TOLERANCE_PP)
                flags = rel.extrapolated(fit["models"]["chosen"], est.features, fit["ranges"])
                for f in rel.FEATURES:
                    row[f"extrapolated_{f}"] = flags.get(f)
                rows.append(row)
    return rows


def e3_score(access: E3Access, rows: list[dict]) -> None:
    """Step 4, one fold: the held-out labels, opened only now, fill the truth columns."""
    access.require("score")
    reference = {r["roi"]: checked_reference(access, r) for r in access.test}
    for row in rows:
        ref = reference[row["roi"]]
        row["reference_fraction"] = ref
        row["error_pp"] = abs(row["estimate"] - ref) * 100
        row["signed_error_pp"] = (row["estimate"] - ref) * 100
        row["within_tolerance"] = row["error_pp"] <= TOLERANCE_PP
        for m in E3_MODELS:
            accepted = row[accept_key(m)]
            row[f"correct_{m}"] = None if accepted is None else accepted == row["within_tolerance"]


def e3_numbers(rows: list[dict], model: str, folds) -> dict | None:
    """Held-out numbers of one model over the given rows (one seed and state); None if the
    model does not exist at the state."""
    if rows[0][pred_key(model)] is None:
        return None
    pred = np.array([r[pred_key(model)] for r in rows], dtype=float)
    actual = np.array([r["error_pp"] for r in rows], dtype=float)
    accept = np.array([r[accept_key(model)] for r in rows], dtype=bool)
    within = np.array([r["within_tolerance"] for r in rows], dtype=bool)
    fold_of = np.array([r["fold"] for r in rows])
    within_fold = {f: rel.spearman(pred[fold_of == f], actual[fold_of == f]) for f in folds}
    values = list(within_fold.values())
    # the starter's row format; cost is not part of E3 (summarize needs the key)
    policy = [{"policy": model, "specimen": r["held_out_specimen"], "error_pp": r["error_pp"], "iou": None,
               "accepted": bool(a), "cost_proxy": 0.0} for r, a in zip(rows, accept)]
    gated = summarize(policy, TOLERANCE_PP)[model]
    forced = summarize([{**p, "accepted": True} for p in policy], TOLERANCE_PP)[model]
    return {
        "n_regions": len(rows),
        "mean_abs_pred_minus_actual_pp": float(np.mean(np.abs(pred - actual))),
        "spearman_pooled": rel.spearman(pred, actual),
        "spearman_within_fold": within_fold,
        "spearman_within_fold_mean": None if any(v is None for v in values) else float(np.mean(values)),
        "accepted_within": int(np.sum(accept & within)),
        "accepted_outside": int(np.sum(accept & ~within)),
        "rejected_within": int(np.sum(~accept & within)),
        "rejected_outside": int(np.sum(~accept & ~within)),
        "n_accepted": int(accept.sum()),
        "coverage": gated["coverage"],
        "mae_accepted_pp": gated["mae_pp"],
        "mae_all_pp": forced["mae_pp"],
        "wrong_stop_fraction_of_all": gated["wrong_stop_fraction_of_all"],
        "wrong_stop_fraction_of_accepted": gated["wrong_stop_fraction_of_accepted"],
        "per_specimen": [{"specimen": g["specimen"], "n_rois": g["n_rois"], "coverage": g["coverage"],
                          "mae_accepted_pp": g["mae_pp"], "mae_all_pp": h["mae_pp"]}
                         for g, h in zip(gated["per_specimen"], forced["per_specimen"])],
    }


OVER_SEED_METRICS = ("mean_abs_pred_minus_actual_pp", "spearman_within_fold_mean", "spearman_pooled",
                     "accepted_outside", "coverage", "mae_accepted_pp", "mae_all_pp")
H4_METRICS = ("mean_abs_pred_minus_actual_pp", "spearman_pooled", "spearman_within_fold_mean",
              "accepted_within", "accepted_outside", "rejected_within", "rejected_outside", "coverage",
              "mae_accepted_pp")


def value_spread(by_seed: dict) -> dict:
    values = [v for v in by_seed.values() if v is not None]
    return {"by_seed": by_seed, "min": min(values) if values else None, "max": max(values) if values else None}


def e3_summary_blocks(heldout, states, folds, seeds, access, fits) -> dict:
    names = [rel.state_name(s) for s in states]
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = {}
        for name in names:
            rows = [r for r in heldout if r["seed"] == seed and r["state"] == name]
            per_seed[str(seed)][name] = {m: e3_numbers(rows, m, folds) for m in E3_MODELS}
    over_seeds = {name: {m: {k: value_spread({str(s): per_seed[str(s)][name][m][k] for s in seeds})
                             for k in OVER_SEED_METRICS}
                         for m in E3_MODELS if per_seed[str(seeds[0])][name][m] is not None}
                  for name in names}
    choices = {}
    for fold in folds:
        choices[fold] = {}
        for name in names:
            fit = fits[fold][name]
            sel = fit["selection"]
            choices[fold][name] = {"held_out_specimen": access[fold].held_out, "model": sel.model.name,
                                   "features": list(sel.model.features), "fallback_used": sel.fallback_used,
                                   "reason": sel.reason, "loo_pp": {m: fit["loo"].get(m) for m in E3_MODELS},
                                   "n_selectable": fit["n_selectable"]}
    h4 = {
        "note": "numbers only for H4 (detector disagreement vs the starter's three features); no verdict is "
                "computed here",
        "models": "disagree_frac alone vs the starter's three features, M0 as a reference; each fitted per fold "
                  "on the same calibration regions with the same ridge algebra, no selection",
        "states": {},
    }
    for state, name in zip(states, names):
        if not rel.has_disagreement(state):
            continue
        h4["states"][name] = {
            "per_seed": {str(s): {m: {k: per_seed[str(s)][name][m][k] for k in H4_METRICS}
                                  for m in ("disagree_frac", "starter", "m0")} for s in seeds},
            "loo_score_pp_by_fold": {f: {m: fits[f][name]["loo"][m] for m in ("disagree_frac", "starter", "m0")}
                                     for f in folds},
        }
    return {"choices": choices, "per_seed": per_seed, "over_seeds": over_seeds, "h4": h4}


def e3_mode_count_block(calibration: dict, heldout: list[dict], states, folds, seeds) -> dict:
    """Per state: rows in each fusion mode, calibration (all folds and per fold) and held-out
    (per outer seed)."""
    block = {}
    for k, state in enumerate(states, 1):
        name = rel.state_name(state)
        cal = {f: [r for r in calibration[f] if r["state_index"] == k] for f in folds}
        block[name] = {
            "calibration": mode_counts([r for f in folds for r in cal[f]]),
            "calibration_by_fold": {f: mode_counts(cal[f]) for f in folds},
            "heldout_by_seed": {str(s): mode_counts([r for r in heldout if r["seed"] == s and r["state"] == name])
                                for s in seeds},
            "heldout_mode_rare_by_seed": {str(s): sum(r["mode_rare"] for r in heldout
                                                      if r["seed"] == s and r["state"] == name) for s in seeds},
        }
    return block


def _modes(counts: dict) -> str:
    return " / ".join(str(counts[m]) for m in FUSION_MODES)


def _span(spread: dict, digits=2) -> str:
    lo, hi = spread["min"], spread["max"]
    if lo is None:
        return "n/a"
    return f"{lo:.{digits}f}-{hi:.{digits}f}" if isinstance(lo, float) else f"{lo}-{hi}"


def format_table_e3(summary: dict, heldout: list[dict]) -> str:
    names, seed, n = summary["state_names"], summary["primary_seed"], summary["n_heldout_regions"]
    lines = ["# E3: reliability check (predicted error of the fused estimate), leave one specimen out", ""]
    if summary["synthetic_demo"]:
        lines += ["**SYNTHETIC DATA: software check, not evidence.**", ""]
    lines += [
        "## (a) Model chosen per fold and state", "",
        "Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The "
        "chosen model's number is its selection score: the minimum over the N selectable models of that fold "
        "and state, so it is optimistic as an estimate of the chosen model's own error.", "",
        "| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N "
        "candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fold, by_state in summary["choices"].items():
        for name in names:
            c = by_state[name]
            loo = c["loo_pp"]
            lines.append(f"| {fold} ({c['held_out_specimen']}) | {name} | {c['model']} | "
                         f"{'yes' if c['fallback_used'] else 'no'} | {_f(loo['chosen'], 3)} | {c['n_selectable']} | "
                         f"{_f(loo['m0'], 3)} | {_f(loo['disagree_frac'], 3)} | {_f(loo['starter'], 3)} |")
    lines += [
        "", f"## (b) Held-out performance, outer seed {seed}, {n} regions per state", "",
        "| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | "
        "Spearman pooled (mixes folds) | "
        "Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | "
        "Coverage | MAE accepted (pp) | MAE all (pp) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for m in E3_MODELS:
            v = summary["per_seed"][str(seed)][name][m]
            if v is None:
                continue
            lines.append(f"| {name} | {E3_MODEL_LABELS[m]} | {_f(v['mean_abs_pred_minus_actual_pp'])} | "
                         f"{_f(v['spearman_within_fold_mean'])} | {_f(v['spearman_pooled'])} | "
                         f"{v['accepted_within']} | {v['accepted_outside']} | {v['rejected_within']} | "
                         f"{v['rejected_outside']} | {v['coverage']:.2f} ({v['n_accepted']}/{v['n_regions']}) | "
                         f"{_f(v['mae_accepted_pp'])} | {_f(v['mae_all_pp'])} |")
    seeds = summary["seeds_evaluated"]
    lines += ["", f"## (c) Spread over outer seeds {seeds} (chosen model; {summary['seed_note']})", ""]
    for name in names:
        if len(seeds) < 2:
            lines.append(f"- {name}: only seed {seed} was evaluated.")
            continue
        o = summary["over_seeds"][name]["chosen"]
        lines.append(f"- {name}: mean abs(pred - actual) {_span(o['mean_abs_pred_minus_actual_pp'])} pp; "
                     f"Spearman within-fold mean (ranking) {_span(o['spearman_within_fold_mean'])}; "
                     f"Spearman pooled {_span(o['spearman_pooled'])}; wrong accepts {_span(o['accepted_outside'])}; "
                     f"coverage {_span(o['coverage'])}; MAE accepted {_span(o['mae_accepted_pp'])} pp; "
                     f"MAE all {_span(o['mae_all_pp'])} pp (min-max).")
    lines += [
        "", f"## (d) Held-out regions, outer seed {seed}, chosen model", "",
        "| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for r in (r for r in heldout if r["seed"] == seed and r["state"] == name):
            lines.append(f"| {name} | {r['roi']} | {r['estimate']:.4f} | {r['error_pp']:.2f} | "
                         f"{r[pred_key('chosen')]:.2f} | {'yes' if r[accept_key('chosen')] else 'no'} | "
                         f"{'yes' if r['correct_chosen'] else 'no'} |")
    lines += [
        "", "## (e) Fusion modes per state (rows: single / pixel / fraction_mean)", "",
        f"| State | Calibration rows, all folds | Held-out rows, outer seed {seed} | Held-out rows, all seeds "
        f"{seeds} | Held-out rows with mode_rare, seed {seed} |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        c = summary["mode_counts"][name]
        held = {m: sum(c["heldout_by_seed"][str(s)][m] for s in seeds) for m in FUSION_MODES}
        lines.append(f"| {name} | {_modes(c['calibration'])} | {_modes(c['heldout_by_seed'][str(seed)])} | "
                     f"{_modes(held)} | {c['heldout_mode_rare_by_seed'][str(seed)]} |")
    lines += [
        "",
        f"mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than {MODE_RARE_BELOW} of that "
        f"fold's {N_CALIBRATION} calibration rows at that state.",
        CALIBRATION_NOTE + f" Inner seed {summary['inner_seed']}.",
        MISMATCH_NOTE,
        STARTER_NOTE,
        RIDGE_NOTE,
        SELECTION_NOTE,
        FRACTION_MEAN_NOTE,
        f"Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > "
        f"{SETTINGS['threshold']}. Actual error = |estimate - reference| in pp; within tolerance means at most "
        f"{TOLERANCE_PP:g} pp. Correct = accepted and within, or rejected and outside.",
        f"Seeds other than {seed}: the same risk models applied to that outer seed's maps "
        f"({summary['seed_note']}).",
        SPEARMAN_NOTE,
        "Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's "
        "summarize()).",
        prereg_footer(summary),
    ]
    return "\n".join(lines) + "\n"


def e3_figures(heldout: list[dict], states, specimens, primary: int, seeds, out: Path) -> list[Path]:
    """figure3.png: actual vs predicted error (chosen model) of the held-out regions of the
    primary seed, one panel per state; figure3_all_seeds.png adds the other seeds, hollow."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    colours = dict(zip(specimens, SPECIMEN_COLOURS))
    shapes = dict(zip(specimens, SPECIMEN_MARKERS))
    others = [s for s in seeds if s != primary]
    written = []
    for name, shown in (("figure3.png", [primary]), ("figure3_all_seeds.png", others + [primary])):
        fig = Figure(figsize=(4.2 * len(states), 5.0), layout="constrained")
        axes = fig.subplots(1, len(states), squeeze=False)[0]
        for ax, state in zip(axes, states):
            sub = [r for r in heldout if r["state"] == rel.state_name(state) and r["seed"] in shown]
            top = 1.1 * max([TOLERANCE_PP] + [r[pred_key("chosen")] for r in sub] + [r["error_pp"] for r in sub])
            ax.plot([0, top], [0, top], color="#999999", lw=1, ls=":", zorder=1)
            ax.axvline(TOLERANCE_PP, color="#666666", lw=1, ls="--", zorder=1)
            ax.axhline(TOLERANCE_PP, color="#666666", lw=1, ls="-.", zorder=1)
            for seed in shown:  # the primary seed last, on top
                for spec in specimens:
                    pts = [r for r in sub if r["seed"] == seed and r["held_out_specimen"] == spec]
                    if not pts:
                        continue
                    filled = seed == primary
                    ax.scatter([r[pred_key("chosen")] for r in pts], [r["error_pp"] for r in pts], s=48,
                               marker=shapes[spec], facecolors=colours[spec] if filled else "none",
                               edgecolors="white" if filled else colours[spec], linewidths=1.2,
                               zorder=3 if filled else 2)
            ax.set_xlim(0, top)
            ax.set_ylim(0, top)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("predicted error, chosen model (pp)")
            ax.set_ylabel("actual error (pp)")
            ax.set_title(rel.state_name(state), fontsize=10)
            ax.grid(color="#eeeeee", lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        handles = [Line2D([], [], marker=shapes[s], color=colours[s], ls="", markersize=7, label=s) for s in specimens]
        if len(shown) > 1:
            handles += [Line2D([], [], marker="o", color="#666666", ls="", label=f"outer seed {primary}"),
                        Line2D([], [], marker="o", mfc="none", mec="#666666", ls="",
                               label="outer seed " + ", ".join(map(str, others)))]
        handles += [Line2D([], [], color="#666666", ls="--", label=f"accept limit: predicted {TOLERANCE_PP:g} pp"),
                    Line2D([], [], color="#666666", ls="-.", label=f"tolerance: actual {TOLERANCE_PP:g} pp"),
                    Line2D([], [], color="#999999", ls=":", label="predicted = actual")]
        title = f"held-out regions, outer seed {primary}" if len(shown) == 1 else "held-out regions"
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9,
                   title=title, title_fontsize=9)
        path = out / name
        fig.savefig(path, dpi=150)
        written.append(path)
    return written


def format_e3_console(summary: dict) -> str:
    out = []
    if summary["synthetic_demo"]:
        out.append("SYNTHETIC DATA: software check, not evidence")
    seed = summary["primary_seed"]
    out.append(f"=== E3: reliability check; risk models fitted on inner seed {summary['inner_seed']} calibration "
               f"regions; held-out outer seeds {summary['seeds_evaluated']} ===")
    out.append("chosen per fold and state (LOO pp: chosen / M0 / disagree_frac / starter):")
    for fold, by_state in summary["choices"].items():
        for name, c in by_state.items():
            loo = c["loo_pp"]
            out.append(f"    {fold:22s} {name:28s} {c['model'] + (' [fallback]' if c['fallback_used'] else ''):34s} "
                       + " / ".join(_f(loo[m], 3) for m in ("chosen", "m0", "disagree_frac", "starter")))
    out.append(f"seed {seed} held-out: mean|pred-actual| pp, Spearman within-fold (ranking)/pooled, "
               "acc&within/wrong acc/rej&within/rej&outside, coverage, MAE accepted/all pp")
    for name in summary["state_names"]:
        for m in E3_MODELS:
            v = summary["per_seed"][str(seed)][name][m]
            if v is None:
                continue
            out.append(f"    {name:28s} {E3_MODEL_LABELS[m]:22s} {_f(v['mean_abs_pred_minus_actual_pp']):>6s}  "
                       f"{_f(v['spearman_within_fold_mean']):>5s}/{_f(v['spearman_pooled']):<5s} "
                       f"{v['accepted_within']}/{v['accepted_outside']}/{v['rejected_within']}/{v['rejected_outside']}  "
                       f"{v['coverage']:.2f}  {_f(v['mae_accepted_pp'])}/{_f(v['mae_all_pp'])}")
    out.append("H4 numbers (no verdict): mean|pred-actual| pp, Spearman pooled, wrong accepts")
    if not summary["h4"]["states"]:
        out.append("    no state with both detectors")
    for name, h in summary["h4"]["states"].items():
        for s, d in h["per_seed"].items():
            out.append(f"    {name:28s} seed {s}: " + "; ".join(
                f"{E3_MODEL_LABELS[m]} {_f(d[m]['mean_abs_pred_minus_actual_pp'])}, {_f(d[m]['spearman_pooled'])}, "
                f"{d[m]['accepted_outside']}" for m in ("disagree_frac", "starter", "m0")))
    return "\n".join(out)


def parse_states(states) -> list[tuple]:
    try:
        parsed = [rel.check_state(s) for s in states]
    except ValueError as err:
        raise SystemExit(f"--states: {err}")
    if not parsed or len(set(parsed)) != len(parsed):
        raise SystemExit(f"--states: need at least one state and no repeats, got {states}")
    return parsed


@dataclass(frozen=True)
class IndexOnly:
    """What run_e3 keeps of the Dataset once each fold's E3Access holds it: the index, with
    no label or image reader."""

    regions: tuple
    synthetic: bool


def run_e3(data, cache_root, seeds, out, inner_seed=0, states=rel.DEFAULT_STATES, prereg=PREREG_PATH) -> dict:
    """E3 in the preregistered order: (1) calibration tables, (2) selection and every fitted
    model, then risk_models.json, (3) held-out features and predicted errors, then
    heldout_predictions.csv and the sha256 of the three files, (4) only then the held-out
    labels, the scores and heldout.csv. One shot: --out must not exist or be empty."""
    states = parse_states(states)
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"refusing to evaluate: {out} exists and is not empty (E3 is a one-shot run; "
                         "give a new --out)")
    run = start_run(data, cache_root, seeds, False, prereg)
    threshold = SETTINGS["threshold"]
    inner_meta, outer_meta = e3_caches(run, cache_root, inner_seed, state_views(states))
    folds = [fold for fold, _, _, _ in run.folds]
    access = {fold: E3Access(run.dataset, fold, held_out, train, test, cache_root, inner_seed, inner_meta,
                             outer_meta[fold], threshold) for fold, held_out, train, test in run.folds}
    # from here on labels, images and maps are read only through E3Access
    run = replace(run, dataset=IndexOnly(tuple(run.dataset.regions), run.dataset.synthetic))
    out.mkdir(parents=True, exist_ok=True)

    # 1. calibration tables: inner maps and labels of each fold's training specimens only
    calibration = {fold: e3_calibration(access[fold], states, threshold) for fold in folds}
    write_csv(out / "calibration.csv", E3_CAL_FIELDS, [r for f in folds for r in calibration[f]])

    # 2. selection and fitting per fold and state from the calibration rows; the starter's
    # threshold model for the held-out regions is fitted here too (fit phase)
    fits = {}
    for fold in folds:
        threshold_model = e3_heldout_threshold_model(access[fold])
        fits[fold] = {rel.state_name(s): {**e3_fit([r for r in calibration[fold] if r["state_index"] == k]),
                                          "heldout_threshold_model": threshold_model}
                      for k, s in enumerate(states, 1)}
    write_json(out / "risk_models.json", e3_risk_models_doc(run, inner_seed, inner_meta, states, access, fits))

    # 3. frozen models applied to the outer maps of the held-out regions; no label at all
    heldout = []
    for fold in folds:
        access[fold].advance("apply")
        heldout += e3_heldout(access[fold], run.evaluated, states, fits[fold], threshold)
    position = {f: i for i, f in enumerate(folds)}
    heldout.sort(key=lambda r: (r["seed"], position[r["fold"]], r["state_index"]))
    write_csv(out / "heldout_predictions.csv", E3_PREDICTION_FIELDS, heldout)  # never rewritten
    pre_score = {name: sha256_file(out / name) for name in PRE_SCORE_FILES}
    print("fixed before any held-out label is read (sha256):", flush=True)
    for name, digest in pre_score.items():
        print(f"    {name:24s} {digest}", flush=True)

    # 4. only now the held-out labels
    for fold in folds:
        access[fold].advance("score")
        e3_score(access[fold], [r for r in heldout if r["fold"] == fold])
    write_csv(out / "heldout.csv", E3_HELDOUT_FIELDS, heldout)

    primary = 0 if 0 in run.evaluated else run.evaluated[0]
    summary = {
        "experiment": "E3",
        "description": "Reliability check (PREREGISTRATION.md section 7): per outer fold and state a ridge risk "
                       "model, selected and fitted on the fold's cross-fitted calibration regions, predicts the "
                       "error of the fused estimate of each held-out region; accept if at most the tolerance",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "run_time": run.run_time,
        "data": str(data),
        "data_index_sha256": run.index_sha,
        "cache_root": str(cache_root),
        "inner_seed": inner_seed,
        "threshold": threshold,
        "tolerance_pp": TOLERANCE_PP,
        "states": [list(s) for s in states],
        "state_names": [rel.state_name(s) for s in states],
        "specimens": run.specimens,
        "folds": folds,
        "n_heldout_regions": sum(len(test) for _, _, _, test in run.folds),
        "seeds_requested": run.seeds,
        "seeds_evaluated": run.evaluated,
        "primary_seed": primary,
        "seed_note": seed_note(inner_seed),
        "models": {
            "chosen": "the model selected per fold and state (see risk_models.json)",
            "disagree_frac": "disagree_frac alone (states with both detectors)",
            "starter": "the starter's three ThresholdModel features together",
            "m0": "constant: the mean calibration error",
        },
        "notes": [CALIBRATION_NOTE, MISMATCH_NOTE, STARTER_NOTE, RIDGE_NOTE, SELECTION_NOTE, FRACTION_MEAN_NOTE],
        "definitions": {
            "mean_abs_pred_minus_actual_pp": "plain mean over the pooled held-out regions of |predicted - actual error|",
            "ranking_number": "spearman_within_fold_mean",
            "spearman_within_fold_mean": "the ranking number: mean of the within-fold Spearman values (each fold "
                                         "has its own risk model); null if any is undefined",
            "spearman_pooled": "Spearman rank correlation of predicted vs actual error over the pooled regions "
                               "(average ranks for ties; null when undefined); it mixes the folds' different "
                               "intercepts, so it is not a clean ranking measure",
            "accepted_outside": "accepted (predicted <= tolerance) but actual error > tolerance (wrong accept)",
            "coverage, mae_accepted_pp, mae_all_pp": "the starter's summarize(): regions within a specimen, "
                                                    "then specimens",
            "selection score": "choices[...]['loo_pp']['chosen'] is the minimum over n_selectable models, so it "
                               "is optimistic",
            "mode_rare": f"heldout.csv: the row's fusion mode occurs in fewer than {MODE_RARE_BELOW} of that "
                         f"fold's {N_CALIBRATION} calibration rows at that state",
        },
        "spearman_note": SPEARMAN_NOTE,
        "pre_score_sha256": pre_score,
        "pre_score_note": "sha256 of these files, computed after the held-out predictions were written and "
                          "before any held-out label was read; they are not rewritten afterwards",
        "mode_counts": e3_mode_count_block(calibration, heldout, states, folds, run.evaluated),
        **e3_summary_blocks(heldout, states, folds, run.evaluated, access, fits),
        "cache_provenance": {
            "inner": {fold: cache_provenance(m) for fold, m in inner_meta.items()},
            "outer": {str(s): {fold: cache_provenance(outer_meta[fold][s]) for fold in folds} for s in run.evaluated},
        },
        "code_sha256": code_sha256(),
    }
    write_json(out / "summary.json", summary)
    (out / "table_e3.md").write_text(format_table_e3(summary, heldout), encoding="utf-8")
    figures = e3_figures(heldout, states, run.specimens, primary, run.evaluated, out)
    print(format_e3_console(summary))
    print("wrote " + ", ".join(str(out / n) for n in (*PRE_SCORE_FILES, "heldout.csv", "summary.json",
                                                       "table_e3.md"))
          + ", " + ", ".join(map(str, figures)))
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="experiment", required=True)
    e1 = sub.add_parser("e1", help="Table 1: per-view held-out fraction error of the outer models")
    e1.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels)")
    e1.add_argument("--cache-root", default="cache/probs")
    e1.add_argument("--seeds", type=int, nargs="+", default=[0])
    e1.add_argument("--out", default="results/e1")
    e1.add_argument("--baseline-dirs", nargs="*", default=[],
                    help="starter benchmark outputs (summary.json) for the control rows")
    e1.add_argument("--allow-missing-seeds", action="store_true",
                    help="skip a requested seed whose cache files are all absent")
    e1.add_argument("--prereg", default=str(PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    e2 = sub.add_parser("e2", help="Table 2: preregistered multi-view fusion over fixed view sets")
    e2.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels)")
    e2.add_argument("--cache-root", default="cache/probs")
    e2.add_argument("--seeds", type=int, nargs="+", default=[0])
    e2.add_argument("--out", default="results/e2")
    e2.add_argument("--allow-missing-seeds", action="store_true",
                    help="skip a requested seed whose cache files are all absent")
    e2.add_argument("--prereg", default=str(PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    e3 = sub.add_parser("e3", help="reliability check: predicted error of each state's fused estimate")
    e3.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels, images)")
    e3.add_argument("--cache-root", default="cache/probs")
    e3.add_argument("--seeds", type=int, nargs="+", default=[0], help="outer seeds (0 is primary)")
    e3.add_argument("--inner-seed", type=int, default=0, help="seed of the inner caches (calibration)")
    e3.add_argument("--out", default="results/e3")
    e3.add_argument("--states", nargs="+", default=[rel.state_name(s) for s in rel.DEFAULT_STATES],
                    help="ordered view sets joined by '+', bse_low first")
    e3.add_argument("--prereg", default=str(PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.experiment == "e1":
        run_e1(a.data, a.cache_root, a.seeds, a.out, a.baseline_dirs, a.allow_missing_seeds, a.prereg)
    elif a.experiment == "e2":
        run_e2(a.data, a.cache_root, a.seeds, a.out, a.allow_missing_seeds, a.prereg)
    elif a.experiment == "e3":
        run_e3(a.data, a.cache_root, a.seeds, a.out, a.inner_seed, a.states, a.prereg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
