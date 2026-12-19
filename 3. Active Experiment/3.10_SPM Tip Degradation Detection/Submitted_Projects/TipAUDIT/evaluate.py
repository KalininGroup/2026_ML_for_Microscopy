"""Replay every public scan line by line through each detector and score it.

    .\\py.cmd evaluate.py                       # all detectors listed below (others keep their saved numbers)
    .\\py.cmd evaluate.py trace_retrace sharpness
    .\\py.cmd evaluate.py --workers 4

Writes results/metrics.json and results/metrics.md, and the per-line
p_deg curves to results/runs/ (not in git; used later for trade-off plots).

Two thresholds are reported for every detector:

  "tau from train"  tau is set on the 30 clean TRAIN scans only, then applied to VAL.
                    This is the honest number: val played no part in choosing tau.
  "official tau"    tau is set on all 40 public clean scans (train + val), as the
                    organizers will do for the hidden test (decision D-016). On val
                    this is slightly optimistic, because val's clean scans helped set it.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from tipdet import paths
from tipdet.evaluation import calibrate_tau, oracle_records, run_one, score, to_records
from tipdet.io import CLASS_NAMES, load_manifest

DETECTORS = {
    "do_nothing": "evaluation.reference_detectors:NullDetector",
    "always_at_512": "tipdet.detectors:AlwaysAtLineDetector",
    "trace_retrace": "tipdet.detectors:TraceRetraceDetector",
    "sharpness": "tipdet.detectors:SharpnessDetector",
    "line_change": "tipdet.detectors:LineChangeDetector",
    "organizer_baseline": "evaluation.baseline:BaselineDetector",
    "spike": "tipdet.detectors:SpikeDetector",
    "cnn": "tipdet.detectors:CnnOnlyDetector",
    "combined": "tipdet.detectors:CombinedDetector",
}
TARGET_FAR = 0.05


def compact(report):
    """The handful of numbers that go in the table."""
    lat = report["latency_lines"]
    out = report["trigger_outcomes_degraded"]
    return {"tau": report["tau"],
            "false_alarm_rate_clean": report["false_alarm_rate_clean"],
            "n_clean": int(sum(report["confusion_true_by_predicted"][0])),
            "meets_far_target": report["meets_far_target"],
            "latency_mean": lat["mean"], "latency_median": lat["median"],
            "valid": out["valid"], "premature": out["premature"], "missed": out["missed"],
            "missed_rate_degraded": report["missed_rate_degraded"],
            "premature_rate_degraded": report["premature_rate_degraded"],
            "latency_valid_only_median": report["latency_lines_valid_triggers_only"]["median"],
            "macro_f1": report["macro_f1"],
            "confusion_true_by_predicted": report["confusion_true_by_predicted"],
            "radius_rmse_mean": report["radius_rmse_nm_classes_1_2"]["mean"],
            "by_class": report["by_class"]}


def evaluate(name, spec, manifests, pool):
    runs = {}
    for split, entries in manifests.items():
        jobs = [(spec, entry) for entry in entries]
        runs[split] = list(pool.map(run_one, jobs)) if pool else [run_one(j) for j in jobs]
    records = {split: to_records(manifests[split], runs[split]) for split in manifests}
    seconds = [r["seconds"] for split in runs for r in runs[split]]
    out_dir = paths.RESULTS / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in runs:
        np.savez_compressed(out_dir / f"{name}_{split}.npz",
                            scan_id=[r["scan_id"] for r in runs[split]],
                            p_deg=np.array([r["p_deg"] for r in runs[split]]),
                            final_class_probs=np.array([r["final_class_probs"] for r in runs[split]]))
    tau_train = calibrate_tau(records["train"], TARGET_FAR)
    tau_official = calibrate_tau(records["train"] + records["val"], TARGET_FAR)
    return {"detector": spec,
            "ms_per_line": 1000.0 * float(np.mean(seconds)) / manifests["train"][0]["n_lines"],
            "train_tau_from_train": compact(score(records["train"], tau_train, TARGET_FAR)),
            "val_tau_from_train": compact(score(records["val"], tau_train, TARGET_FAR)),
            "val_official_tau": compact(score(records["val"], tau_official, TARGET_FAR))}


def table(results, key, title):
    head = ("| Detector | tau | False alarms (clean) | Valid / premature / missed | "
            "Latency mean | Latency median | Median by class (blunt / fracture / double / debris) | "
            "Type macro-F1 | Radius RMSE nm | ms per line |")
    lines = [f"### {title}", "", head, "|" + " --- |" * 10]
    for name, result in results.items():
        r = result[key]
        classes = " / ".join(f"{r['by_class'][CLASS_NAMES[c]]['latency_median']:.0f}" for c in range(1, 5))
        tau = "n/a" if r["tau"] > 1 else f"{r['tau']:.3f}"
        far = f"{round(r['false_alarm_rate_clean'] * r['n_clean'])} of {r['n_clean']}"
        speed = "n/a" if result["ms_per_line"] is None else f"{result['ms_per_line']:.2f}"
        radius = r.get("radius_rmse_mean")
        radius = "n/a" if radius is None else f"{radius:.1f}"
        lines.append(f"| {name} | {tau} | {far} | {r['valid']} / {r['premature']} / {r['missed']} | "
                     f"{r['latency_mean']:.1f} | {r['latency_median']:.1f} | {classes} | "
                     f"{r['macro_f1']:.2f} | {radius} | {speed} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help=f"detectors to run (default: all of {list(DETECTORS)})")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    names = args.names or list(DETECTORS)
    unknown = [n for n in names if n not in DETECTORS]
    if unknown:
        raise SystemExit(f"unknown detector(s) {unknown}; choose from {list(DETECTORS)}")

    manifests = {split: load_manifest(split) for split in ("train", "val")}
    # Keep earlier results for detectors that are not being re-run now.
    saved = paths.RESULTS / "metrics.json"
    results = json.loads(saved.read_text()) if saved.is_file() else {}
    # The label-based bound first: what a perfect detector could reach.
    bound = {split: oracle_records(entries) for split, entries in manifests.items()}
    results["bound_first_visible_line"] = {
        "detector": "labels (not a detector): flags at first_observable_line",
        "ms_per_line": None,
        "train_tau_from_train": compact(score(bound["train"], 0.5, TARGET_FAR)),
        "val_tau_from_train": compact(score(bound["val"], 0.5, TARGET_FAR)),
        "val_official_tau": compact(score(bound["val"], 0.5, TARGET_FAR))}
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        for name in names:
            print(f"running {name} ...", flush=True)
            results[name] = evaluate(name, DETECTORS[name], manifests, pool)
    finally:
        if pool:
            pool.shutdown()

    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / "metrics.json").write_text(json.dumps(results, indent=1) + "\n")
    text = "\n".join([
        "# Metrics", "",
        "Produced by `.\\py.cmd evaluate.py`. Latency is in scan lines after the true onset; "
        "a premature or missed alarm costs `1024 - onset`. Lower is better.", "",
        "`bound_first_visible_line` is not a detector. It is computed from the labels and shows "
        "the best any detector could do.", "",
        "False alarms are counted on clean scans. The limit is 5 %: 1 of the 30 clean train scans, "
        "or 2 of the 40 clean public scans. Validation has only 10 clean scans, so a single false "
        "alarm there already reads as 10 %.", "",
        "Type macro-F1 is over the 5 classes (clean = no alarm). Radius RMSE is the official one: "
        "classes 1-2 only, lines from the true onset to the end; a detector without a radius "
        "output is scored with the nominal 2 nm, as in the organizers' score.py. "
        "ms per line includes the one-off reconstruction after the last line.", "",
        table(results, "val_tau_from_train",
              "Validation (50 scans), tau set on train only - the honest number"),
        table(results, "val_official_tau",
              "Validation (50 scans), official tau from all 40 public clean scans"),
        table(results, "train_tau_from_train", "Train (150 scans), tau set on train")])
    (paths.RESULTS / "metrics.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
