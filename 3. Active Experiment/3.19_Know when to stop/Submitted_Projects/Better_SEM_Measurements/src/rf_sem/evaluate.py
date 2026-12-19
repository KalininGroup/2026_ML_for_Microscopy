"""Train nested specimen folds, replay blind decisions, then score against labels."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

from reliable_sem.benchmark import budget_matched_random
from reliable_sem.core import Dataset, QualityGate, Replay, ThresholdModel, iou

from .forest import PixelForest
from .policy import (HIGH_BSE, HIGH_SE, ForestObservations, StarterReplay,
                     cutoff_for_zero_wrong, forest_control, sequential)


@dataclass(frozen=True)
class Run:
    policy: str
    fraction: float
    seed: int | None
    specimen: str
    regions: tuple
    decisions: tuple


class TrainingData:
    """Expose labels only for ROIs in the currently authorized training partition."""

    def __init__(self, dataset, regions):
        self._dataset = dataset
        self._allowed = {region["roi"] for region in regions}
        self.image = dataset.image

    def label(self, roi):
        if roi not in self._allowed:
            raise ValueError(f"Reference unavailable in this training partition: {roi}")
        return self._dataset.label(roi)


class ForestFits:
    def __init__(self, config, jobs):
        self.config, self.jobs = config, jobs
        self.models = {}

    def fit(self, regions, training):
        key = tuple(sorted(region["roi"] for region in regions))
        if key not in self.models:
            self.models[key] = PixelForest(self.config, self.jobs).fit(
                regions, training.image, training.label
            )
        return self.models[key]


def calibrate(train, outer_training, fits):
    risks = {"low": [], "high_pair": []}
    errors = {"low": [], "high_pair": []}
    for inner_held_out in sorted({region["specimen"] for region in train}):
        inner_train = [region for region in train if region["specimen"] != inner_held_out]
        validation = [region for region in train if region["specimen"] == inner_held_out]
        inner_training = TrainingData(outer_training, inner_train)
        observations = ForestObservations(fits.fit(inner_train, inner_training))
        for region in validation:
            roi = region["roi"]
            replay = Replay(region, outer_training.image)
            predictions = (observations.low(roi, replay), observations.high_pair(roi, replay))
            reference = float(outer_training.label(roi).mean())
            for stage, (estimate, risk) in zip(risks, predictions, strict=True):
                risks[stage].append(risk)
                errors[stage].append(100 * abs(estimate.fraction - reference))
    tolerance = fits.config["tolerance_pp"]
    return {
        stage: cutoff_for_zero_wrong(risks[stage], errors[stage], tolerance)
        for stage in risks
    }


def projected_cost(region, *views):
    pixels = int(np.prod(region["crop_yxhw"][-2:]))
    return sum(float(region["views"][view]["dwell_s"]) * 1e6 * pixels for view in views)


def matched_subsets(costs, selected, seeds):
    return {seed: budget_matched_random(costs, selected, seed) for seed in seeds}


def predict_fold(dataset, held_out, train, test, fits):
    config = fits.config
    test = tuple(sorted(test, key=lambda r: r["roi"]))
    training = TrainingData(dataset, train)
    if {r["specimen"] for r in train} & {held_out} or any(
            r["specimen"] != held_out for r in test):
        raise ValueError("Specimen split is not disjoint")
    cutoffs = calibrate(train, training, fits)
    forest = ForestObservations(fits.fit(train, training))
    threshold = ThresholdModel("fitted").fit(train, training.image, training.label)
    starter_gate = QualityGate().fit(train, training, "fitted")
    starter = StarterReplay(test, dataset.image, threshold, starter_gate)
    rank = starter.rank()
    training_mean = float(np.mean([training.label(r["roi"]).mean() for r in train]))
    all_indices = set(range(len(test)))
    bse_costs = [projected_cost(r, HIGH_BSE) for r in test]
    pair_costs = [projected_cost(r, HIGH_BSE, HIGH_SE) for r in test]
    if len(set(pair_costs)) != 1:
        raise ValueError("The frozen slot budget requires equal high-pair costs within a fold")
    fixed = {
        "training_mean": starter.decide(set(), training_mean=training_mean),
        "starter_low": starter.decide(set()),
        "starter_high": starter.decide(all_indices),
        "rf_low": forest_control(test, dataset.image, forest, set()),
        "rf_high_bse": forest_control(test, dataset.image, forest, all_indices, single_high=True),
        "rf_high_pair": forest_control(test, dataset.image, forest, all_indices),
    }

    runs = []
    for fraction in config["budget"]["upgrade_fractions"]:
        slots = round(fraction * len(test))
        seeds = config["budget"]["matched_random_seeds"]

        def add(policy, decisions, seed=None):
            runs.append(Run(policy, fraction, seed, held_out, test, tuple(decisions)))

        for policy, decisions in fixed.items():
            add(policy, decisions)
        chosen = sequential(test, dataset.image, forest, cutoffs, slots)
        add("rf_sequential", chosen)
        rf_upgrades = {i for i, decision in enumerate(chosen) if HIGH_SE in decision.requested}
        for seed, selected in matched_subsets(pair_costs, rf_upgrades, seeds).items():
            add("rf_random_matched",
                forest_control(test, dataset.image, forest, selected, cutoffs=cutoffs), seed)
        selected = set(rank[:slots])
        add("starter_gate", starter.decide(selected))
        add("starter_gate_abstain", starter.decide(selected, cutoff=config["tolerance_pp"]))
        for seed, random in matched_subsets(bse_costs, selected, seeds).items():
            add("starter_random_matched", starter.decide(random), seed)
    return runs, cutoffs


def predict_all(dataset, config, jobs, progress=print):
    fits = ForestFits(config, jobs)
    runs, cutoffs = [], {}
    for held_out, train, test in dataset.folds():
        progress(f"Predicting outer fold {held_out} without its references")
        fold_runs, cutoffs[held_out] = predict_fold(dataset, held_out, train, test, fits)
        runs.extend(fold_runs)
        progress(f"Completed blind predictions for {held_out}")
    return runs, cutoffs


def decision_rows(runs):
    mask_hashes = {}
    for run in runs:
        running_cost = 0.0
        for position, (region, decision) in enumerate(zip(run.regions, run.decisions, strict=True)):
            estimate = decision.estimate
            mask = estimate.mask
            mask_id = id(mask)
            if mask is not None and mask_id not in mask_hashes:
                mask_hashes[mask_id] = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            running_cost += decision.cost
            yield {
                "specimen": run.specimen, "upgrade_fraction_cap": run.fraction,
                "policy": run.policy, "seed": run.seed, "roi": region["roi"],
                "roi_order": position, "prediction_fraction": estimate.fraction,
                "mask_sha256_packed_bits": mask_hashes.get(mask_id),
                "accepted": decision.accepted, "actions": "/".join(decision.actions),
                "requested": ";".join(decision.requested), "cost_proxy_roi": decision.cost,
                "cost_proxy_prefix_roi_order": running_cost,
                "low_risk_pp": decision.low_risk_pp, "final_risk_pp": decision.final_risk_pp,
            }


def evaluate_runs(runs, labels, tolerance):
    truths, intersections = {}, {}
    traces = iter(decision_rows(runs))
    for run in runs:
        for region, decision in zip(run.regions, run.decisions, strict=True):
            row = next(traces)
            roi = region["roi"]
            if roi not in truths:
                truth = labels(roi)
                truths[roi] = truth, float(truth.mean())
            truth, reference = truths[roi]
            estimate = decision.estimate
            key = roi, id(estimate.mask)
            if key not in intersections:
                intersections[key] = None if estimate.mask is None else iou(estimate.mask, truth)
            error = 100 * abs(estimate.fraction - reference)
            yield {**row, "reference_fraction": reference, "error_pp": error,
                   "iou": intersections[key], "wrong_stop": decision.accepted and error > tolerance}


def write_csv(output, rows):
    rows = iter(rows)
    first = next(rows)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def load_frozen(repo):
    config_path = "config_frozen.json"
    original_commit = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "-1", "--format=%H", "--", config_path],
        cwd=repo, text=True,
    ).strip()
    if not original_commit:
        raise ValueError("Frozen configuration must have a creation commit")
    original = subprocess.check_output(["git", "show", f"{original_commit}:{config_path}"], cwd=repo)
    if (repo / config_path).read_bytes() != original:
        raise ValueError("Working configuration differs from its freeze commit")
    return json.loads(original), original_commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    repo = Path(__file__).resolve().parents[2]
    config, freeze_commit = load_frozen(repo)
    dataset = Dataset(args.data)
    if dataset.synthetic:
        parser.error("This benchmark expects the public standard crop")
    if args.output.resolve().is_relative_to(dataset.path.resolve().parent):
        parser.error("Results must be written outside the input data tree")
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    runs, cutoffs = predict_all(dataset, config, args.jobs, progress=lambda msg: print(msg, flush=True))
    write_csv(args.output / "blind_decisions.csv", decision_rows(runs))
    print("Blind traces saved. Opening outer references for scoring.", flush=True)
    scored = list(evaluate_runs(runs, dataset.label, config["tolerance_pp"]))
    write_csv(args.output / "roi_scores.csv", scored)
    from .report import write_results
    write_results(scored, args.output)
    metadata = {
        "freeze_commit": freeze_commit,
        "frozen_at_utc": config["frozen_at_utc"],
        "implementation_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "implementation_status": subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, text=True).strip(),
        "inner_cutoffs_pp": cutoffs,
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "cpu_workers": min(args.jobs, config["forest"]["n_jobs_max"]),
        "elapsed_seconds": round(perf_counter() - start, 3),
    }
    (args.output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Finished in {metadata['elapsed_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
