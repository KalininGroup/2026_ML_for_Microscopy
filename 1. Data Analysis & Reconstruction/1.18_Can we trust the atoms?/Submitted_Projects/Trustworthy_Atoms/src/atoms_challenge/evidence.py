"""Summarize paired uncertainty without treating variants as independent scenes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .run import write_csv


def read_reports(paths):
    methods = {}
    for path in paths:
        with Path(path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                method = row["method"]
                entries = methods.setdefault(method, {})
                image_id = row["image_id"]
                if image_id in entries:
                    raise ValueError(f"Duplicated evaluation image for {method}: {image_id}")
                entries[image_id] = row
    if not methods:
        raise ValueError("No evaluation rows.")
    return methods


def paired_rows(methods):
    image_ids = sorted(next(iter(methods.values())))
    if not image_ids:
        raise ValueError("No evaluation images.")
    groups = [next(iter(methods.values()))[key]["group_id"] for key in image_ids]
    for rows in methods.values():
        if set(rows) != set(image_ids):
            raise ValueError("Methods must be scored on identical image IDs.")
        if groups != [rows[key]["group_id"] for key in image_ids]:
            raise ValueError("Methods disagree about scene groups.")
    return image_ids, groups


def accepted_failures(scores, failed, weights, coverage=0.8):
    order = np.argsort(-scores, kind="stable")
    ordered_weights = weights[order]
    accepted = int(np.ceil(weights.sum() * coverage))
    used = np.minimum(ordered_weights, np.maximum(0, accepted - np.cumsum(ordered_weights) + ordered_weights))
    return int(used @ failed[order]), accepted


def cutoff_tie_bounds(scores, failed, accepted):
    cutoff = np.sort(scores)[::-1][accepted - 1]
    above = scores > cutoff
    tied = scores == cutoff
    certainty_failures = int(failed[above].sum())
    slots = accepted - int(above.sum())
    tied_failures = int(failed[tied].sum())
    return {
        "score_at_cutoff": float(cutoff),
        "frames_tied_at_cutoff": int(tied.sum()),
        "min_failures_at_tie": certainty_failures + max(0, slots - (tied.sum() - tied_failures)),
        "max_failures_at_tie": certainty_failures + min(slots, tied_failures),
    }


def f1_from_counts(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, where=denominator > 0, out=np.ones_like(tp, dtype=float))


def reliability(rows, scores, groups, multiplicities, coverage):
    observed_f1 = np.array([float(row["f1"]) for row in rows])
    failed = (observed_f1 < 0.8).astype(int)
    if not np.isfinite(scores).all():
        raise ValueError("Quality scores must be finite.")
    observed, accepted = accepted_failures(scores, failed, np.ones(len(rows), dtype=int), coverage)
    # Each row of multiplicities resamples whole source scenes. Rerank after resampling.
    gains, accepted_rates = [], []
    for sample in multiplicities:
        weights = sample[groups]
        count, keep = accepted_failures(scores, failed, weights, coverage)
        accepted_rates.append(count / keep)
        gains.append(float(weights @ failed / weights.sum() - accepted_rates[-1]))
    low, high = np.quantile(gains, (0.025, 0.975))
    high_score = scores >= 0.9
    result = {
        "accepted": accepted,
        "accepted_failures": observed,
        "accepted_failure_rate": observed / accepted,
        "random_failure_rate": float(failed.mean()),
        "gain_over_random": float(failed.mean() - observed / accepted),
        "gain_95_low": float(low),
        "gain_95_high": float(high),
        "failed_scene_groups": len(set(groups[failed.astype(bool)])),
        "score_at_least_0_9": int(high_score.sum()),
        "failures_at_score_at_least_0_9": int(failed[high_score].sum()),
        **cutoff_tie_bounds(scores, failed, accepted),
    }
    return result, np.asarray(accepted_rates)


def summarize(frame_paths, out, baseline, coverage=0.8, repeats=1000):
    if not 0 < coverage <= 1 or repeats < 1:
        raise ValueError("Require coverage in (0, 1] and positive bootstrap repeats.")
    methods = read_reports(frame_paths)
    if baseline not in methods:
        raise ValueError(f"Baseline absent: {baseline}")
    ids, groups = paired_rows(methods)
    names, group_indices = np.unique(groups, return_inverse=True)
    if len(names) < 2:
        raise ValueError("Scene bootstrap requires at least two groups.")
    rng = np.random.default_rng(118)
    multiplicities = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=repeats)
    detection, reliability_rows, distributions, risk_distributions = [], [], {}, {}
    for method, by_id in methods.items():
        rows = [by_id[key] for key in ids]
        counts = np.asarray([[int(row[key]) for key in ("tp", "fp", "fn")] for row in rows])
        per_view = f1_from_counts(counts)
        if np.any(counts < 0) or not np.allclose(
            per_view, [float(row["f1"]) for row in rows], rtol=0, atol=1e-10
        ):
            raise ValueError(f"Inconsistent per-view metrics for {method}.")
        grouped = np.zeros((len(names), 3), dtype=int)
        np.add.at(grouped, group_indices, counts)
        distributions[method] = f1_from_counts(multiplicities @ grouped)
        pooled_f1 = float(f1_from_counts(counts.sum(axis=0)))
        scene_f1 = f1_from_counts(grouped)
        detection.append({
            "method": method, "views": len(rows), "scene_groups": len(names), "pooled_f1": pooled_f1,
            "mean_view_f1": float(per_view.mean()), "mean_scene_f1": float(scene_f1.mean()),
            "scenes_with_any_failure": len(set(group_indices[per_view < 0.8])),
            "false_positives": int(counts[:, 1].sum()), "missed_columns": int(counts[:, 2].sum()),
        })
        score_key = next(
            key for key in ("predicted_quality", "image_confidence", "agreement") if key in rows[0]
        )
        scores = np.array([float(row[score_key]) for row in rows])
        risk, risk_distributions[method] = reliability(
            rows, scores, group_indices, multiplicities, coverage
        )
        reliability_rows.append({"method": method, **risk})
    base = next(row["pooled_f1"] for row in detection if row["method"] == baseline)
    for result in detection:
        change = distributions[result["method"]] - distributions[baseline]
        low, high = np.quantile(change, (0.025, 0.975))
        result.update(
            baseline=baseline, paired_f1_difference=result["pooled_f1"] - base,
            difference_95_low=float(low), difference_95_high=float(high),
        )
    base_risk = next(row["accepted_failure_rate"] for row in reliability_rows if row["method"] == baseline)
    for result in reliability_rows:
        change = risk_distributions[result["method"]] - risk_distributions[baseline]
        low, high = np.quantile(change, (0.025, 0.975))
        result.update(
            baseline=baseline, paired_risk_difference=result["accepted_failure_rate"] - base_risk,
            difference_95_low=float(low), difference_95_high=float(high),
        )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "grouped_detection.csv", detection)
    write_csv(out / "grouped_reliability.csv", reliability_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    summarize(args.frames, args.out, args.baseline, args.coverage, args.repeats)
