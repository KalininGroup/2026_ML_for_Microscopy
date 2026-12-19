"""Summarize blind replays at the ROI, specimen, and seed levels."""

from collections import defaultdict

import numpy as np

from .evaluate import write_csv


MACRO = "macro_3"
COUNTS = ("n_rois", "n_accepted", "n_wrong", "n_upgraded")
RATES = ("mae_all_pp", "mae_accepted_pp", "iou_all", "iou_accepted",
         "coverage", "wrong_all", "wrong_accepted", "cost_proxy_mean_specimen")
METRICS = (*COUNTS, *RATES, "wrong_accepted_pooled", "cost_proxy_total")


def mean_defined(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def roi_metrics(group):
    accepted = [row for row in group if row["accepted"]]
    wrong = sum(row["wrong_stop"] for row in group)
    cost = sum(row["cost_proxy_roi"] for row in group)
    return {
        "n_rois": len(group), "n_accepted": len(accepted), "n_wrong": wrong,
        "n_upgraded": sum("bse_high" in row["requested"] for row in group),
        "mae_all_pp": mean_defined(row["error_pp"] for row in group),
        "mae_accepted_pp": mean_defined(row["error_pp"] for row in accepted),
        "iou_all": mean_defined(row["iou"] for row in group),
        "iou_accepted": mean_defined(row["iou"] for row in accepted),
        "coverage": len(accepted) / len(group), "wrong_all": wrong / len(group),
        "wrong_accepted": wrong / len(accepted) if accepted else None,
        "wrong_accepted_pooled": wrong / len(accepted) if accepted else None,
        "cost_proxy_total": cost, "cost_proxy_mean_specimen": cost,
    }


def by_seed(rows):
    per_fold = defaultdict(list)
    for row in rows:
        key = (row["upgrade_fraction_cap"], row["policy"], row["seed"], row["specimen"])
        per_fold[key].append(row)
    macros = defaultdict(list)
    for (fraction, policy, seed, specimen), group in per_fold.items():
        metrics = roi_metrics(group)
        ident = {"upgrade_fraction_cap": fraction, "policy": policy, "seed": seed}
        yield {**ident, "specimen": specimen, **metrics}
        macros[fraction, policy, seed].append(metrics)
    for (fraction, policy, seed), folds in macros.items():
        counts = {field: sum(fold[field] for fold in folds) for field in COUNTS}
        rates = {field: mean_defined(fold[field] for fold in folds) for field in RATES}
        eligible_count = counts["n_accepted"]
        yield {
            "upgrade_fraction_cap": fraction, "policy": policy, "seed": seed, "specimen": MACRO,
            **counts, **rates,
            "wrong_accepted_pooled": counts["n_wrong"] / eligible_count if eligible_count else None,
            "cost_proxy_total": sum(fold["cost_proxy_total"] for fold in folds),
        }


def summarize(seed_rows):
    groups = defaultdict(list)
    for row in seed_rows:
        groups[row["upgrade_fraction_cap"], row["policy"], row["specimen"]].append(row)
    for (fraction, policy, specimen), rows in sorted(groups.items()):
        summary = {
            "upgrade_fraction_cap": fraction, "policy": policy, "specimen": specimen,
            "n_runs": len(rows),
        }
        for field in METRICS:
            values = [row[field] for row in rows if row[field] is not None]
            summary[field] = float(np.median(values)) if values else None
            summary[f"{field}_min"] = min(values, default=None)
            summary[f"{field}_max"] = max(values, default=None)
            summary[f"{field}_defined"] = len(values)
        yield summary


def plot(summary, output):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), layout="constrained")
    macro = [row for row in summary if row["specimen"] == MACRO]
    comparisons = {
        "rf_sequential": ("RF sequential", "#087e8b", "-", "o"),
        "rf_random_matched": ("RF matched random", "#087e8b", "--", "v"),
        "starter_gate": ("Starter quality gate", "#be572f", "-", "s"),
        "starter_random_matched": ("Starter matched random", "#be572f", "--", "^"),
        "starter_gate_abstain": ("Starter gate + hold", "#9467bd", ":", "P"),
        "training_mean": ("Training mean", "#4d5660", "None", "D"),
        "rf_low": ("RF fixed view", "#1b304c", "None", "x"),
        "rf_high_bse": ("_nolegend_", "#1b304c", "None", "x"),
        "rf_high_pair": ("_nolegend_", "#1b304c", "None", "x"),
    }
    labels = {
        "mae_all_pp": "Area MAE across all ROIs (pp)",
        "iou_all": "Carbide IoU across all ROIs",
        "coverage": "Accepted / all ROIs",
        "wrong_all": "Wrong stops / all ROIs",
    }
    for axis, (metric, label) in zip(axes.flat, labels.items(), strict=True):
        for policy, (name, color, style, marker) in comparisons.items():
            points = [row for row in macro if row["policy"] == policy and row[metric] is not None]
            if not points:
                continue
            if style == "None":
                points = points[:1]
            cost = [row["cost_proxy_total"] / 1e6 for row in points]
            axis.plot(cost, [row[metric] for row in points], linestyle=style,
                      color=color, marker=marker, label=name, linewidth=1.6, markersize=5)
            if policy.endswith("matched"):
                axis.fill_between(cost, [row[f"{metric}_min"] for row in points],
                                  [row[f"{metric}_max"] for row in points], color=color, alpha=0.13)
        axis.set(ylabel=label, xlabel="Cumulative Replay cost, 3 specimens (million µs × pixels)")
        axis.grid(axis="y", alpha=0.25)
        if metric in {"coverage", "wrong_all"}:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.set_ylim(-0.035, 1.035)
        if metric == "iou_all":
            axis.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output, dpi=150, metadata={"Title": "HCCI specimen-held-out SEM evaluation"})
    plt.close(fig)


def write_results(rows, output):
    seed_rows = list(by_seed(rows))
    summary = list(summarize(seed_rows))
    write_csv(output / "per_seed_metrics.csv", seed_rows)
    write_csv(output / "metric_summary.csv", summary)
    plot(summary, output / "cost_tradeoff.png")
