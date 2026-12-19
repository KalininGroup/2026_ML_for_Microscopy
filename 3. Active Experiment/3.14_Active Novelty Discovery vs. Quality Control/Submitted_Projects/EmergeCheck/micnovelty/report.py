"""English-language figures and plain tables shared by the notebook and submission."""

from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .benchmark import POLICY_LABELS


PALETTE = {
    "random": "#677886", "gp_naive": "#ba6432", "gp_roughness": "#8e9c41", "gp_qc": "#3e79c5",
    "gp_threshold_repeat": "#8156a0", "gp_selective": "#087954", "image2": "#d13769",
}
SCENARIO_LABELS = {
    "replay": "Recorded replay", "transient": "Transient failures",
    "mixed": "Transient + persistent", "drift_holdout": "Unseen drift",
}
BUDGET_POLICIES = {
    "gp_naive": "No quality control",
    "gp_qc": "Quality control without repeats",
    "gp_threshold_repeat": "Threshold-based repeats",
    "gp_selective": "Selective repeats",
}


def read_csv(path):
    path = Path(path)
    handle = gzip.open if path.suffix == ".gz" else open
    with handle(path, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def _plot_setup():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#203245", "text.color": "#203245",
        "axes.titlesize": 12, "figure.dpi": 140,
    })
    return plt


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=175, bbox_inches="tight", facecolor="white")


def _budget_curve(plt, output, averaged, budget, pivotal_call):
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    calls = np.arange(budget + 1)
    selective = averaged["gp_selective"]
    ax.axvspan(pivotal_call, budget, color="#eaf3ee", zorder=0)
    for policy, fmt in (("gp_qc", "--"), ("gp_selective", "-")):
        ax.step(calls, averaged[policy], fmt, where="post", color=PALETTE[policy], lw=2,
                label=BUDGET_POLICIES[policy])
    key_calls = np.unique(np.arange(0, budget + 1, budget // 4))
    key_calls = np.unique(np.r_[key_calls, budget])
    ax.scatter(key_calls, selective[key_calls], color=PALETTE["gp_selective"],
               s=32, zorder=3, linewidth=0.7, edgecolors="white")
    start, end = selective[pivotal_call], selective[budget]
    gain = end - start
    bracket_x = budget * 1.045
    ax.hlines([start, end], [pivotal_call, budget], bracket_x, color="#47695a", ls=":", lw=1)
    if gain > 0:
        ax.annotate("", xy=(bracket_x, end), xytext=(bracket_x, start),
                    arrowprops={"arrowstyle": "<->", "color": "#47695a", "shrinkA": 0, "shrinkB": 0})
    ax.text(bracket_x + budget * 0.02, (start + end) / 2, f"{gain:+.2f} pp", va="center",
            color="#086c53", weight="bold")
    ax.annotate(f"{start:.2f}%", (pivotal_call, start), xytext=(-3, -14),
                textcoords="offset points", ha="right", color="#086c53")
    ax.annotate(f"{end:.2f}%", (budget, end), xytext=(0, 9),
                textcoords="offset points", ha="right", color="#086c53")
    ax.set_title("How much does additional sampling discover?", loc="left", weight="bold", pad=14)
    ax.set_xlabel("Cumulative cost (spectroscopy calls)")
    ax.set_ylabel("Candidate regions discovered (%)")
    ax.set_xticks(key_calls)
    ax.set_xlim(0, budget * 1.23)
    ymax = max(float(np.max(values)) for values in averaged.values())
    ax.set_ylim(0, max(1.0, ymax * 1.22))
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, output, "discovery_cost")
    plt.close(fig)


def _budget_bubbles(plt, output, stats, budget):
    fig, (main, zoom) = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True,
                                     gridspec_kw={"width_ratios": (1.45, 1)})
    zeros = []
    for policy, (x, y, repeats) in stats.items():
        color = PALETTE[policy]
        if repeats == 0:
            zeros.append(policy)
            style = {"s": 62, "marker": "D", "facecolors": "none", "edgecolors": color, "linewidths": 1.8}
        else:
            style = {"s": 28 * repeats, "facecolors": color, "edgecolors": "#ffffff",
                     "linewidths": .85, "alpha": .83}
        main.scatter(x, y, label=BUDGET_POLICIES[policy], zorder=3, **style)
        if policy != "gp_naive":
            zoom.scatter(x, y, zorder=3, **style)
    group_stats = [stats[p] for p in stats if p != "gp_naive"]
    max_artifacts = max(v[0] for v in stats.values())
    max_filtered = max(v[0] for v in group_stats)
    y_values = [v[1] for v in stats.values()]
    y_margin = max((max(y_values) - min(y_values)) * .23, .30)
    zoom_x = [v[0] for v in group_stats]
    zoom_margin = max((max_filtered - min(zoom_x)) * .48, .095)
    main.set_xlim(-max(.6, .04 * max_artifacts), max(1.0, 1.1 * max_artifacts))
    zoom.set_xlim(max(0, min(zoom_x) - zoom_margin), max_filtered + zoom_margin)
    main.set_ylim(min(y_values) - y_margin, max(y_values) + y_margin)
    main.set_ylabel("Candidate regions discovered (%)")
    main.set_title("All policies", loc="left")
    zoom.set_title("Detail · policies with quality control", loc="left")
    for ax in (main, zoom):
        ax.set_xlabel("Injected artifacts accepted per episode")
        ax.grid(alpha=.20)
    fig.suptitle(f"Which policy performs best at {budget} calls?", x=.105, ha="left", weight="bold", fontsize=15)
    handles, labels = main.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, frameon=False, loc="lower center", bbox_to_anchor=(.50, .065))
    marker_note = "Bubble area is proportional to the mean number of repeat readings"
    if zeros:
        marker_note += " · ◇ zero repeats"
    fig.text(.50, .033, marker_note, ha="center", color="#476072", fontsize=9)
    fig.subplots_adjust(left=.10, right=.985, bottom=.32, top=.80, wspace=.20)
    _save(fig, output, "policy_bubbles")
    plt.close(fig)


def make_budget_figures(output):
    """Render two presentation figures from the final 200-call exploratory logs."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    budget = manifest["budget"]
    if budget != 200 or manifest.get("novelty_objective") != "opening":
        raise ValueError("Use the full opening-targeted benchmark for these comparisons")

    grouped = defaultdict(list)
    for row in read_csv(output / "episodes.csv"):
        if row["scenario"] == "mixed" and row["policy"] in BUDGET_POLICIES:
            grouped[row["policy"]].append(row)
    cohort = {(preset, str(seed)) for preset in manifest["folds"] for seed in manifest["seeds"]}
    stats = {}
    for policy in BUDGET_POLICIES:
        rows = grouped[policy]
        if len(rows) != len(cohort) or {(r["preset"], r["seed"]) for r in rows} != cohort:
            raise ValueError(f"Incomplete paired episodes for {policy}")
        stats[policy] = tuple(np.mean([float(r[key]) for r in rows]) * scale for key, scale in (
            ("accepted_artifacts", 1), ("fraction_discovered", 100), ("repeat_calls", 1),
        ))

    curves = {policy: defaultdict(list) for policy in ("gp_qc", "gp_selective")}
    for row in read_csv(output / "calls.csv.gz"):
        policy = row["policy"]
        if policy in curves and row["scenario"] == "mixed":
            trajectory = curves[policy][row["preset"], row["seed"]]
            if int(row["call"]) != len(trajectory) + 1:
                raise ValueError(f"Out-of-order measurement in {policy}")
            trajectory.append(float(row["fraction_found"]))
    averaged = {}
    for policy, trajectories in curves.items():
        if set(trajectories) != cohort or any(len(line) != budget for line in trajectories.values()):
            raise ValueError(f"Incomplete paired trajectories for {policy}")
        averaged[policy] = np.r_[0.0, 100 * np.mean(list(trajectories.values()), axis=0)]
        if not np.isclose(averaged[policy][-1], stats[policy][1]):
            raise ValueError(f"Final discovery rates disagree for {policy}")

    plt = _plot_setup()
    pivotal_call = budget // 2
    _budget_curve(plt, output, averaged, budget, pivotal_call)
    _budget_bubbles(plt, output, stats, budget)
    return {"budget": budget, "benchmark_means": stats,
            "midpoint_discovery": averaged["gp_selective"][pivotal_call],
            "final_discovery": averaged["gp_selective"][-1]}


def _curve_figure(plt, output, manifest, curves):
    presets = list(manifest["folds"])
    scenarios = manifest["scenarios"]
    fig, axes = plt.subplots(len(scenarios), len(presets), squeeze=False, sharex=True, sharey=True,
                             figsize=(4.5 * len(presets), 2.7 * len(scenarios) + 0.8))
    plotted = ("random", "gp_naive", "gp_roughness", "gp_qc", "gp_threshold_repeat", "gp_selective")
    for j, scenario in enumerate(scenarios):
        for i, preset in enumerate(presets):
            ax = axes[j, i]
            for policy in plotted:
                population = list(curves[preset, scenario, policy].values())
                if not population:
                    continue
                y = np.array(population)
                x = np.arange(y.shape[1] + 1)
                mean = np.r_[0, y.mean(axis=0)]
                ax.step(x, mean, where="post", color=PALETTE[policy],
                        lw=2.2 if policy == "gp_selective" else 1.4, label=POLICY_LABELS[policy])
                if len(y) > 1 and policy == "gp_selective":
                    lo, hi = np.quantile(y, [0.25, 0.75], axis=0)
                    ax.fill_between(x, np.r_[0, lo], np.r_[0, hi], step="post",
                                    color=PALETTE[policy], alpha=0.13, linewidth=0)
            if j == 0:
                ax.set_title(preset.replace("PTO_BEPS_", "PTO · ").replace("d", "."))
            if i == 0:
                ax.set_ylabel(SCENARIO_LABELS[scenario] + "\nFraction discovered")
            if j == len(scenarios) - 1:
                ax.set_xlabel("Spectroscopy calls")
            ax.grid(axis="y", alpha=.22)
            ax.set_ylim(-.01, 1.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=min(3, len(handles)), frameon=False,
               bbox_to_anchor=(0.5, -0.025))
    fig.suptitle("Discovery under equal measurement budgets", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0.052, 1, .97))
    _save(fig, output, "discovery")
    plt.close(fig)


def _summary_figure(plt, output, manifest, episodes):
    scenarios = manifest["scenarios"]
    methods = tuple(PALETTE)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4 * len(scenarios), 4.1), squeeze=False, sharey=True)
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        for i, method in enumerate(methods):
            rows = [r for r in episodes if r["scenario"] == scenario and r["policy"] == method]
            x = np.mean([float(r["accepted_artifacts"]) for r in rows])
            y = np.mean([float(r["discovery_auc"]) for r in rows])
            ax.scatter(x, y, s=85, c=PALETTE[method], marker="D" if method == "image2" else "o",
                       edgecolor="white", linewidth=.9, label=POLICY_LABELS[method], zorder=3 + i)
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xlabel("Injected readings accepted per episode")
        ax.set_xlim(-0.35, None)
        ax.set_ylim(-.015, max(0.05, ax.get_ylim()[1]))
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Mean discovery AUC")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=min(4, len(handles)), frameon=False)
    fig.suptitle("Discovery and quality-control trade-off", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, .14, 1, .92))
    _save(fig, output, "tradeoff")
    plt.close(fig)


def _trajectory(plt, output, scene, actions):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))
    axes[0].imshow(scene.topography, cmap="gray", interpolation="nearest")
    axes[0].contour(scene.regions > 0, levels=[.5], colors=["#4fd9b3"], linewidths=1.4)
    axes[0].set_title("Topography with evaluator-only boundaries")
    r = [int(row["row"]) for row in actions]
    c = [int(row["col"]) for row in actions]
    axes[0].plot(c, r, color="#d7e2f0", lw=.6, alpha=.57)
    axes[0].scatter(c, r, s=9, c=np.arange(len(actions)), cmap="plasma", linewidths=0)
    assigned = {}
    for row in actions:
        x, y = int(row["col"]), int(row["row"])
        color = {"novelty": "#25ce9b", "artifact": "#ff9060",
                 "inconclusive": "#e9cd6d", "valid": "#7eb1f0"}[row["decision"]]
        assigned[(x, y)] = (color, row["decision"], row["new_discovery"] == "True")
    axes[1].imshow(scene.topography, cmap="gray", interpolation="nearest")
    axes[1].contour(scene.regions > 0, levels=[.5], colors=["#4fd9b3"], linewidths=1.2, alpha=.6)
    for (x, y), (color, decision, discovered) in assigned.items():
        axes[1].scatter(x, y, s=45 if discovered else 14, marker="*" if discovered else "o",
                        color=color, edgecolor="#172b3e", linewidth=.5)
    axes[1].set_title("Final decision at each visited pixel")
    for ax in axes:
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
    fig.suptitle(f"Fixed example · {scene.name.replace('PTO_BEPS_', 'PTO ')} · mixed · seed 314",
                 fontsize=14, weight="bold")
    fig.tight_layout()
    _save(fig, output, "trajectory")
    plt.close(fig)


def _write_summary(output, manifest, episodes, quality):
    lines = [
        "# Benchmark results", "",
        f"Profile **{manifest['profile']}** · {manifest['budget']} calls per episode · "
        f"{len(manifest['seeds'])} seed(s) per preset and scenario", "",
        "Discovery AUC is the mean fraction of reference regions discovered after calls 1 through the budget. "
        "An injected reading never counts as a true discovery, even inside a reference region.", "",
        "| Scenario | Policy | AUC | Final fraction | Accepted injections | Repeats | Valid repeats |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if manifest.get("post_hoc_opening_study"):
        lines[2:2] = [
            "**Exploratory follow-up.** After the generic score missed candidate regions on two presets, "
            "this run replaced the unsupervised distance with a one-sided utility derived from openings "
            "at three voltages. It is closer to the evaluator definition and was evaluated on the same "
            "recordings. These results do not constitute independent confirmation.", "",
        ]
    for scenario in manifest["scenarios"]:
        for method, label in POLICY_LABELS.items():
            group = [r for r in episodes if r["scenario"] == scenario and r["policy"] == method]
            fields = ("discovery_auc", "fraction_discovered", "accepted_artifacts",
                      "repeat_calls", "repeat_valid_calls")
            stats = [np.mean([float(row[key]) for row in group]) for key in fields]
            lines.append(f"| {SCENARIO_LABELS[scenario]} | {label} | {stats[0]:.3f} | {stats[1]:.3f} | "
                         f"{stats[2]:.2f} | {stats[3]:.2f} | {stats[4]:.2f} |")
    lines.extend(["", "## Held-out matched readings", "",
                  "Average precision and Brier scores reweight the counterfactual panel to 10% injection prevalence.", "",
                  "| Preset | Injected family | Average precision | ROC AUC | Valid retention |",
                  "|---|---|---:|---:|---:|"])
    for r in quality:
        lines.append(f"| {r['preset']} | {r['family']} | {float(r['average_precision']):.3f} | "
                     f"{float(r['roc_auc']):.3f} | {float(r['valid_reading_retention']):.3f} |")
    lines.extend(["", "Paired intervals and per-preset effects are in `paired_differences.csv`. They describe "
                  "seed-to-seed variation conditional on the recorded presets. A one-seed smoke run omits intervals."])
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_report(output, scenes):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    episodes = list(read_csv(output / "episodes.csv"))
    quality = list(read_csv(output / "quality_metrics.csv"))
    curves = defaultdict(lambda: defaultdict(list))
    demo = []
    first = next(iter(manifest["folds"]))
    for r in read_csv(output / "calls.csv.gz"):
        key = (r["preset"], r["scenario"], r["policy"])
        if r["fraction_found"]:
            curves[key][int(r["seed"])].append(float(r["fraction_found"]))
        if key == (first, "mixed", "gp_selective") and r["seed"] == "314":
            demo.append(r)
    plt = _plot_setup()
    _curve_figure(plt, output, manifest, curves)
    _summary_figure(plt, output, manifest, episodes)
    if demo:
        _trajectory(plt, output, scenes[first], demo)
    _write_summary(output, manifest, episodes, quality)
