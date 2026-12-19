"""Figures and tabular results for the superpixel ablations."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from skimage.segmentation import find_boundaries

from .benchmark import _write_rows
from .group_sampling import NEIGHBOR, REPLICATE, partition
from .report import _plot_setup, _save, read_csv
from .superpixel_study import ARMS, CHECK_ARMS, COVERAGE_ARMS


def _summaries(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["scenario"], row["policy"]].append(row)
    means = []
    for (scenario, arm), rows in groups.items():
        entry = {"scenario": scenario, "policy": arm, "episodes": len(rows)}
        for key in ("discovery_auc", "fraction_discovered", "accepted_artifacts", "false_nominations",
                    "regions_reached", "regions_retained", "acquisition_groups_visited",
                    "check_neighbor_calls", "check_repeat_calls", *[k for k in rows[0] if k.startswith("discovered_at_")]):
            finite = [float(row[key]) for row in rows if row[key] != ""]
            entry[key] = float(np.mean(finite)) if finite else None
        means.append(entry)
    return means


def _followup_means(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["scenario"], row["policy"]].append(row)
    report = []
    for (scenario, arm), rows in groups.items():
        for name in ("neighbor", "repeat"):
            prefix = f"check_{name}_"
            calls = sum(int(r[prefix + "calls"]) for r in rows)
            if not calls:
                continue
            entry = {"scenario": scenario, "policy": arm, "action": name, "measured_checks": calls}
            entry.update({key.removeprefix(prefix): sum(int(r[key]) for r in rows)
                          for key in rows[0] if key.startswith(prefix) and key != prefix + "calls"})
            report.append(entry)
    return report


def _overlay(ax, scene, groups):
    ax.imshow(scene.topography, cmap="gray")
    boundary = find_boundaries(groups, mode="inner")
    ax.imshow(np.ma.masked_where(~boundary, boundary), cmap="cool", vmin=0, vmax=1, alpha=.48)
    ax.set(xlabel="Column", ylabel="Row")


def _allocation(plt, output, scene, actions, has_followups):
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.9), layout="constrained")
    grid = partition(scene.topography, "blocks", 64)
    slico = partition(scene.topography, "slico", 64)
    _overlay(axes[0], scene, grid)
    axes[0].set_title("Regular blocks")
    _overlay(axes[1], scene, slico)
    axes[1].set_title("SLICO on the same topography")
    _overlay(axes[2], scene, slico)
    ax = axes[2]
    by_call = {row["call"]: row for row in actions}
    ax.scatter([int(row["col"]) for row in actions], [int(row["row"]) for row in actions],
               color="white", alpha=.42, s=6, label="Exploration")
    for kind, color, label in ((NEIGHBOR, "#ffd755", "Neighbor"), (REPLICATE, "#62e0e8", "Repeat")):
        rows = [row for row in actions if row["strategy"] == kind]
        for row in rows:
            source = by_call[row["source_call"]]
            if kind == NEIGHBOR:
                ax.plot([int(source["col"]), int(row["col"])], [int(source["row"]), int(row["row"])],
                        color=color, lw=1)
        if rows:
            ax.scatter([int(row["col"]) for row in rows], [int(row["row"]) for row in rows],
                       s=24, facecolors="none", edgecolors=color, linewidth=.9, label=label)
    ax.set_title("Matched replay · both checks" if has_followups else "Matched replay · sampled positions")
    ax.legend(fontsize=7, loc="lower right", framealpha=.92)
    fig.suptitle(f"Topographic groups guide where to measure · {scene.name}", fontsize=13, weight="bold")
    _save(fig, output, "superpixel_allocation")
    plt.close(fig)


def _performance(plt, output, traces, followups, budget, profile):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.3, 4.3), layout="constrained")
    plotted, labels, focus_arm = {
        "coverage": (tuple(COVERAGE_ARMS), COVERAGE_ARMS, None),
        "checks": (("gp_qc", "blocks_quota", "slico_quota", "slico_quota_neighbor", "slico_quota_repeat",
                    "slico_quota_both"), CHECK_ARMS, "slico_quota_both"),
    }.get(profile, (("gp_qc", "blocks_gp", "slico_gp", "slico_neighbor", "slico_repeat", "slico_both"), ARMS, "slico_both"))
    colors = ("#315e9b", "#ad7446", "#0b7957", "#9d6fb4", "#cf9a22", "#235044")
    for arm, color in zip(plotted, colors, strict=True):
        array = np.asarray(list(traces[arm].values()))
        y = np.r_[0, array.mean(axis=0) * 100]
        ax.step(np.arange(budget + 1), y, where="post", color=color, lw=1.6, label=labels[arm][0])
    ax.set(title="Mixed faults · all checks count toward the budget", xlabel="Spectroscopy calls",
           ylabel="Distinct opening-reference regions discovered (%)")
    ax.legend(frameon=False, fontsize=7)
    focus = [r for r in followups if r["scenario"] == "mixed" and r["policy"] == focus_arm]
    if focus:
        bottom = np.zeros(len(focus))
        for key, title, color in (("corroborated", "Corroborated", "#218566"),
                                 ("different", "Different", "#c78940"), ("inconclusive", "Inconclusive", "#7a8695"),
                                 ("recovered_candidate", "Recovered candidate", "#5f73c5"),
                                 ("recovered_common", "Recovered common", "#a39dba")):
            values = np.array([100 * r[key] / r["measured_checks"] for r in focus])
            bx.bar([f"{r['action']}\n(n={r['measured_checks']})" for r in focus], values,
                   bottom=bottom, color=color, label=title, width=.56)
            bottom += values
        handles, labels = bx.get_legend_handles_labels()
        bx.legend(handles, labels, frameon=False, fontsize=7, loc="upper center",
                  bbox_to_anchor=(.5, -.14), ncol=3)
    elif profile == "coverage":
        completion = [100 * np.mean([line[-1] for line in traces[arm].values()]) for arm in plotted]
        ticks = np.arange(len(plotted))
        bx.barh(ticks, completion, color=colors)
        bx.set_yticks(ticks, ["GP", "Blocks", "SLICO", "SLICO soft", "SLICO coverage", "Blocks coverage"])
        bx.set(title="Same 200-call budget", xlabel="Final reference regions found (%)")
        bx.invert_yaxis()
    else:
        bx.text(.5, .5, "No follow-up triggered in this run", ha="center", transform=bx.transAxes)
    if profile != "coverage":
        bx.set(title="Different questions · different outcomes", ylabel="Fraction of measured checks (%)", ylim=(0, 100))
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    _save(fig, output, "superpixel_comparison")
    plt.close(fig)


def make_superpixel_report(output, scenes, manifest):
    output = Path(output)
    episodes = list(read_csv(output / "episodes.csv"))
    means = _summaries(episodes)
    checks = _followup_means(episodes)
    coverage = manifest.get("post_hoc_coverage_sensitivity", False)
    check_profile = manifest.get("post_hoc_coverage_followups", False)
    labels = CHECK_ARMS if check_profile else COVERAGE_ARMS if coverage else ARMS
    _write_rows(output / "means.csv", means)
    if checks:
        _write_rows(output / "followups.csv", checks)
    first = next(iter(manifest["folds"]))
    seed = str(manifest["seeds"][0])
    traces = defaultdict(lambda: defaultdict(list))
    example = []
    example_policy = {"coverage": "slico_quota", "checks": "slico_quota_both"}.get(manifest["profile"], "slico_both")
    sensitivity = defaultdict(list)
    for row in read_csv(output / "calls.csv.gz"):
        if row["strategy"] in {NEIGHBOR, REPLICATE}:
            comparable_rarity = row["followup_error"] and row["decision"] == "novelty"
            sensitivity[row["scenario"], row["policy"], row["strategy"]].append(
                float(row["followup_error"]) if comparable_rarity else np.inf
            )
        if row["scenario"] != "mixed":
            continue
        traces[row["policy"]][row["preset"], row["seed"]].append(float(row["fraction_found"]))
        if (row["preset"], row["seed"], row["policy"]) == (first, seed, example_policy):
            example.append(row)
    plt = _plot_setup()
    _allocation(plt, output, scenes[first], example,
                any(row["strategy"] in {NEIGHBOR, REPLICATE} for row in example))
    _performance(plt, output, traces, checks, manifest["budget"], manifest["profile"])
    if sensitivity:
        rows = []
        for (scenario, arm, action), values in sorted(sensitivity.items()):
            errors = np.asarray(values)
            for tolerance in (.10, .15, .20, .25, .30):
                rows.append({"scenario": scenario, "policy": arm, "action": action, "tolerance": tolerance,
                             "checks": len(values), "corroborated": int(np.sum(errors <= tolerance))})
        _write_rows(output / "confirmation_sensitivity.csv", rows)
    mixed = {r["policy"]: r for r in means if r["scenario"] == "mixed"}
    checkpoints = [key for key in next(iter(mixed.values())) if key.startswith("discovered_at_")]
    headings = ["Policy", "Discovery AUC", "Final fraction", "Accepted artifacts",
                *(f"Regions at {key.rsplit('_', 1)[-1]}" for key in checkpoints), "Neighbor calls", "Repeats"]
    lines = [
        "# Topography-stratified active acquisition", "",
        "This study uses existing PTO maps and new replay seeds. It uses topography alone before spectroscopy.",
        "Regular blocks isolate the effect of segmentation geometry; random within-group selection isolates the GP choice.",
        "Same-group neighbors test spatial corroboration. Same-pixel repeats test simulated reproducibility or help resolve an inconclusive reading.",
        "", "## Mixed faults", "",
        "| " + " | ".join(headings) + " |", "|" + "---|" + "---:|" * (len(headings) - 1),
    ]
    for arm, row in mixed.items():
        values = [labels[arm][0], f"{row['discovery_auc']:.3f}", f"{row['fraction_discovered']:.1%}",
                  f"{row['accepted_artifacts']:.2f}", *(f"{row[k]:.2f}" for k in checkpoints),
                  f"{row['check_neighbor_calls']:.2f}", f"{row['check_repeat_calls']:.2f}"]
        lines.append("| " + " | ".join(values) + " |")
    contrasts = (
        (("slico_soft", "gp_qc"), ("slico_quota", "gp_qc"), ("slico_quota", "blocks_quota"))
        if coverage else (("slico_gp", "gp_qc"), ("slico_neighbor", "slico_gp"),
                          ("slico_repeat", "slico_gp"), ("slico_both", "slico_gp"))
    )
    if check_profile:
        contrasts = (("slico_quota_neighbor", "slico_quota"), ("slico_quota_repeat", "slico_quota"),
                     ("slico_quota_both", "slico_quota"), ("blocks_quota_both", "blocks_quota"))
    changes = {
        name: {"auc_delta": float(mixed[name]["discovery_auc"] - mixed[base]["discovery_auc"]),
               "accepted_artifact_delta": float(mixed[name]["accepted_artifacts"] - mixed[base]["accepted_artifacts"])}
        for name, base in contrasts
    }
    lines.extend(["", "## Interpretation", "",
                  "Claims about physical reproducibility require real repeated measurements. "
                  "Matching inside a superpixel does not establish that all its pixels are equivalent.",
                  "See paired_differences.csv for comparisons by preset and scenario, segment_diagnostics.csv "
                  "for within/across-group variation, and followups.csv for the audited action outcomes.",
                  "The sensitivity table changes only the displayed evidence label; those thresholds do not "
                  "change the acquisition trajectory or its discovery metric."])
    if coverage:
        lines[2:2] = ["**Exploratory coverage sensitivity.** This run was designed after examining the principal "
                      "study. It uses new seeds on the same maps.", ""]
        lines[-5:] = [
            "", "## Interpretation", "",
            "This run isolates how strongly the group governs allocation. All policies use the same quality "
            "gate and forego follow-up checks. See paired_differences.csv for effects by preset and scenario.",
        ]
    if check_profile:
        lines[2:2] = ["**Exploratory confirmation check.** This paired run tests neighbor and repeated readings "
                      "when groups only guide coverage turns; its seeds were unused in the previous runs.", ""]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "primary_deltas.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
