"""Evidence figures and summary for the locked adaptive replay."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from skimage.segmentation import find_boundaries

from .report import _plot_setup, _save, read_csv


LABELS = {
    "gp_qc": "GP + QC",
    "blocks": "Fixed blocks",
    "static": "Fixed SLICO",
    "texture": "SLICO + texture",
    "probe": "Watershed with probing",
    "adaptive_locked": "Selected adaptive policy",
}


def _curves(output, plt, manifest):
    groups = defaultdict(lambda: defaultdict(list))
    for row in read_csv(output / "calls.csv.gz"):
        if row["scenario"] == "mixed":
            groups[row["policy"]][row["preset"], row["seed"]].append(float(row["fraction_found"]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.1), layout="constrained")
    colors = ("#2968a1", "#a26b3c", "#6e7486", "#a664a2", "#c2922e", "#087954")
    for (arm, caption), color in zip(LABELS.items(), colors, strict=True):
        y = np.r_[0., 100 * np.mean(list(groups[arm].values()), axis=0)]
        ax.step(np.arange(len(y)), y, where="post", color=color, label=caption,
                lw=2.1 if arm in {"gp_qc", "adaptive_locked"} else 1.35)
    ax.set(title="Mixed faults · equal budgets", xlabel="Spectroscopy calls",
           ylabel="Reference regions discovered (%)")
    ax.legend(fontsize=7, frameon=False)
    comparisons = [row for row in read_csv(output / "paired_differences.csv")
                   if row["scenario"] == "mixed" and row["metric"] == "discovery_auc"
                   and row["method"] == "adaptive_locked" and row["baseline"] == "gp_qc"]
    for i, row in enumerate(comparisons):
        y = float(row["mean_delta"])
        if row["ci_low"]:
            bx.plot([float(row["ci_low"]), float(row["ci_high"])], [i, i],
                    c="#087954", lw=2, solid_capstyle="round")
        bx.plot(y, i, marker="o", c="#087954")
    bx.axvline(0, c="0.5", ls=":")
    bx.set_yticks(range(len(comparisons)), [r["preset"].replace("PTO_BEPS_", "") for r in comparisons])
    bx.set(title="Paired comparison by preset", xlabel="Δ AUC · adaptive − GP + QC")
    for a in (ax, bx):
        a.grid(axis="y", alpha=.23)
    fig.suptitle(f"Group refinement · {manifest['budget']} calls per policy", weight="bold")
    _save(fig, output, "adaptive_comparison")
    plt.close(fig)


def _partitions(output, plt, demo):
    scene, seed, before, after, trace = demo
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), layout="constrained")
    for ax, labels, title in zip(axes, (before, after), ("Initial SLICO", "Groups after acquisition"), strict=True):
        ax.imshow(scene.topography, cmap="gray")
        boundary = find_boundaries(labels, mode="inner")
        ax.imshow(np.ma.masked_where(~boundary, boundary), cmap="cool", vmin=0, vmax=1, alpha=.55)
        ax.set(title=title, xlabel="Column", ylabel="Row")
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    new_edges = find_boundaries(after, mode="inner") & ~find_boundaries(before, mode="inner")
    axes[1].imshow(np.ma.masked_where(~new_edges, new_edges), cmap=ListedColormap(["#43f1e3"]), alpha=.9)
    checked = [row for row in trace if row["partition_changed"]]
    updates = axes[1].scatter([row["col"] for row in checked], [row["row"] for row in checked], facecolors="none",
                             edgecolors="#ffde5a", lw=.9, s=30, label="Call that changed the groups")
    axes[1].legend(handles=[Patch(color="#43f1e3", label="New boundaries"), updates], fontsize=7, loc="lower right")
    fig.suptitle(f"{scene.name} · seed {seed} · {len(checked)} updates", weight="bold")
    _save(fig, output, "adaptive_partitions")
    plt.close(fig)


def make_adaptive_report(output, manifest, summary, demo):
    output = Path(output)
    plt = _plot_setup()
    _curves(output, plt, manifest)
    if demo is not None:
        _partitions(output, plt, demo)
    mixed = {row["policy"]: row for row in summary if row["scenario"] == "mixed"}
    static, gain, baseline = (mixed[arm] for arm in ("static", "adaptive_locked", "gp_qc"))
    better = (gain["discovery_auc"] > max(static["discovery_auc"], baseline["discovery_auc"])
              and gain["accepted_artifacts"] <= baseline["accepted_artifacts"])
    lines = [
        "# Spectral refinement of superpixels", "",
        f"Profile {manifest['profile']}. {manifest['development_episodes']} development episodes and "
        f"{manifest['test_episodes']} test episodes, with {manifest['budget']} calls per episode.", "",
        "The algorithm starts from topography and updates the groups using requested curves that pass QC. "
        "Reference masks are reserved for the evaluator. The protocol records the selection before held-out "
        "testing. The test uses new seeds on the three maps studied previously.", "",
        "| Test preset | Variant selected in development | Met the development criteria |",
        "|---|---|---|",
    ]
    for name, choice in manifest["selection"].items():
        label = manifest["arms"][choice["chosen"]]["label"]
        lines.append(f"| {name} | {label} | {'Yes' if choice['eligible'] else 'No (exploratory variant)'} |")
    lines.extend(["", "## Mixed faults · locked test", "",
                  "| Policy | AUC | Final regions | Accepted artifacts | Probes | Updates |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm, row in mixed.items():
        lines.append(f"| {LABELS[arm]} | {row['discovery_auc']:.3f} | {row['fraction_discovered']:.1%} | "
                     f"{row['accepted_artifacts']:.2f} | {row['boundary_probes']:.2f} | {row['partition_changes']:.2f} |")
    lines.extend(["", "## Decision", "",
                  ("The selected variant achieved higher mean AUC than both baselines under mixed faults "
                   "and met the GP artifact limit. Effects vary by preset and scenario."
                   if better else "GP + QC stays the default. The selected variant fell short of the combined "
                   "requirement to beat both GP + QC and fixed SLICO on mean AUC while meeting the GP artifact limit."),
                  "", "The call log distinguishes SLICO updates, watershed splits, probes, quality failures, "
                  "and confirmations. The analysis measures discovery of replay reference regions. "
                  "Validation on new specimens is still needed."])
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
