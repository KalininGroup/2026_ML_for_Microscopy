"""Selection gates and figures for the simulator-only revision."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .benchmark import _write_rows
from .report import _plot_setup, _save, read_csv
from .simulator import ControlledMicroscope, persistent_mask


REPEAT_ARMS = {
    "gp_qc": (),
    "gp_revised_qc": ("gp_revised_threshold", "gp_revised_selective"),
    "gp_diverse": ("gp_diverse_threshold", "gp_diverse_selective"),
    "maximin": (),
}
SELECTION_KEYS = ("discovery_auc", "fraction_discovered", "accepted_artifacts", "repeat_calls")


def _means(episodes, scenario):
    groups = defaultdict(list)
    for row in episodes:
        if row["scenario"] == scenario:
            groups[row["policy"]].append(row)
    return {policy: {key: float(np.mean([float(r[key]) for r in rows])) for key in SELECTION_KEYS}
            for policy, rows in groups.items()}


def _gate(episodes, metrics):
    mixed = _means(episodes, "mixed")
    original = mixed["gp_qc"]
    candidate = [p for p in REPEAT_ARMS if (
        mixed[p]["discovery_auc"] > original["discovery_auc"] and mixed[p]["accepted_artifacts"] <= 1.5
    )]
    acquisition = max(candidate, key=lambda p: mixed[p]["discovery_auc"], default="gp_qc")
    baseline = mixed[acquisition]
    repeat = [p for p in REPEAT_ARMS[acquisition] if (
        mixed[p]["discovery_auc"] > baseline["discovery_auc"] and mixed[p]["accepted_artifacts"] <= 1.5
        and mixed[p]["fraction_discovered"] >= baseline["fraction_discovered"]
    )]
    deployed = max(repeat, key=lambda p: mixed[p]["discovery_auc"], default=acquisition)
    index = {(r["preset"], r["family"], r["quality_version"]): r for r in metrics}
    checks = []
    for preset, family, version in index:
        if version != "drift-aware" or family not in {"drift_step", "drift_smooth"}:
            continue
        old = index[preset, family, "previous"]
        new = index[preset, family, version]
        loss = float(old["valid_reading_retention"]) - float(new["valid_reading_retention"])
        accepted = float(new["artifact_accepted_rate"])
        checks.append({
            "preset": preset, "family": family, "old_accepted": float(old["artifact_accepted_rate"]),
            "accepted": accepted, "retention_loss": loss, "passed": accepted <= .60 and loss <= .05,
            "old_candidate_retention": float(old["candidate_retention"]),
            "candidate_retention": float(new["candidate_retention"]),
        })
    return {"acquisition": acquisition, "default_policy": deployed,
            "repeat_promoted": deployed != acquisition, "mixed": mixed, "blind_drift_gate": checks}


def _demonstration(plt, output, episodes, chosen, scenes):
    """Select the first episode with all three decisions, then replay its actual readings."""
    case_order = {(r["preset"], r["seed"]): i for i, r in enumerate(episodes)
                  if r["scenario"] == "mixed" and r["policy"] == chosen}
    buckets = defaultdict(dict)
    masks = {}
    for row in read_csv(output / "calls.csv.gz"):
        if row["scenario"] != "mixed" or row["policy"] != chosen:
            continue
        preset, seed = row["preset"], row["seed"]
        key = (preset, seed)
        if key not in masks:
            masks[key] = persistent_mask(scenes[preset].regions.shape, int(seed), preset)
        r, c = int(row["row"]), int(row["col"])
        label = None
        if row["new_discovery"] == "True":
            label = "Candidate nominated"
        elif (row["decision"] == "artifact" and row["artifact_family"] == "clipping"
              and masks[key][r, c]):
            label = "Persistent clipping rejected"
        elif row["decision"] == "inconclusive":
            label = "Inconclusive, held out"
        if label is not None:
            buckets[key].setdefault(label, row)
    order = ("Candidate nominated", "Persistent clipping rejected", "Inconclusive, held out")
    first = sorted(buckets, key=case_order.__getitem__)
    all_three = next((key for key in first if set(buckets[key]) == set(order)), None)
    examples = buckets[all_three] if all_three else {
        label: row for label in order
        if (row := next((buckets[key][label] for key in first if label in buckets[key]), None)) is not None
    }
    if not examples:
        return
    _write_rows(output / "demo_cases.csv", [{"example": name, **examples[name]} for name in order if name in examples])
    fig, axes = plt.subplots(1, len(examples), figsize=(3.65 * len(examples), 3.45),
                             squeeze=False, layout="constrained")
    colors = ("#087954", "#bb6943", "#86669d")
    for ax, name in zip(axes[0], (key for key in order if key in examples), strict=True):
        row = examples[name]
        timeline = []
        scope = ControlledMicroscope(row["preset"], "mixed", int(row["seed"]), timeline)
        r, c = int(row["row"]), int(row["col"])
        for _ in range(int(row["attempt"])):
            voltage, response = scope.spectroscopy(c, r, "px")
        native = scenes[row["preset"]].cube[r, c]
        ax.plot(voltage, native * 1000, color="#647681", lw=.8, alpha=.55, label="Recorded reference")
        ax.plot(voltage, response * 1000, color=colors[order.index(name)], lw=1.4, label="Observed")
        ax.set_title(name + "\n" + f"{row['preset'].rsplit('_', 1)[-1]} · call {row['call']} · seed {row['seed']}", fontsize=9)
        ax.set_xlabel("Bias (V)")
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Response × 10³ (a.u.)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    _save(fig, output, "demo_decisions")
    plt.close(fig)


def make_revision_report(output, scenes):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    episodes = list(read_csv(output / "episodes.csv"))
    metrics = list(read_csv(output / "quality_metrics.csv"))
    selection = _gate(episodes, metrics)
    selection["publication_status"] = "smoke" if manifest["profile"] == "quick" else "simulator_replay"
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    labels = manifest["policies"]
    chosen = selection["default_policy"]
    groups = defaultdict(lambda: defaultdict(list))
    for row in read_csv(output / "calls.csv.gz"):
        if row["scenario"] == "mixed":
            groups[row["policy"]][row["preset"], row["seed"]].append(float(row["fraction_found"]))
    plt = _plot_setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    policies = dict.fromkeys((chosen, "gp_qc", "gp_diverse", "gp_naive"))
    for policy, color in zip(policies, ("#087954", "#3574ab", "#86669d", "#bb6943")):
        curves = np.array(list(groups[policy].values()))
        means = np.r_[0, curves.mean(axis=0)]
        axes[0].step(np.arange(len(means)), means * 100, where="post", color=color,
                     label=labels[policy], linewidth=2.3 if policy == chosen else 1.4)
    axes[0].set(title="PTO · mixed faults at equal cost", xlabel="Spectroscopy calls",
                ylabel="Distinct reference regions discovered (%)")
    axes[0].legend(frameon=False, fontsize=7)
    checks = selection["blind_drift_gate"]
    previous = [100 * r["old_accepted"] for r in checks]
    revised = [100 * r["accepted"] for r in checks]
    x = np.arange(len(checks))
    axes[1].bar(x - .18, previous, width=.36, color="#bb6943", label="Previous QC")
    axes[1].bar(x + .18, revised, width=.36, color="#087954", label="Drift-aware QC")
    axes[1].axhline(60, color="#455867", linestyle=":", label="Internal target")
    axes[1].set_xticks(x, [r["preset"].rsplit("_", 1)[-1] + "\n" + r["family"].split("_")[-1] for r in checks])
    axes[1].set(title="Unseen drift · fixed panel", ylabel="Corrupted readings accepted (%)", ylim=(0, 107))
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    for ax in axes:
        ax.grid(axis="y", alpha=.20)
    _save(fig, output, "revision_comparison")
    plt.close(fig)
    _demonstration(plt, output, episodes, chosen, scenes)

    lines = [
        "# Simulator-only revision", "",
        f"Profile **{manifest['profile']}** · {manifest['budget']} calls · {len(episodes)} episodes", "",
        "All three maps informed prior development. New seeds probe new trajectories and injected failures "
        "within those maps.", "",
        f"Selected acquisition **{labels[selection['acquisition']]}**. "
        f"Default policy **{labels[chosen]}**.", "",
        "| Mixed faults | Discovery AUC | Final regions (%) | Accepted artifacts | Repeat calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for policy, metrics_row in selection["mixed"].items():
        lines.append(f"| {labels[policy]} | {metrics_row['discovery_auc']:.3f} | "
                     f"{100 * metrics_row['fraction_discovered']:.1f} | {metrics_row['accepted_artifacts']:.2f} | "
                     f"{metrics_row['repeat_calls']:.2f} |")
    lines.extend(["", "## Held-out drift", "", "| Preset · fault | Previous accepted | Revised accepted | Retention loss | Gate |",
                  "|---|---:|---:|---:|---|"])
    for check in checks:
        lines.append(f"| {check['preset']} · {check['family']} | {check['old_accepted']:.1%} | "
                     f"{check['accepted']:.1%} | {check['retention_loss']:+.1%} | "
                     f"{'Pass' if check['passed'] else 'Fail'} |")
    stage_fields = ("regions_reached", "regions_unmodified", "regions_retained", "regions_discovered")
    lines.extend(["", "## Mixed scenario · discovery funnel for the selected policy", "",
                  "| Preset | Reached | Unmodified | Retained | Nominated |",
                  "|---|---:|---:|---:|---:|"])
    for preset in manifest["folds"]:
        rows = [r for r in episodes if r["preset"] == preset and r["scenario"] == "mixed" and r["policy"] == chosen]
        values = [float(np.mean([float(r[k]) for r in rows])) for k in stage_fields]
        lines.append(f"| {preset} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines.extend(["", "The switching-center reference requires complete cycles and one midpoint crossing "
                  "on each branch. Readings outside either oracle require independent physical review.",
                  "", "The paired intervals describe seed-to-seed variation within each map. The frozen "
                  "configuration and switch-reference coverage are in the manifest."])
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
