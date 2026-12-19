"""Report test evidence and decide which kernel to use in each acquisition policy."""

import json
from pathlib import Path

from .kernel_study import LIMITS, METRICS, STRUCTURES, _eligible
from .kernels import BASELINE
from .report import _plot_setup, _save, read_csv


LABELS = {"gp_qc": "GP + QC", "slico_texture": "SLICO + texture + GP + QC"}
SCENARIOS = {"mixed": "Mixed faults", "replay": "Replay without injection", "drift_step_holdout": "Step drift",
             "drift_smooth_holdout": "Smooth drift", "drift_holdout": "Linear drift"}


def _compare(profiles, method, reference):
    guardrails, gains = [], []
    lower = None
    for profile in profiles:
        by_method = profile["means"]
        candidate, baseline = by_method[method], by_method[reference]
        guardrails.append(_eligible(candidate, baseline))
        gains.append(candidate["mixed"]["discovery_auc"] - baseline["mixed"]["discovery_auc"])
        if profile["manifest"]["profile"] == "full":
            row = profile["paired"]["mixed", method, reference, "discovery_auc"]
            lower = row["ci_low"]
    passes = all(guardrails) and all(gain > 0 for gain in gains) and lower is not None and lower > 0
    return {"promoted": passes, "guardrails_passed": guardrails, "delta_mixed_auc": gains, "full_ci_low": lower}


def _load(directory):
    means = {}
    for row in read_csv(directory / "means.csv"):
        values = {**row, **{m: float(row[m]) for m in METRICS}}
        means.setdefault(f"{row['structure']}/{row['role']}", {})[row["scenario"]] = values
    paired = {}
    for row in read_csv(directory / "paired_differences.csv"):
        key = row["scenario"], row["method"], row["baseline"], row["metric"]
        paired[key] = {m: float(row[m]) if row[m] else None for m in ("mean_delta", "ci_low", "ci_high")}
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return {"manifest": manifest, "means": means, "paired": paired}


def _development(directory, plt):
    ranking = list(read_csv(directory / "development_ranking.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained", sharey=True)
    for ax, (structure, title) in zip(axes, LABELS.items(), strict=True):
        rows = [row for row in ranking if row["structure"] == structure]
        for eligible, color, label in (("False", "#bb613d", "Outside limits"),
                                       ("True", "#267d69", "Within limits")):
            selected = [row for row in rows if row["eligible"] == eligible]
            ax.scatter([float(r["mixed_artifacts_per_100"]) for r in selected],
                       [float(r["score"]) for r in selected], label=label, color=color, alpha=.8)
        for row in (rows[0], next(r for r in rows if r["kernel"] == BASELINE)):
            x, y = float(row["mixed_artifacts_per_100"]), float(row["score"])
            ax.scatter(x, y, s=85, facecolors="none", edgecolors="#182b38", lw=1.25)
            align = "right" if x > sum(ax.get_xlim()) / 2 else "left"
            ax.annotate(row["kernel"], (x, y), xytext=(-6 if align == "right" else 6, 6),
                        textcoords="offset points", ha=align, fontsize=8)
        ax.set(title=title, xlabel="Accepted artifacts per 100 calls")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean discovery AUC at 100 and 160 calls")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Kernel selection under mixed faults", weight="bold")
    _save(fig, directory, "kernel_development")
    plt.close(fig)


def _test(directory, profiles, plt):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for ax, (metric, caption) in zip(axes, (("discovery_auc", "Δ discovery AUC"),
                                         ("artifacts_per_100", "Δ artifacts per 100 calls")), strict=True):
        labels = []
        for profile, color in zip(profiles, ("#256caa", "#267d69"), strict=True):
            for structure, label in LABELS.items():
                budget = profile["manifest"]["budget"]
                row = profile["paired"]["mixed", f"{structure}/selected", f"{structure}/reference", metric]
                y = len(labels)
                labels.append(f"{label} · {budget}")
                ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color, lw=2)
                ax.plot(row["mean_delta"], y, "o", color=color)
        ax.axvline(0., color="#717a83", ls=":")
        ax.set(xlabel=caption, yticks=range(len(labels)), yticklabels=labels)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    axes[1].tick_params(labelleft=False, left=False)
    fig.suptitle("Selected kernel relative to the original Matérn 5/2 · mixed faults", weight="bold")
    _save(fig, directory, "kernel_confirmation")
    plt.close(fig)


def _profile_report(directory, profile):
    manifest = profile["manifest"]
    text = ["# GP kernel comparison", "",
            f"{manifest['test_episodes']} test episodes, {manifest['budget']} calls per episode. "
            "GP + QC and SLICO with texture use the same QC and budget.", "",
            "| Scenario | Structure | Kernel | Role | AUC | Final regions | Accepted artifacts |",
            "|---|---|---|---|---:|---:|---:|"]
    for scenario in manifest["test_scenarios"]:
        for structure, label in LABELS.items():
            for role, description in (("reference", "Original"), ("selected", "Selected")):
                r = profile["means"][f"{structure}/{role}"][scenario]
                text.append(f"| {SCENARIOS[scenario]} | {label} | {r['kernel']} | {description} | "
                            f"{r['discovery_auc']:.3f} | {r['fraction_discovered']:.1%} | {r['accepted_artifacts']:.2f} |")
    text.extend(["", "Kernel selection used the development seeds. The test estimates apply to the three studied "
                 "PTO maps. The CSV intervals use paired seed resampling.", ""])
    (directory / "results.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


def finalize(full_directory, recheck_directory):
    full, recheck = Path(full_directory), Path(recheck_directory)
    profiles = [_load(full), _load(recheck)]
    locked = profiles[0]["manifest"]["selected"]
    if locked != profiles[1]["manifest"]["selected"]:
        raise ValueError("The recheck must evaluate the same kernels as the full test")
    decisions = {}
    for structure in STRUCTURES:
        test = _compare(profiles, f"{structure}/selected", f"{structure}/reference")
        role = "selected" if test["promoted"] else "reference"
        decisions[structure] = {"development_winner": locked[structure],
                                "kernel": locked[structure] if test["promoted"] else BASELINE, "role": role, **test}
    overall = _compare(profiles, f"slico_texture/{decisions['slico_texture']['role']}",
                       f"gp_qc/{decisions['gp_qc']['role']}")
    structure = "slico_texture" if overall["promoted"] else "gp_qc"
    result = {"structures": decisions, "recommended": {"structure": structure, "kernel": decisions[structure]["kernel"]},
              "slico_vs_gp": overall,
              "rule": "Positive mixed AUC delta at both budgets, full paired 95% interval above zero, "
                      "and the replay/drift AUC and artifact limits satisfied in both profiles.", "limits": LIMITS}
    (recheck / "recommendation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _profile_report(full, profiles[0])
    _profile_report(recheck, profiles[1])
    plt = _plot_setup()
    _development(full, plt)
    _test(recheck, profiles, plt)
    return result
