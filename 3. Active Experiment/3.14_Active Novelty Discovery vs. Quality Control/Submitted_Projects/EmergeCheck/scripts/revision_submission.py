"""Generate the simulator-only competition brief and pitch from one revision run."""

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from micnovelty.report import read_csv
from scripts.build_submission import (
    GREEN, INK, MUTED, PAGE, RUST, _axes_style, _frame, _title, badge, paragraph,
)


def _mixed_curves(results, policies, budget):
    sums = {policy: np.zeros(budget) for policy in policies}
    counts = {policy: 0 for policy in policies}
    for row in read_csv(results / "calls.csv.gz"):
        policy = row["policy"]
        if row["scenario"] == "mixed" and policy in sums:
            index = int(row["call"]) - 1
            sums[policy][index] += float(row["fraction_found"])
            counts[policy] += index == 0
    return {policy: np.r_[0., 100 * values / counts[policy]] for policy, values in sums.items()}


def _discovery_axes(ax, lines, labels):
    for (policy, values), color, style in zip(lines.items(), (GREEN, "#3269a2", RUST), ("-", "--", ":")):
        ax.step(np.arange(len(values)), values, style, where="post", color=color, lw=2.1,
                label=labels[policy])
    ax.set_xlabel("Spectroscopy calls", color=INK)
    ax.set_ylabel("Distinct reference regions found (%)", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _axes_style(ax)


def _drift_axes(ax, checks):
    ticks = np.arange(len(checks))
    ax.bar(ticks - .18, [100 * row["old_accepted"] for row in checks], width=.36,
           color=RUST, label="Previous QC")
    ax.bar(ticks + .18, [100 * row["accepted"] for row in checks], width=.36,
           color=GREEN, label="Drift-aware QC")
    ax.axhline(60, color=MUTED, ls=":", label="Internal target")
    ax.set_ylim(0, 104)
    ax.set_xticks(ticks, [
        row["preset"].rsplit("_", 1)[-1].replace("d", ".") + "\n" + row["family"].split("_")[-1]
        for row in checks
    ], fontsize=8)
    ax.set_ylabel("Corrupted readings accepted (%)", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _axes_style(ax)


def _pitch(directory, frames, lines, manifest, selection):
    labels = manifest["policies"]
    chosen = selection["default_policy"]
    selected = selection["mixed"][chosen]
    baseline = selection["mixed"]["gp_naive"]
    checks = selection["blind_drift_gate"]
    hits = sum(check["passed"] for check in checks)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "When does an outlier merit a repeat?",
           "Recorded BEPS · actual decisions from the simulator", video=True, slide=1)
    plotted = fig.add_axes([.07, .15, .86, .57])
    plotted.imshow(plt.imread(directory / "demo_decisions.png"))
    plotted.axis("off")
    _frame(fig, frames, 1)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "Trust the reading. Choose where to go.",
           "Each repeat competes with a measurement at a new position.", video=True, slide=2)
    for i, (label, body) in enumerate((
        ("Quality", "Compare the two voltage branches and look for a shared shift between cycles."),
        ("Novelty", "Nominate unusual responses and track distinct spatial regions."),
        ("Acquisition", "Use the GP to explore and test whether downweighting already nominated neighborhoods helps."),
    )):
        x = .07 + .30 * i
        paragraph(fig, x, .62, label, size=24, width=16, color=GREEN, weight="bold")
        paragraph(fig, x, .49, body, size=17, width=25)
    fig.text(.07, .19, "Fixed budget · 200 spectroscopy calls per episode", color=MUTED, fontsize=20)
    _frame(fig, frames, 2)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "Discovery and quality under the same budget",
           "Mixed faults · three PTO maps · 20 paired seeds per map", video=True, slide=3)
    _discovery_axes(fig.add_axes([.09, .17, .55, .5]), lines, labels)
    badge(fig, .71, .48, .22, f"{baseline['accepted_artifacts']:.2f}",
          "injections accepted · no QC", video=True)
    badge(fig, .71, .29, .22, f"{selected['accepted_artifacts']:.2f}",
          "injections accepted · selected", video=True)
    _frame(fig, frames, 3)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "A held-out family can still fool the gate",
           "Step and smooth drift were held out of training", video=True, slide=4)
    _drift_axes(fig.add_axes([.09, .20, .57, .47]), checks)
    paragraph(fig, .71, .61, f"{hits} of {len(checks)}", size=30, width=17, color=GREEN, weight="bold")
    paragraph(fig, .71, .49, "Preset and fault combinations met both the acceptance and retention targets.",
              size=16, width=27)
    paragraph(fig, .71, .29, "Candidate regions are replay references. Their physical mechanism requires separate evidence.",
              size=14, width=29, color=MUTED)
    _frame(fig, frames, 4)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "Every call can be audited", "Run the official simulator benchmark and inspect every decision.",
           video=True, slide=5)
    paragraph(fig, .07, .61, "Default policy selected by the replay criteria", size=21, width=56, color=MUTED)
    paragraph(fig, .07, .51, labels[chosen], size=30, width=45, color=GREEN, weight="bold")
    paragraph(fig, .07, .37, "The submission includes per-map comparisons, a second switching-center reference "
              "and a complete measurement ledger.", size=17, width=72)
    fig.text(.07, .21, "python -m micnovelty benchmark --profile full --revision --workers 4",
             fontsize=15, family="monospace", color=GREEN)
    _frame(fig, frames, 5)


def build_revision(directory, output, frames=None):
    directory, output = Path(directory), Path(output)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    if selection["publication_status"] != "simulator_replay":
        raise ValueError("Use the full simulator revision for the submission")
    labels = manifest["policies"]
    chosen = selection["default_policy"]
    mixed = selection["mixed"]
    selected, naive, previous = (mixed[p] for p in (chosen, "gp_naive", "gp_qc"))
    checks = selection["blind_drift_gate"]
    hits = sum(check["passed"] for check in checks)
    episode_count = len(list(read_csv(directory / "episodes.csv")))
    lines = _mixed_curves(directory, dict.fromkeys((chosen, "gp_qc", "gp_naive")), manifest["budget"])
    with PdfPages(output / "research_summary.pdf", metadata={"Title": "Novelty or corrupt measurement?"}) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAGE)
        _title(fig, "Novelty or corrupt measurement?", "Simulator-only submission · active discovery in recorded BEPS")
        badge(fig, .068, .682, .253, f"{episode_count:,}", "episodes with shared scenarios")
        badge(fig, .365, .682, .253, "200", "calls per episode")
        badge(fig, .662, .682, .253, f"{selected['accepted_artifacts']:.2f}", "injections accepted · mixed")
        paragraph(fig, .065, .635, "An autonomous microscope pays for every spectroscopy call. We separate "
                  "measurement quality from physical rarity, and test whether to confirm an ambiguous reading "
                  "or to explore another region within the same budget.", width=85)
        paragraph(fig, .065, .541, "The paired replay holds out one PTO map from fitting at a time. New seeds "
                  "vary the trajectory and artificial faults across three previously studied maps. Every stage "
                  "is logged, from first contact with a reference region to its first valid nomination.", width=85)
        comparison = (
            f"{previous['discovery_auc']:.3f} for the previous quality gate and " if chosen != "gp_qc" else ""
        )
        paragraph(fig, .065, .433, f"Selected policy: {labels[chosen]}. In the mixed scenario it reached "
                  f"{selected['discovery_auc']:.3f} discovery AUC, compared with "
                  f"{comparison}{naive['discovery_auc']:.3f} without QC. "
                  f"The selected policy accepted {selected['accepted_artifacts']:.2f} injected readings per episode, "
                  f"versus {naive['accepted_artifacts']:.2f} without QC.", width=85)
        _discovery_axes(fig.add_axes([.14, .11, .78, .222]), lines, labels)
        fig.text(.065, .045, "Mixed scenario · all calls counted, including repeats · means over held-out maps and seeds",
                 color=MUTED, fontsize=8)
        pdf.savefig(fig, facecolor=PAGE)
        plt.close(fig)
        fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAGE)
        _title(fig, "What survives the stress tests", "Simulator-only database · failure families and spatial references")
        paragraph(fig, .065, .776, f"Unseen drift. {hits} of {len(checks)} preset–fault combinations passed both "
                  "internal criteria: accept at most 60% of affected readings and lose no more than five "
                  "points of valid-reading retention. Linear drift was used in development. Step and smooth "
                  "drift were withheld.", width=85)
        _drift_axes(fig.add_axes([.14, .448, .78, .223]), checks)
        paragraph(fig, .065, .358, "The opening reference measures a rare, cycle-consistent hysteresis property. "
                  "A secondary midpoint-crossing reference measures displaced switching centers. Neither supplies a "
                  "direct label for microscopic mechanism. Artifact labels come from injected faults.", width=87)
        paragraph(fig, .065, .232, "Policy choice. A repeat arm must beat the same acquisition without repeats "
                  "on discovery AUC, retain its final discovery, and respect the accepted-artifact ceiling. "
                  + ("A repeat arm met these criteria." if selection["repeat_promoted"] else
                     "The selected policy keeps the repeat gate off."), width=85)
        fig.text(.065, .103, "python -m micnovelty benchmark --profile full --revision --workers 4",
                 color=GREEN, fontsize=10.5, family="monospace")
        fig.text(.065, .046, "Related work · doi.org/10.1038/s41524-026-02248-x · doi.org/10.1021/acsnanoscienceau.5c00106",
                 color=MUTED, fontsize=8)
        pdf.savefig(fig, facecolor=PAGE)
        plt.close(fig)
    narration = [
        "A strange curve can be a new material response, an acquisition fault, or an unresolved case. "
        "These are actual decisions from the recorded replay. The middle example is persistent clipping, "
        "and the uncertain reading stays out of the model. The challenge is to decide what to do without "
        "spending the entire scan budget on checking the same point.",
        "We estimate quality and novelty separately. Comparing both branches across cycles gives a feature "
        "for common-mode drift. We use the Gaussian process to find new positions and test whether "
        "downweighting neighborhoods that already have a candidate helps. Every repeat counts against "
        "the same two hundred spectroscopy calls as exploration.",
        f"The controlled evaluation contains {episode_count} episodes on three pre-acquired lead titanate maps. "
        f"In mixed faults, the unfiltered Gaussian process accepted about {naive['accepted_artifacts']:.1f} "
        f"injected readings per episode. The selected policy accepted {selected['accepted_artifacts']:.2f}. "
        "The discovery curve shows distinct regions rather than a count of how often the same site was flagged.",
        f"We held out step drift and smooth drift. The revised gate reached both acceptance and retention "
        f"targets in {hits} out of {len(checks)} preset and fault combinations. We also tested a separate "
        "switching-center reference. Both references describe recorded signal behavior and invite physical "
        "follow-up on the sample.",
        "We required a repeat policy to improve discovery over the same acquisition without repeats while "
        "keeping the artifact rate low. " + (
            "A repeat policy passed that controlled comparison. " if selection["repeat_promoted"] else
            "On these maps, we kept a no-repeat policy as the default. "
        ) + "The executed notebook, code and full measurement logs allow a judge to reproduce the decision.",
    ]
    (output / "pitch_transcript.md").write_text("# Presentation transcript\n\n" + "\n\n".join(
        f"## Scene {i}\n\n{part}" for i, part in enumerate(narration, 1)) + "\n", encoding="utf-8")
    if frames:
        frames.mkdir(parents=True, exist_ok=True)
        _pitch(directory, frames, lines, manifest, selection)
        (frames / "narration.json").write_text(json.dumps(narration), encoding="utf-8")
