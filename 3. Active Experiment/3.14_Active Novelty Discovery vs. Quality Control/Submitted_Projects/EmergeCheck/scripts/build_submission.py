"""Create the two-page English brief and frames for the narrated pitch."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np

from micnovelty.simulator import PRESETS, distort, load_scene, rng_for


INK = "#152d39"
MUTED = "#4c6371"
GREEN = "#086c53"
PALE = "#eaf3ee"
RUST = "#ad532e"
BLUE = "#2866a3"
PAGE = "#fafcfb"
SHORT = ("PTO 1.3 µm", "PTO 1.7 µm", "PTO 3 µm")


def episode_stats(directory, scenario="mixed"):
    buckets = defaultdict(list)
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["scenario"] == scenario:
                buckets[row["policy"]].append(row)
    fields = ("discovery_auc", "accepted_artifacts", "repeat_calls", "fraction_discovered")
    return {policy: {key: float(np.mean([float(r[key]) for r in rows])) for key in fields}
            for policy, rows in buckets.items()}


def paragraph(fig, x, y, copy, *, size=12, width=89, color=INK, weight="normal"):
    fig.text(x, y, fill(copy, width), va="top", ha="left", fontsize=size,
             color=color, linespacing=1.38, fontweight=weight)


def badge(fig, x, y, width, stat, label, *, video=False):
    rect = FancyBboxPatch((x, y), width, .128 if video else .105,
                          boxstyle="round,pad=0.008,rounding_size=0.012",
                          facecolor=PALE, edgecolor="#c9ded3", lw=1, transform=fig.transFigure)
    fig.add_artist(rect)
    fig.text(x + .015, y + (.067 if video else .057), stat, color=GREEN,
             fontsize=25 if video else 22, weight="bold", va="center")
    fig.text(x + .015, y + .017, label, color=MUTED, fontsize=10.5 if video else 8.6)


def _title(fig, title, subtitle, *, video=False, slide=None):
    fig.text(.065, .946, "MICROSCOPY HACKATHON 3  /  CHALLENGE 3.14",
             color=GREEN, weight="bold", fontsize=13 if video else 9)
    fig.text(.065, .856 if video else .883, title, va="top",
             color=INK, fontsize=32 if video else 24, weight="bold")
    fig.text(.065, .757 if video else .831, subtitle, color=MUTED, fontsize=14 if video else 10.5)
    if slide:
        fig.text(.935, .946, f"{slide}  /  5", color=MUTED, ha="right", fontsize=12)


def _axes_style(ax):
    ax.set_facecolor(PAGE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b7cbca")
    ax.tick_params(colors=INK)
    ax.grid(color="#d8e6e4", alpha=.8, axis="y")
    ax.set_axisbelow(True)


def _quality_plot(ax, summary):
    groups = ("gp_naive", "gp_roughness", "gp_qc", "gp_threshold_repeat", "gp_selective")
    names = ("No QC", "Spike filter", "QC alone", "Threshold repeat", "Selective repeat")
    values = [summary[g]["accepted_artifacts"] for g in groups]
    ax.bar(names, values, color=[RUST, "#d3a47f", BLUE, "#8874a5", GREEN], width=.64)
    for i, value in enumerate(values):
        ax.text(i, value + .28, f"{value:.2f}", ha="center", color=INK, fontsize=9, weight="bold")
    ax.set_ylim(0, max(values) * 1.14)
    ax.set_ylabel("Accepted injections / 200 calls", color=INK)
    _axes_style(ax)


def _delta_plot(ax, directory):
    with (directory / "paired_differences.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file)
                if (row["scenario"], row["method"], row["baseline"], row["metric"]) ==
                ("mixed", "gp_selective", "gp_qc", "discovery_auc")]
    for i, name in enumerate(PRESETS):
        row = next(r for r in rows if r["preset"] == name)
        delta, lo, hi = (float(row[key]) for key in ("mean_delta", "ci_low", "ci_high"))
        ax.plot([lo, hi], [i, i], color=GREEN, lw=3, solid_capstyle="round")
        ax.plot(delta, i, marker="o", ms=7, color=GREEN)
    ax.axvline(0, color=MUTED, linestyle="--", lw=1)
    ax.set_yticks(range(3), SHORT)
    ax.set_xlabel("Paired change in discovery AUC · selective repeat minus QC alone", color=INK)
    ax.set_ylim(2.55, -.55)
    _axes_style(ax)


def _raw_curves(fig, scene, *, rect):
    ax = fig.add_axes(rect)
    row, col = np.argwhere(scene.regions == 1)[0]
    native = scene.cube[row, col]
    altered = distort(native, "spikes", rng_for("pitch-demo", row, col))
    bias = scene.geometry.voltage
    ax.plot(bias, native * 1e3, color=GREEN, lw=1.9, label="Recorded reference candidate")
    ax.plot(bias, altered * 1e3, color=RUST, lw=1.35, alpha=.8, label="Same pixel with injected spikes")
    ax.set_xlabel("Excitation bias (V)", color=INK)
    ax.set_ylabel("Piezoresponse × 10³ (a.u.)", color=INK)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    _axes_style(ax)


def _pages(output, directory, stats, drift, followup):
    naive, selective = stats["gp_naive"], stats["gp_selective"]
    plain, threshold = stats["gp_qc"], stats["gp_threshold_repeat"]
    with PdfPages(output / "research_summary.pdf", metadata={"Title": "Active novelty or measurement failure?"}) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAGE)
        _title(fig, "Active novelty or measurement failure?", "A budgeted quality-control policy for recorded BEPS")
        badge(fig, .068, .684, .253, "1,680", "paired-policy episodes")
        badge(fig, .365, .684, .253, "200", "calls per complete episode")
        badge(fig, .662, .684, .253, f"{selective['accepted_artifacts']:.2f}",
              "injections accepted · mixed")
        paragraph(fig, .065, .635, "Question. When an unusual spectroscopy reading arrives, should a microscope "
                  "explore it, reject it as degraded or spend one call to check it?", width=87)
        paragraph(fig, .065, .556, "Method. A Gaussian process guides acquisition from topography and acquired "
                  "curves. Two independent scores assess artifact risk and response rarity. On ambiguous "
                  "readings, the policy compares the expected value of a repeat against the recent "
                  "nomination rate for new positions. Unresolved readings are kept out of model updates.", width=88)
        paragraph(fig, .065, .413, "Design. Train on two PbTiO₃ presets and evaluate on the third. Rotate the "
                  "held-out preset, use 20 paired seeds and count repeats against the budget. Test replay, "
                  "transient artifacts, mixed transient and persistent artifacts, and separately held-out drift.", width=88)
        _quality_plot(fig.add_axes([.151, .096, .773, .217]), stats)
        fig.text(.065, .044, "Mixed scenario · means across three presets and 20 seeds per policy",
                 color=MUTED, fontsize=9)
        pdf.savefig(fig, facecolor=PAGE)
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAGE)
        _title(fig, "What the evidence supports", "Quality control transferred better than generic novelty nomination")
        paragraph(fig, .065, .785, f"Mixed artifacts. Selective repeat accepted {selective['accepted_artifacts']:.2f} "
                  f"injections on average versus {naive['accepted_artifacts']:.2f} for the GP without QC. "
                  f"It used {selective['repeat_calls']:.2f} repeats versus {threshold['repeat_calls']:.2f} for "
                  "a fixed repeat rule. The fixed rule achieved a slightly higher discovery AUC.", width=87)
        paragraph(fig, .065, .685, f"Discovery. In the mixed scenario, the selective policy reached "
                  f"{selective['discovery_auc']:.3f} AUC versus {plain['discovery_auc']:.3f} for QC alone. "
                  "The difference came from the 1.3 µm preset, its paired interval crossed zero, and "
                  "the generic score produced no reference discoveries on the other two presets.", width=87)
        _delta_plot(fig.add_axes([.185, .372, .738, .188]), directory)
        paragraph(fig, .065, .312, f"Limits. For unseen drift, {drift['gp_selective']['accepted_artifacts']:.2f} "
                  "injections per episode still passed the selective policy. Reference regions are defined by "
                  "rare, cycle-consistent hysteresis opening in the replay. Their microscopic origin remains "
                  "unverified. Intervals vary seeds and hold the recorded specimens fixed.", width=88)
        if followup:
            result = followup["gp_selective"]
            paragraph(fig, .065, .205, f"Exploratory follow-up. A score targeted at opening at three bias values "
                      f"reached {result['discovery_auc']:.3f} mixed-scenario AUC on these same maps. "
                      "This closer alignment with the evaluation target was tested after the primary run.", width=88)
        paragraph(fig, .065, .116, "Reproduce with Python 3.12 and MExpSimu 0.1.1.", size=10, width=104)
        fig.text(.065, .087, "python -m micnovelty benchmark --profile full --workers 4",
                 color=GREEN, fontsize=11, family="monospace")
        fig.text(.065, .044, "Background · doi.org/10.1038/s41524-026-02248-x · doi.org/10.1021/acsnano.2c05303",
                 color=MUTED, fontsize=8)
        pdf.savefig(fig, facecolor=PAGE)
        plt.close(fig)


def _frames(directory, frames, stats, drift, followup):
    naive, selective, threshold = (stats[key] for key in ("gp_naive", "gp_selective", "gp_threshold_repeat"))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "When does a strange curve merit a repeat?",
           "A budgeted experiment on band-excitation piezoresponse spectroscopy", video=True, slide=1)
    _raw_curves(fig, load_scene(PRESETS[0]), rect=[.08, .160, .54, .525])
    paragraph(fig, .67, .628, "Same recorded pixel, two readings.", size=20, width=28, weight="bold")
    paragraph(fig, .67, .445, "The agent must decide whether the unusual signal belongs to the material "
              "or to an acquisition failure.", size=16, width=34, color=MUTED)
    _frame(fig, frames, 1)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "Quality and rarity inform different decisions",
           "Repeat only if another reading is worth more than the next search step", video=True, slide=2)
    for i, (name, body) in enumerate((
        ("Quality", "Voltage-aligned features estimate the risk of an acquisition fault."),
        ("Rarity", "A separate score compares the measured shape with development recordings."),
        ("Acquisition", "A Gaussian process suggests where to go. Ambiguous readings may get one repeat."),
    )):
        x = .069 + i * .296
        fig.add_artist(FancyBboxPatch((x, .286), .262, .345, boxstyle="round,pad=.012,rounding_size=.025",
                                     transform=fig.transFigure, facecolor=PALE, edgecolor="#bfd8cb"))
        paragraph(fig, x + .019, .577, name, size=23, width=18, color=GREEN, weight="bold")
        paragraph(fig, x + .019, .477, body, size=14, width=27)
    fig.text(.073, .158, "200 spectroscopy calls per policy · repeats count as calls", fontsize=18, color=MUTED)
    _frame(fig, frames, 2)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "Quality control suppressed injected artifacts",
           "Transient and spatially persistent artifacts · same measurement budget", video=True, slide=3)
    _quality_plot(fig.add_axes([.091, .162, .57, .505]), stats)
    badge(fig, .713, .504, .205, f"{naive['accepted_artifacts']:.2f}", "accepted · no quality control", video=True)
    badge(fig, .713, .318, .205, f"{selective['accepted_artifacts']:.2f}", "accepted · selective repeat", video=True)
    paragraph(fig, .715, .250, "Average per 200 calls across three held-out presets.", size=14, width=26)
    _frame(fig, frames, 3)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    _title(fig, "The discovery gain remains uncertain",
           "Mixed scenario · paired change in discovery AUC within each held-out preset", video=True, slide=4)
    _delta_plot(fig.add_axes([.16, .224, .50, .407]), directory)
    paragraph(fig, .715, .610, f"{selective['repeat_calls']:.2f} vs {threshold['repeat_calls']:.2f} repeats",
              size=21, width=25, color=GREEN, weight="bold")
    paragraph(fig, .715, .481, "Selective repeat cost fewer calls than the fixed rule. Discovery gains "
              "were inconclusive and concentrated in one preset.", size=15, width=30)
    paragraph(fig, .715, .274, f"{drift['gp_selective']['accepted_artifacts']:.2f} unseen drift injections still "
              "passed per episode.", size=15, width=30, color=RUST)
    _frame(fig, frames, 4)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PAGE)
    if followup:
        _title(fig, "A targeted score recovered discoveries",
               "Exploratory follow-up on the same recordings · fresh data are needed to confirm transfer",
               video=True, slide=5)
        result = followup["gp_selective"]["discovery_auc"]
        badge(fig, .075, .545, .26, f"{selective['discovery_auc']:.3f}", "Generic rarity · mixed AUC", video=True)
        badge(fig, .367, .545, .26, f"{result:.3f}", "Opening-targeted rarity · mixed AUC", video=True)
        paragraph(fig, .075, .453, "Measuring opening at three bias values aligned the acquisition objective "
                  "more closely with the rare-region definition. Both runs and every decision are included.",
                  size=18, width=81, color=MUTED)
    else:
        _title(fig, "A reproducible test for the next microscope",
               "Scientific claims follow the measurement and the benchmark", video=True, slide=5)
        paragraph(fig, .075, .657, "The next test needs fresh maps and real repeated acquisitions.",
                  size=25, width=68, weight="bold")
        paragraph(fig, .075, .470, "The submission includes a runnable notebook, locked packages, "
                  "a per-measurement audit log and paired comparisons.", size=18, width=81, color=MUTED)
    fig.text(.075, .239, "python -m micnovelty benchmark --profile full --workers 4",
             color=GREEN, family="monospace", fontsize=16)
    fig.text(.075, .154, "Recorded BEPS  /  Python 3.12  /  MExpSimu 0.1.1", color=MUTED, fontsize=14)
    _frame(fig, frames, 5)


def _frame(fig, frames, index):
    fig.savefig(frames / f"slide-{index}.png", dpi=100, facecolor=PAGE)
    plt.close(fig)


def _narration(stats, followup):
    naive, selective, threshold = (stats[key] for key in ("gp_naive", "gp_selective", "gp_threshold_repeat"))
    return [
        "A strange curve can send an autonomous microscope in the wrong direction. Here, the green "
        "trace is a recorded response from a candidate region. The orange trace comes from the same "
        "location with injected spikes. We ask when the microscope should trust a reading, and when "
        "one more measurement is worth the cost.",
        "We score acquisition quality and response rarity separately. A Gaussian process proposes new "
        "locations from topography and measured curves. For an ambiguous reading, we estimate whether "
        "a repeat is more useful than exploring a new point. Each repeat costs one of the same two "
        "hundred calls. We keep unresolved readings out of the model.",
        "We ran sixteen hundred and eighty episodes across three held-out presets and four scenarios. "
        f"In the mixed scenario, the Gaussian process without quality control accepted about "
        f"{naive['accepted_artifacts']:.1f} injected readings per episode. With selective confirmation, "
        f"that dropped to {selective['accepted_artifacts']:.2f}. All policies had the same measurement budget.",
        f"Selective confirmation used about {selective['repeat_calls']:.1f} repeats, versus "
        f"{threshold['repeat_calls']:.1f} for a fixed rule. Discovery did not improve reliably: the "
        "gain was concentrated in one preset. Most unseen drift still passed the quality filter. "
        "These are two limits we report alongside the improvement.",
        (f"An exploratory score aimed at hysteresis opening increased mixed-scenario discovery A U C "
         f"from {selective['discovery_auc']:.2f} to {followup['gp_selective']['discovery_auc']:.2f}. "
         "That result uses the same maps and needs validation on fresh data. " if followup else
         "Our marked regions are candidates with unusual recorded hysteresis. ")
        + "The notebook reproduces both the decisions and the benchmark. The code and complete acquisition logs are included.",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/full", type=Path)
    parser.add_argument("--output", default="submission", type=Path)
    parser.add_argument("--frames", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results / "manifest.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")).get("revision"):
        from scripts.revision_submission import build_revision

        build_revision(args.results, args.output, args.frames)
        return
    stats = episode_stats(args.results)
    drift = episode_stats(args.results, "drift_holdout")
    exploratory = args.results.with_name("full-opening")
    followup = episode_stats(exploratory) if (exploratory / "results.md").exists() else None
    _pages(args.output, args.results, stats, drift, followup)
    narration = _narration(stats, followup)
    (args.output / "pitch_transcript.md").write_text(
        "# Presentation transcript\n\n" + "\n\n".join(
            f"## Scene {i}\n\n{body}" for i, body in enumerate(narration, 1)
        ) + "\n", encoding="utf-8",
    )
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
        _frames(args.results, args.frames, stats, drift, followup)
        (args.frames / "narration.json").write_text(json.dumps(narration, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
