"""Build the English rehearsal figures from the archived simulator results."""

import json
from pathlib import Path
from shutil import copyfile

from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter

from micnovelty.report import _plot_setup, read_csv
from micnovelty.simulator import ControlledMicroscope, PRESETS, load_scene
from scripts.package_submission import write_archive


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/full-revision"
PITCH = ROOT / "submission/pitch"
INK, MUTED, GREEN = "#142639", "#475b6f", "#007965"
ORANGE, YELLOW, GRAY = "#ad532e", "#ffc35b", "#758597"


def _figure(plt, footnote):
    fig = plt.figure(figsize=(12, 6.25), dpi=160, facecolor="white")
    fig.text(.07, .068, footnote, color=MUTED, fontsize=10)
    return fig


def _curves(plt, scenes, output):
    examples = list(read_csv(RESULTS / "demo_cases.csv"))
    examples = [r for r in examples if r["example"] in {"Candidate nominated", "Persistent clipping rejected"}]
    assert len(examples) == 2
    fig = _figure(plt, f"MExpSimu, calls {examples[0]['call']} and {examples[1]['call']}. Each panel has its own vertical scale.")
    for i, (event, title, color) in enumerate(zip(
        examples, ("Novelty candidate", "Simulated clipping"), (GREEN, ORANGE), strict=True,
    )):
        ax = fig.add_axes([.12 + .47 * i, .27, .35, .54])
        r, c = int(event["row"]), int(event["col"])
        scope = ControlledMicroscope(event["preset"], event["scenario"], int(event["seed"]), [])
        for _ in range(int(event["attempt"])):
            voltage, response = scope.spectroscopy(c, r, units="px")
        if i == 1:
            original = scenes[event["preset"]].cube[r, c]
            ax.plot(voltage, original, ls="--", lw=1, color=GRAY, label="Recorded signal")
            ax.legend(loc="upper center", bbox_to_anchor=(.50, -.20), frameon=False, fontsize=9)
        ax.plot(voltage, response, lw=1.8, color=color)
        ax.set(title=title, xlabel="Bias (V)")
        if i == 0:
            ax.set_ylabel("Piezoresponse (a.u.)")
        ax.grid(axis="y", alpha=.25)
    fig.savefig(output / "01_two_curves.png")
    plt.close(fig)


def _map(ax, topography):
    ax.imshow(topography, cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _points(ax, rows, **style):
    ax.scatter([int(row["col"]) for row in rows], [int(row["row"]) for row in rows], **style)


def _trajectory(plt, scene, selection, manifest, output):
    policy, seed = selection["default_policy"], manifest["seeds"][0]
    rows = [r for r in read_csv(RESULTS / "calls.csv.gz") if
            (r["preset"], r["scenario"], r["policy"], r["seed"]) == (scene.name, "mixed", policy, str(seed))]
    assert len(rows) == manifest["budget"]
    fig = _figure(plt, "Simulator image channel and acquired positions for one GP + QC episode.")
    for index, count in enumerate((12, 50)):
        ax = fig.add_axes([.09 + index * .46, .19, .36, .65])
        _map(ax, scene.topography)
        _points(ax, rows[12:count], s=15, color="#43c8be", edgecolors=GREEN, linewidths=.5)
        _points(ax, rows[:12], s=22, facecolors="none", edgecolors=YELLOW, linewidths=1.2)
        ax.set_title(f"Through call {count}", pad=12, weight="bold")
    fig.text(.20, .147, "Yellow rings mark the initial points", color=MUTED, fontsize=10)
    fig.text(.60, .147, "Green points mark later measurements", color=MUTED, fontsize=10)
    fig.savefig(output / "02_sampled_positions.png")
    plt.close(fig)

    fig = _figure(plt, f"GP + QC · {scene.name} · seed {seed} · {len(rows)} measurements")
    ax = fig.add_axes([.14, .16, .40, .70])
    _map(ax, scene.topography)
    _points(ax, rows, s=8, color="#75cedd", edgecolors=MUTED, linewidths=.35, label="Measured pixel")
    _points(ax, [r for r in rows if r["new_discovery"] == "True"], s=48,
            facecolors="none", edgecolors=YELLOW, linewidths=1.6, label="First correct nomination")
    fig.text(.60, .59, "One simulator episode", fontsize=17, color=INK, weight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1.25, .42), frameon=False, fontsize=11)
    fig.savefig(output / "07_replay_trajectory.png")
    plt.close(fig)


def _decision_flow(plt, output):
    fig = _figure(plt, "Matérn 5/2 GP with quality control")
    ax = fig.add_axes([.055, .13, .89, .74])
    ax.set_axis_off()
    cards = [
        (.00, .53, .275, .38, "#edf2f6", "Quality", "Does the curve show\nsigns of a fault?"),
        (.36, .53, .275, .38, "#d5f2ec", "Rarity", "Unusual opening flags\na novelty candidate."),
        (.72, .53, .275, .38, "#edf2f6", "Next point", "The GP uses the image map\nand accepted readings."),
        (.00, .00, .40, .32, "#fcf0e9", "Artifact or inconclusive", "The reading stays out of the GP."),
    ]
    for x, y, w, h, color, title, body in cards:
        ax.add_patch(Rectangle((x, y), w, h, transform=ax.transAxes, fc=color, ec="#d9e4ed"))
        ax.text(x + .02, y + h - .10, title, transform=ax.transAxes, fontsize=15, color=INK, weight="bold")
        ax.text(x + .02, y + h - .19, body, transform=ax.transAxes, fontsize=12, color=INK, va="top")
    ax.plot([.40, .855], [.16, .16], transform=ax.transAxes, color=MUTED, lw=1.3)
    for start, finish in (((.275, .71), (.36, .71)), ((.635, .71), (.72, .71)), ((.14, .53), (.14, .32)),
                          ((.855, .16), (.855, .53))):
        ax.add_patch(FancyArrowPatch(start, finish, transform=ax.transAxes, color=MUTED,
                                     arrowstyle="-|>", mutation_scale=13, lw=1.3))
    ax.text(.317, .745, "Pass", transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)
    ax.text(.61, .20, "Move to another point", transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
    fig.savefig(output / "03_decision_flow.png")
    plt.close(fig)


def _validation(plt, scenes, manifest, output):
    held_out = PRESETS[0]
    training = manifest["folds"][held_out]["development_presets"]
    fig = _figure(plt, "One fold of the simulator benchmark. Each map serves as the held-out map once.")
    for index, preset in enumerate([*training, held_out]):
        ax = fig.add_axes([.07 + .32 * index, .24, .24, .55])
        _map(ax, scenes[preset].topography)
        scale = preset.rsplit("_", 1)[-1].replace("d", ".").removesuffix("um")
        ax.set_title(f"PTO at {scale} µm", pad=10, weight="bold")
        held = preset == held_out
        if held:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=GREEN, lw=2))
        ax.text(.50, -.11, "Held-out test" if held else "Training", transform=ax.transAxes, ha="center",
                color=GREEN if held else MUTED, fontsize=13, weight="bold")
    fig.savefig(output / "04_validation_fold.png")
    plt.close(fig)


def _results(plt, selection, manifest, output):
    name = selection["default_policy"]
    mixed = selection["mixed"]
    fig = _figure(plt, f"Mixed faults, {len(manifest['folds']) * len(manifest['seeds'])} episodes per policy, "
                       f"{manifest['budget']} calls per episode. Discovery uses reference regions.")
    for i, (metric, title, scale, digits, suffix) in enumerate((
        ("accepted_artifacts", "Accepted artifacts per episode", 1, 2, ""),
        ("fraction_discovered", "Reference regions discovered", 100, 1, "%"),
    )):
        ax = fig.add_axes([.105 + i * .47, .25, .37, .53])
        values = [mixed[p][metric] * scale for p in ("gp_naive", name)]
        bars = ax.bar(("GP without QC", "Selected GP + QC"), values, color=[GRAY, GREEN], width=.58, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.{digits}f}{suffix}" for v in values], fontsize=17, padding=4, weight="bold")
        ax.set_title(title, pad=12, weight="bold")
        ax.set_ylim(0, max(values) * 1.23)
        ax.grid(axis="y", alpha=.22)
        if suffix:
            ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.savefig(output / "05_results.png")
    plt.close(fig)


def main():
    plt = _plot_setup()
    figures = PITCH / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    scenes = {name: load_scene(name) for name in PRESETS}
    manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    _curves(plt, scenes, figures)
    _trajectory(plt, scenes[PRESETS[0]], selection, manifest, figures)
    _decision_flow(plt, figures)
    _validation(plt, scenes, manifest, figures)
    _results(plt, selection, manifest, figures)
    copyfile(ROOT / "results/coverage-cost/coverage_tradeoff.png", figures / "06_coverage_tradeoff.png")

    linked_files = (
        "submission/pitch/README.md", "data/README.md", "micnovelty/benchmark.py", "results/refinement/results.md",
        "results/full-raster/results.md",
        "micnovelty/coverage_cost_report.py", "novelty_vs_quality_control.ipynb",
        "results/full-revision/results.md", "results/full-revision/episodes.csv",
        "results/full-revision/demo_cases.csv", "results/coverage-cost/results.md",
        "results/coverage-cost/episodes.csv", "results/coverage-cost/mean_curve.csv",
        "results/coverage-cost/manifest.json", "results/coverage-cost/coverage_tradeoff.png",
    )
    paths = [ROOT / name for name in linked_files]
    paths.extend(figures.glob("*.png"))
    write_archive(PITCH / "rehearsal_kit.zip", paths,
                  readme="# Microscopy Hackathon rehearsal kit\n\n"
                         "[Open the rehearsal script and seven figures](submission/pitch/README.md).\n")


if __name__ == "__main__":
    main()
