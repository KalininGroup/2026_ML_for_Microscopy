"""Draw the README figures in docs/images from the archived results."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from micnovelty.report import _plot_setup, read_csv
from micnovelty.simulator import ControlledMicroscope, load_scene

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUTPUT = ROOT / "results", ROOT / "docs/images"
INK, MUTED, RULE, TRACK = "#1b1f27", "#6b7280", "#9ca3af", "#c9cfd8"
DECISIONS = {"novelty": ("#2f8f63", "candidates"), "valid": ("#4cb3d9", "accepted, common"),
             "inconclusive": ("#d9a21b", "inconclusive"), "artifact": ("#d9532c", "rejected")}
GREEN, BLUE, RED = DECISIONS["novelty"][0], DECISIONS["valid"][0], DECISIONS["artifact"][0]
# The run of the project video. It found 3 of 7 regions, 43%, where the 20 runs on this map average 38%.
MAP_RUN = ("PTO_BEPS_1d7um", "mixed", "4135")


def save(plt, fig, name):
    fig.savefig(OUTPUT / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def loop(ax, event, color, title, verdict):
    scope = ControlledMicroscope(event["preset"], event["scenario"], int(event["seed"]), [])
    for _ in range(int(event["attempt"])):
        voltage, response = scope.spectroscopy(int(event["col"]), int(event["row"]), units="px")
    if event["artifact_family"] != "none":
        clean = load_scene(event["preset"]).cube[int(event["row"]), int(event["col"])]
        ax.plot(voltage, clean, color=RULE, lw=1, ls=(0, (3, 2)))
        ax.text(5.2, clean.max() * 1.04, "before the fault", color=MUTED, fontsize=9, ha="center", va="bottom")
    ax.plot(voltage, response, color=color, lw=1.7)
    ax.set_title(title, fontsize=12.5, weight="bold", pad=10)
    ax.set_xlabel("voltage (V)")
    ax.set_xticks([-12, -6, 0, 6, 12])
    ax.set_yticks([])
    ax.margins(y=.12)
    ax.text(.5, -.19, verdict, transform=ax.transAxes, ha="center", va="top", color=color, fontsize=12, weight="bold")
    ax.text(.5, -.27, f"fault score {float(event['quality']):.2f}", transform=ax.transAxes, ha="center", va="top",
            color=MUTED, fontsize=10)


def decisions(plt, policy):
    cases = {r["example"]: r for r in read_csv(RESULTS / "full-revision/demo_cases.csv")}
    run = [r for r in read_csv(RESULTS / "full-revision/calls.csv.gz")
           if (r["preset"], r["scenario"], r["seed"]) == MAP_RUN and r["policy"] == policy]
    assert len(run) == 200
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw={"wspace": .16})
    loop(axes[0], cases["Candidate nominated"], GREEN, "Rare, wide-open loop", "candidate for discovery")
    loop(axes[1], cases["Persistent clipping rejected"], RED, "Clipped signal", "rejected")
    axes[0].set_ylabel("response (a.u.)")
    ax, scene = axes[2], load_scene(MAP_RUN[0])
    ax.imshow(scene.topography, cmap="gray", vmin=np.percentile(scene.topography, 1) - .5 * np.ptp(scene.topography),
              vmax=np.percentile(scene.topography, 99.5))
    for name, (color, label) in DECISIONS.items():
        rows = [r for r in run if r["decision"] == name]
        ax.scatter([int(r["col"]) for r in rows], [int(r["row"]) for r in rows], s=20, color=color, lw=.6,
                   edgecolor="white", label=f"{len(rows)} {label}", zorder=3)
    ax.set_title("200 measurements on one map", fontsize=12.5, weight="bold", pad=10)
    ax.set(xticks=[], yticks=[])
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2, frameon=False, fontsize=10, handletextpad=.1,
              columnspacing=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(plt, fig, "decisions.png")


def bars(ax, title, labels, values, texts, colors):
    ax.barh(range(len(values)), values, color=colors, height=.56)
    ax.axvline(0, color=MUTED, lw=1.2)
    for y, (value, text) in enumerate(zip(values, texts, strict=True)):
        ax.text(value + max(values) * .02, y, text, va="center", fontsize=12.5, weight="bold", color=INK)
    ax.set_yticks(range(len(labels)), labels, fontsize=11.5)
    ax.tick_params(length=0)
    ax.set_ylim(2.6, -.6)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xticks([])
    ax.set_title(title, fontsize=12.5, weight="bold", loc="left", pad=8)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)


def raster_curve(calls):
    runs = defaultdict(dict)
    for r in read_csv(RESULTS / "full-raster/calls.csv.gz"):
        runs[r["preset"], r["seed"]][int(r["call"])] = float(r["fraction_found"])
    mean = np.zeros(calls + 1)
    for found in runs.values():
        curve = np.full(calls + 1, found[max(found)])
        curve[0] = 0
        for call, value in found.items():
            curve[call] = value
        mean += curve / len(runs)
    return mean


def results(plt, mixed, policy, raster):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 2.5), gridspec_kw={"wspace": .42})
    artifacts = [mixed[p]["accepted_artifacts"] for p in ("gp_naive", policy)]
    bars(axes[0], "Accepted artifacts per run", ["without the gate", "EmergeCheck"], artifacts,
         [f"{v:.2f}" for v in artifacts], [TRACK, GREEN])
    found = [100 * v for v in (mixed["gp_naive"]["fraction_discovered"], mixed[policy]["fraction_discovered"], raster[200])]
    bars(axes[1], "Rare regions found with 200 measurements", ["without the gate", "EmergeCheck", "raster scan, same gate"],
         found, [f"{v:.1f}%" for v in found], [TRACK, GREEN, TRACK])
    save(plt, fig, "results.png")


def coverage(plt, raster):
    agent = 100 * np.array([float(r["mean_fraction"]) for r in read_csv(RESULTS / "coverage-cost/mean_curve.csv")])
    fig, ax = plt.subplots(figsize=(12.6, 3.6))
    for curve, color, label, below in ((agent, GREEN, "EmergeCheck", 10), (100 * raster, MUTED, "raster scan, same gate", 56)):
        end = int(np.argmax(curve >= curve.max() - 1e-9))
        ax.plot(np.arange(end + 1), curve[:end + 1], color=color, lw=2.2)
        ax.plot(end, curve[end], "o", color=color, ms=8)
        ax.text(min(end, 9500), curve[end] - below, f"{label}\n{curve[end]:.1f}% at call {end:,}", color=color, ha="center", va="top",
                fontsize=12, weight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.set(xlabel="measurements", ylabel="rare regions found (%)", xlim=(0, 10600), ylim=(0, 104))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.tick_params(colors=MUTED)
    save(plt, fig, "coverage.png")


def main():
    plt = _plot_setup()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = json.loads((RESULTS / "full-revision/selection.json").read_text(encoding="utf-8"))
    policy, raster = selection["default_policy"], raster_curve(10_000)
    decisions(plt, policy)
    results(plt, selection["mixed"], policy, raster)
    coverage(plt, raster)


if __name__ == "__main__":
    main()
