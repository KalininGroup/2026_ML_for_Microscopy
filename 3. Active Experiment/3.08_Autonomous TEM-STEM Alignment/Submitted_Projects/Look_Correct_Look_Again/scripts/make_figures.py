"""Figures for the report (docs/figures/).

    python scripts/make_figures.py --checkpoint runs/v12_bin2/model.pt

Reads: outputs/ctf_bias_fine.json (scripts/ctf_bias_scan.py),
outputs/eval/closedloop_v12_bin2_dev.json, outputs/eval/align_v3_holdout.json and
outputs/eval/baseline_holdout.json. Runs one corrector episode (development seed 1)
through the restricted microscope to record the Ronchigram of every round; the answer key is
read only after each round, for the caption.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tem_align import config as config_module
from tem_align import simulator
from tem_align.aberrations import Aberrations, phase_error
from tem_align.controller import LoopConfig, checkpoint_offsets, torch_estimator, tune

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
OUT = Path("docs/figures")
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def ronchigrams(cfg, checkpoint: str, seed: int) -> None:
    task = "corrector-ronch"
    offsets = checkpoint_offsets(checkpoint)
    inner = torch_estimator(checkpoint)
    frames = []

    def estimator(stack):
        frames.append(stack[0])
        return inner(stack)

    m = simulator.connect(cfg)
    try:
        m.set(kV=cfg.kv)
        m.challenge(task, seed=seed)
        hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"]).as_array()
        trace = tune(simulator.sealed(cfg, m, task), estimator, LoopConfig(offsets_nm=offsets))
        score = m.score()["score"]
        m.end_challenge()
    finally:
        m.close()
    errors = [phase_error(Aberrations.from_array(k + hidden), cfg.wavelength_pm, cfg.score_cone_mrad) for k in trace.knobs]
    fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 3.0))
    for i, (ax, frame, error) in enumerate(zip(axes, frames, errors, strict=True)):
        ax.imshow(frame, cmap="gray")
        ax.set_axis_off()
        label = "start" if i == 0 else f"after {i} correction{'s' if i > 1 else ''}"
        ax.set_title(f"{label}\nphase error {error:.2f}" if error < 10 else f"{label}\nphase error {error:.0f}", fontsize=10)
    fig.suptitle(f"Ronchigram at each round, development seed {seed} (final score {score}; full score needs phase error ≤ 1)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "ronchigrams_by_round.png")
    plt.close(fig)


def error_by_round(path: Path) -> None:
    episodes = json.loads(path.read_text())["episodes"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for e in episodes:
        y = e["true_error_by_round"]
        ax.plot(range(len(y)), y, color=BLUE, lw=1.5, alpha=0.7, marker="o", ms=4)
    ax.axhline(1.0, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(0.02, 1.25, "full score at or below 1", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(max(len(e["true_error_by_round"]) for e in episodes)))
    ax.set_xlabel("corrections applied")
    ax.set_ylabel("true phase error (units of π/4)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(f"Corrector: {len(episodes)} development seeds, 5 Ronchigrams per round")
    fig.savefig(OUT / "phase_error_by_round.png")
    plt.close(fig)


def ctf_errors(path: Path) -> None:
    data = json.loads(path.read_text())
    a = np.array(data["seeds"]["300001"])
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.2), sharex=True)
    panels = ((a[:, 1] - a[:, 0], "fit − truth (nm)", "Defocus error of the CTF fit"),
              (a[:, 2], "reported (nm)", "Astigmatism reported when there is none"))
    for ax, (y, label, title) in zip(axes, panels, strict=True):
        ax.axvspan(-95, -35, color=BLUE, alpha=0.08, lw=0)
        ax.plot(a[:, 0], y, color=BLUE, lw=1.5)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_ylabel(label)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].text(-94, axes[0].get_ylim()[0] * 0.93, "range my routine works in", color=GREY, fontsize=9)
    axes[1].set_xlabel("true defocus (nm); identical on two seeds")
    fig.tight_layout()
    fig.savefig(OUT / "ctf_fit_errors.png")
    plt.close(fig)


def scores(ours: Path, baseline: Path) -> None:
    def means(path):
        s = json.loads(path.read_text())["summary"]
        return [s["tem-focus-stig"]["mean"], s["corrector-ronch"]["mean"], s["leaderboard"]]

    b, o = means(baseline), means(ours)
    labels = ["TEM focus and\nastigmatism", "Probe corrector\n(Ronchigram)", "Leaderboard\n(mean of both)"]
    x, w = np.arange(3), 0.36
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for dx, values, color, name in ((-w / 2 - 0.01, b, GREY, "kit baseline"), (w / 2 + 0.01, o, BLUE, "this entry")):
        bars = ax.bar(x + dx, values, w, color=color, label=name)
        for bar, v in zip(bars, values, strict=True):
            ax.text(bar.get_x() + w / 2, v + 1.5, f"{v:g}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("score (0-100)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", ncols=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Hold-out seeds 1001-1050, the kit's scorer", pad=26)
    fig.savefig(OUT / "scores_holdout.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="runs/v12_bin2/model.pt")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = config_module.load()
    ronchigrams(cfg, args.checkpoint, args.seed)
    error_by_round(Path("outputs/eval/closedloop_v12_bin2_dev.json"))
    ctf_errors(Path("outputs/ctf_bias_fine.json"))
    ours, baseline = Path("outputs/eval/align_v3_holdout.json"), Path("outputs/eval/baseline_holdout.json")
    if ours.exists() and baseline.exists():
        scores(ours, baseline)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
