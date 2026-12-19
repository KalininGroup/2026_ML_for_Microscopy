"""Track T overview figures: results so far, and the training of each run over time.

    conda run -n microhack python results/track_t/t2_overview.py            (from the repo root)

Writes next to this script:
  t2_results_overview.png  tip error per class on windows with a visible change (fair evaluation) for the nominal tip
                           and each model, and the radius RMSE of blunting/fracture against track A's 18 nm bar
  t2_training_curves.png   per run over training steps: eval error as a fraction of the nominal tip's error on the
                           same evaluation (1 = no better than doing nothing), training loss, class accuracy, radius
                           error. t3_doubletip starts from t2_dense1's weights at step 195,000 and is drawn from there.
Inputs: t2_fair_eval_<run>.json (from t2_fair_eval.py), the runs' log.jsonl, and radius RMSE computed with
t2_radius_rmse.py (cached in t2_radius_rmse.json; delete it to recompute).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
RUNS = HERE.parents[1].parent / "HackathonNSF_ext" / "copilot_data" / "learned" / "runs"
# fixed colour per entity (never by rank): nominal orange, t1 aqua, t2 blue, t3 violet
MODELS = (("t1_run1", "t1_run1: lobe model, night 1", "#00b894"),
          ("t2_dense1", "t2_dense1: dense map, night 1", "#257de0"),
          ("t3_doubletip", "t3_doubletip: dense, more double tips", "#6a4ce2"))
NOMINAL = ("nominal tip (do nothing)", "#f47230")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLASSES = ("gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def radius_table() -> dict:
    cache = HERE / "t2_radius_rmse.json"
    table = json.loads(cache.read_text()) if cache.is_file() else {}
    from t2_radius_rmse import rmse
    for run, _, _ in MODELS:
        ck = RUNS / run / "best.pt"
        if run not in table and ck.is_file() and (HERE / f"t2_fair_eval_{run}.json").is_file():
            table[run] = rmse(str(ck))
    cache.write_text(json.dumps(table, indent=1))
    return table


def results_overview() -> None:
    fair = {run: json.loads((HERE / f"t2_fair_eval_{run}.json").read_text())
            for run, _, _ in MODELS if (HERE / f"t2_fair_eval_{run}.json").is_file()}
    rad = radius_table()
    present = [m for m in MODELS if m[0] in fair]
    series = [("nominal", *NOMINAL)] + [(r, label, c) for r, label, c in present]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    width = 0.8 / len(series)
    for ax, px in zip(axes[:2], (1.0, 5.0)):
        for k, (key, label, color) in enumerate(series):
            src = fair[present[0][0]] if key == "nominal" else fair[key]
            vals = [src["per_class"][f"{c} {px:g} nm/px"]["nominal" if key == "nominal" else "network"] for c in CLASSES]
            pos = np.arange(len(CLASSES)) + (k - (len(series) - 1) / 2) * width
            ax.bar(pos, vals, width=width * 0.9, color=color, label=label)
            if key == "t2_dense1" or (key == present[-1][0] and key != "nominal"):
                for x, v in zip(pos, vals):
                    ax.text(x, v + 0.15, f"{v:.1f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(CLASSES)), [c.replace("_", "\n") for c in CLASSES], fontsize=8)
        ax.set_title(f"Tip shape error where the change is visible, {px:g} nm/px", loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("mean tip height error (nm), lower is better")
    ax = axes[2]
    groups = ("tune", "tune_sparse")
    bars = [("constant 18 nm tip (track A's bar)", "#9c9c9c", [rad[present[0][0]][g]["rmse_const18"] for g in groups])]
    bars += [(label, color, [rad[r][g]["rmse"] for g in groups]) for r, label, color in present if r in rad]
    w = 0.8 / len(bars)
    for k, (label, color, vals) in enumerate(bars):
        pos = np.arange(2) + (k - (len(bars) - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=color, label=label if k == 0 else None)
        for x, v in zip(pos, vals):
            ax.text(x, v + 0.2, f"{v:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(2), ["tune", "tune_sparse"])
    ax.set_ylabel("radius RMSE, blunting + fracture (nm)")
    ax.set_title("Official tip number: radius error\n(per window; grey = constant 18 nm tip)", loc="left", fontsize=9,
                 color=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), fontsize=8)
    n = fair[present[0][0]]["groups"]["after a change, visible (> 0.3 nm)"]["n"]
    fig.suptitle(f"Track T results so far: tip estimates on {n} tune windows with a visible tip change "
                 "(not used in training)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "t2_results_overview.png", dpi=140)
    plt.close(fig)


def training_curves() -> None:
    logs = {}
    for run, _, _ in MODELS:
        f = RUNS / run / "log.jsonl"
        if f.is_file():
            logs[run] = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    offset = {"t3_doubletip": max(r["step"] for r in logs.get("t2_dense1", [{"step": 0}]))}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    (a, b), (c, d) = axes
    for run, label, color in MODELS:
        if run not in logs:
            continue
        recs = logs[run]
        x = np.array([r["step"] for r in recs]) + offset.get(run, 0)
        ev = [r["eval"] for r in recs]
        if "union_nm" in ev[0]:
            frac = [e["union_nm"] / e["union_nominal_nm"] for e in ev]
        else:
            frac = [e["kernel_nm"] / e["kernel_nominal_nm"] for e in ev]
        a.plot(x, frac, color=color, lw=2, label=label)
        b.plot(x, [r["train"]["kernel"] for r in recs], color=color, lw=2, label=label)
        c.plot(x, [e["class_acc"] * 100 for e in ev], color=color, lw=2, label=label)
        d.plot(x, [e["radius_mae_nm"] for e in ev], color=color, lw=2, label=label)
    a.axhline(1.0, color=NOMINAL[1], lw=1.5, ls="--")
    a.text(a.get_xlim()[1], 1.01, "nominal tip = 1", color=INK, ha="right", va="bottom", fontsize=8)
    a.set_ylim(0, 1.1)
    a.set_title("Eval tip error as a fraction of the nominal tip's error (lower is better)", loc="left", fontsize=9,
                color=INK)
    b.set_title("Training loss: tip error on the training windows (nm; lobe model: other measure)", loc="left",
                fontsize=9, color=INK)
    c.set_title("Class accuracy of the newest line, eval (%)", loc="left", fontsize=9, color=INK)
    d.set_title("Radius error (mean absolute), all eval windows (nm)", loc="left", fontsize=9, color=INK)
    for ax in axes.flat:
        ax.grid(color=GRID)
        ax.set_xlabel("training step")
    a.legend(loc="lower left", fontsize=8)
    fig.suptitle("Training over time (evaluation every 5,000 steps on tune windows; t3 continues from t2_dense1)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(HERE / "t2_training_curves.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    results_overview()
    training_curves()
    print("written t2_results_overview.png, t2_training_curves.png")
