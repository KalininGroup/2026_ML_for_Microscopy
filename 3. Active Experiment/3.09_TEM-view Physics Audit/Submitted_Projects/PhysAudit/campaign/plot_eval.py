"""Generate the paired ablation chart from the saved benchmark summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(summary, dest):
    labels = {"grounded": "Grounded + controls", "grounded_no_controls": "Grounded, no controls",
              "blind": "Blind formulas", "blind_selfcal": "Blind self-calibration"}
    y = np.arange(len(labels))
    colors = ["#086959", "#4276a3", "#975028", "#ad7148"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("detection_rate", "false_positive_rate"),
                                 ("Targeted detection", "False positives on clean twin")):
        data = [summary["arms"][arm][metric] for arm in labels]
        means = np.array([d["mean"] for d in data])
        errors = np.array([d["ci95"] for d in data])
        ax.barh(y, means, height=.54, color=colors)
        ax.errorbar(means, y, xerr=errors, capsize=3, fmt="none", ecolor="#132535")
        for i, (mean, err) in enumerate(zip(means, errors)):
            ax.text(mean + err + .03, i, f"{100*mean:.1f}%", va="center", size=10)
        ax.set(xlim=(-.02, 1.28), title=title, yticks=y, yticklabels=list(labels.values()),
               xticks=[0, .25, .5, .75, 1], xticklabels=["0", "25", "50", "75", "100%"])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.suptitle(f'{len(summary["seeds"])} paired object seeds · 7 injected bugs and 1 clean twin', weight="bold")
    fig.savefig(dest, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads(Path("results/eval_summary.json").read_text()), "results/eval.png")
