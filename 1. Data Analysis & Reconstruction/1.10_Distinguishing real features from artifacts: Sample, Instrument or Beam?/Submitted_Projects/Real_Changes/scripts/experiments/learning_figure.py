"""reports/4_learning_curve.png from reports/learning-from-random.json and learning-from-hand-set.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "reports"
INK, SOFT, BLUE, GREY = "#1a1a1a", "#6b6b6b", "#2a78d6", "#9a9a9a"

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
for ax, key, of, name in zip(axes, ("test (30)", "validation (120)"), (30, 120),
                             ("Test: the 30 labelled challenge recordings",
                              "Validation: 120 synthetic recordings (seeds 21-24)")):
    for file, color, label in (("learning-from-random.json", BLUE, "started from random values"),
                               ("learning-from-hand-set.json", GREY, "started from our hand-set values")):
        runs = json.loads((RESULTS / file).read_text())["runs"]
        sizes = sorted({r["tuning"] for r in runs})
        x = np.arange(len(sizes))
        for i, n in enumerate(sizes):
            got = [r[key]["correct"] for r in runs if r["tuning"] == n]
            ax.scatter([i] * len(got), got, s=14, color=color, alpha=0.5, linewidths=0)
        ax.plot(x, [np.median([r[key]["correct"] for r in runs if r["tuning"] == n]) for n in sizes], color=color, lw=2,
                label=f"median, {label}")
    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlabel("synthetic recordings used for tuning (one model)")
    ax.set_ylabel(f"correct, out of {of}")
    ax.set_ylim(0, of * 1.02)
    ax.set_title(name, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.savefig(RESULTS / "4_learning_curve.png", dpi=200)
