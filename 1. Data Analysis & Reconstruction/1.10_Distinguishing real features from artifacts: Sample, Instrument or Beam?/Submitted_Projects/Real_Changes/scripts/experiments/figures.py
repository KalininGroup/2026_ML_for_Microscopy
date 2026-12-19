"""Draw the figures from saved results: uv run python -m scripts.experiments.figures"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from origin.decide import similarity  # noqa: E402
from origin.frames import load, read_cases, read_labels  # noqa: E402
from scripts.run import KIT, RESULTS  # noqa: E402

INK, SOFT, LINE, BLUE, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#c2c2c2"
EXAMPLES = {
    "case-003": ("Sample", "stays high, only the stage moved", "#257de0"),
    "case-011": ("Instrument", "one sudden drop, something was switched", "#f47230"),
    "case-025": ("Beam", "keeps falling, damage adds up", "#00b894"),
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": GRAY,
        "savefig.dpi": 200,
    }
)


def method():
    fig, ax = plt.subplots(figsize=(11, 6.55))
    ax.set(xlim=(0, 11.3), ylim=(0.0, 5.6))
    ax.axis("off")

    def box(x, y, w, h, title, text, fill="#ffffff", edge=GRAY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=edge, lw=1.2))
        ax.text(x + 0.14, y + h - 0.14, title, weight="bold", va="top", fontsize=11)
        ax.text(x + 0.14, y + h - 0.44, text, va="top", fontsize=9.5, color=SOFT, linespacing=1.35)

    arrow = lambda a, b: ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.2))
    box(0.1, 3.5, 2.4, 1.5, "Input", "5 frames, 2 s apart\nlogged stage positions\npixel size, dose, specimen")
    box(0.1, 1.2, 2.4, 1.5, "Output", "the cause and the reason\nthe onset frame\nsure or not sure")
    tests = [
        ("1  Detector defect", "Stays on the same pixel while the specimen moves?", "instrument"),
        ("2  Crystal fringes", "A sudden change of the fringes that smear cannot give?", "instrument"),
        ("3  Unlogged drift", "The image or its fringes move and the stage log does not?", "instrument"),
        ("4  Optics step", "A sudden step that no blur, astigmatism or smear explains?", "instrument"),
        ("5  Beam damage", "A growing change that no blur, astigmatism or smear explains?", "beam"),
    ]
    for k, (title, text, verdict) in enumerate(tests):
        y = 4.55 - 0.95 * k
        box(3.4, y, 5.8, 0.78, title, text, "#f9f9f9")
        arrow((9.25, y + 0.39), (9.85, y + 0.39))
        ax.text(9.95, y + 0.39, verdict, va="center", weight="bold")
        ax.text(9.55, y + 0.45, "yes", ha="center", va="bottom", fontsize=9, color=SOFT)
        if k:
            arrow((6.3, y + 0.94), (6.3, y + 0.8))
    arrow((2.55, 4.25), (3.35, 4.94))
    arrow((6.3, 0.73), (6.3, 0.42))
    ax.text(6.45, 0.57, "no to all", fontsize=9, color=SOFT, va="center")
    ax.text(6.3, 0.22, "sample", ha="center", va="center", weight="bold")
    fig.savefig(RESULTS / "1_method.png", bbox_inches="tight", facecolor="white")


def examples():
    cases = {c["case"]: c for c in read_cases(KIT / "data")}
    labels = read_labels(KIT / "data")
    evidence = {e["case"]: e for e in json.loads((RESULTS / "evidence.json").read_text())}
    fig, axes = plt.subplots(6, 5, figsize=(8, 11.5), gridspec_kw=dict(height_ratios=[1, 1.3] * 3, hspace=0.12))
    for n, (name, (cause, reading, color)) in enumerate(EXAMPLES.items()):
        assert labels[name] == cause.lower()
        s = load(KIT / "data", cases[name])
        low, high = np.percentile(s.frames, [1, 99])
        values = [100.0] + [100 * min(1, max(s, 0)) for s in similarity(evidence[name]["smear"][:4])]
        for k, (top, bottom) in enumerate(zip(axes[2 * n], axes[2 * n + 1])):
            top.bar(0, values[k], 0.7, color=color)
            top.text(0, values[k] + 2, f"{values[k]:.0f} %", ha="center", va="bottom", weight="bold")
            top.set(xlim=(-0.5, 0.5), ylim=(0, 130), xticks=[], yticks=[])
            top.spines[["top", "right", "left"]].set_visible(False)
            bottom.imshow(s.frames[k], cmap="gray", vmin=low, vmax=high)
            bottom.set(xticks=[], yticks=[])
            bottom.set_xlabel(f"Frame {k + 1}")
        axes[2 * n, 0].set_title(f"{cause}: {reading}", loc="left", weight="bold", fontsize=13, pad=-16)
    fig.suptitle(
        "similarity to frame 1 (%): the share of each frame's pattern that frame 1, moved by the stage log and changed\n"
        "by one named transformation (shift, blur, astigmatism, smear), explains",
        fontsize=10.5,
        color=SOFT,
        y=0.925,
    )
    fig.savefig(RESULTS / "2_three_causes.png", bbox_inches="tight", facecolor="white")


def scores():
    """Macro-F1 on the validation (120): synthetic recordings never used to set thresholds."""
    record = json.loads((RESULTS / "run_record.json").read_text())["scores"]
    comparison = json.loads((RESULTS / "comparison.json").read_text())
    validation = record["practice, seeds 21-24 (validation, majority vote)"]
    trained = "random forest, rule ratios without dose, trained on the {}"
    get = lambda name: comparison[name]["validation (120)"]["macro_f1"]
    panels = [
        (
            "Against other methods",
            [
                ("This method", validation["method"]["all"]),
                ("This method, same inputs as baseline", validation["same_inputs"]["all"]),
                ("Random forest, 600 synthetic labels", get(trained.format("tuning (600)"))),
                ("Random forest, 30 challenge labels", get(trained.format("test (30)"))),
                ("Supplied baseline", validation["baseline"]["all"]),
            ],
        ),
        (
            "Leaving one part out",
            [("Nothing left out", get("full method"))]
            + sorted(
                [
                    (f"No {label}", get(f"without {key}"))
                    for key, label in (
                        ("the drift test", "drift test"),
                        ("both fringe tests", "fringe tests"),
                        ("the step test", "optics-step test"),
                        ("the defect test", "defect test"),
                        ("the dose rule", "dose rule"),
                        ("the beam test", "beam test"),
                    )
                ],
                key=lambda row: -row[1],
            ),
        ),
        (
            "Fewer frames, same 98 recordings",
            [
                (f"{n} frames, {who}", comparison[f"first {n} frames, 98 of the validation (120)"][key]["macro_f1"])
                for n in (5, 4, 3)
                for key, who in (("method", "this method"), ("baseline", "baseline"))
            ],
        ),
    ]
    layout = dict(height_ratios=[5, 7, 6], hspace=0.35)
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 10), gridspec_kw=layout, sharex=True)
    for ax, (title, rows) in zip(axes, panels):
        names, values = zip(*rows)
        ax.barh(
            range(len(rows)),
            values,
            height=0.6,
            color=[BLUE if n == 0 or "this method" in name else GRAY for n, name in enumerate(names)],
        )
        for y, v in enumerate(values):
            ax.text(v + 1, y, str(int(v + 0.5)), va="center")
        ax.set_yticks(range(len(rows)), names)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlim(0, 100)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.xaxis.grid(True, color=LINE)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Macro-F1 on the validation (120): synthetic recordings not used to set thresholds")
    fig.savefig(RESULTS / "3_scores.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    method()
    examples()
    scores()
