"""Render the three aggregate figures from the reviewed JSON exports alone."""
import argparse
import json
from io import StringIO
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none",
                     "svg.hashsalt": "A1", "axes.spines.top": False, "axes.spines.left": False,
                     "axes.spines.right": False, "axes.spines.bottom": False,
                     "xtick.color": "#466072", "ytick.color": "#243b4a", "text.color": "#152e40",
                     "axes.labelcolor": "#314e62", "xtick.major.size": 0, "ytick.major.size": 0})
INK, BLUE, TEAL, ORANGE, LIGHT = "#18384c", "#325db5", "#007970", "#ba491f", "#e6edf2"
NAMES = dict(official="Official", nominal="A1 nominal", affine="Affine",
             shrink="Regularized affine", offset="Offset", scale="Scale",
             joint="All five terms", curve="Affine + curvature",
             tip="Affine + tip gating", bias="Affine + bias shift",
             known="Known, A1", direct="Known, direct")


def page(title, subtitle, category, h=7.5):
    fig = plt.figure(figsize=(13, h), facecolor="white")
    fig.text(.05, .945, category, color=TEAL, fontsize=11, weight="bold")
    fig.text(.05, .882, title, fontsize=21, weight="bold")
    fig.text(.05, .837, subtitle, fontsize=12, color="#455f71")
    return fig


def vector(fig, path):
    # Keep Matplotlib path line breaks, remove trailing blanks for Git.
    buffer = StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    with path.open("x") as f:
        for line in buffer.getvalue().splitlines():
            f.write(line.rstrip() + "\n")


def finish(fig, folder, stem, note, run, preview):
    fig.text(.05, .071, note, fontsize=10, color=INK)
    fig.text(.05, .029, "Cascade Hunters   /   Mirrored IPT   /   " + run,
             fontsize=8.5, color="#516675")
    vector(fig, folder / (stem + ".svg"))
    if preview:
        fig.savefig(folder / (stem + ".png"), dpi=115)
    plt.close(fig)


def tuning(data, dest, preview):
    arms = [s.split("/")[-1] for s in data["order"]]
    rows = data["rows"]
    fig = page("Near hits by difficulty and weighted score",
               "Same 60 synthetic maps for every method. Weighted rates give easy, medium and hard maps weights of 1, 2 and 3.",
               "01    /    FIXED TUNING SET")
    y = np.arange(len(arms))[::-1]
    for j, metric in enumerate(("overall", "easy", "medium", "hard")):
        ax = fig.add_axes([.214 + j*.193, .19, .17, .55])
        ax.set_title(("Weighted", "Easy", "Medium", "Hard")[j], fontsize=13,
                     loc="left", pad=13, color=INK, weight="bold")
        ax.set(xlim=(0, 1.4), ylim=(-.52, len(arms)-.48))
        ax.set_xticks([0, .5, 1], ["0", "50%", "100%"], fontsize=9)
        labels = [NAMES[rows[a]["source"]] if a == "extension" else NAMES[a] for a in arms]
        ax.set_yticks(y, labels if j == 0 else [], fontsize=11)
        ax.tick_params(axis="y", pad=12)
        ax.axhline(len(arms) - 2.5, lw=1, color="#aebfcd")
        for i, arm in enumerate(arms):
            r = rows[arm]
            col = (INK if i < 2 else TEAL if arm == data["decision"] else BLUE)
            rate = r["metrics"]["overall"] if j == 0 else r["metrics"][metric]["near"]
            label = f"{100 * rate:.1f}%" if j == 0 else f"{round(rate*20)}/20"
            ax.barh(y[i], 1., .32, color=LIGHT)
            ax.barh(y[i], rate, .32, color=col)
            ax.text(1.05, y[i], label, color=col, va="center", fontsize=10,
                    weight="bold" if arm == data["decision"] else "normal")
    note = "Dark bars show the two controls. "
    if data["decision"]:
        note += "Teal marks the recommendation. "
    note += "Only aggregate rates are available for tuning."
    # Use multiple lines for the full canonical IDs.
    fig.text(.05, .129, note, fontsize=10)
    ids = [rows[a]["id"] for a in arms]
    for line, k in enumerate(range(0, len(ids), 3)):
        fig.text(.05, .093 - .025*line, "   /   ".join(ids[k:k+3]), fontsize=8,
                 color="#52697a", family="monospace")
    vector(fig, dest / "tuning.svg")
    if preview:
        fig.savefig(dest / "tuning.png", dpi=115)
    plt.close(fig)


def injections(data, dest, preview):
    fig = page("Recovery under known instrument distortions",
               "Each of 12 templates contributes one clean map, two affine maps and one map with five simultaneous distortions.",
               "02    /    NOISE-FREE THEORY CONTROLS", h=9)
    arms = ("nominal", "direct", "known", "affine", "joint")
    colors = (INK, "#6a7782", "#6a7782", BLUE, TEAL)
    groups = ("clean", "affine", "combined")
    titles = ("Clean", "Affine shifts", "Five terms")
    axes = [fig.add_axes([left, .13, width, .62]) for left, width in
            [(.235, .15), (.422, .15), (.613, .15), (.795, .15)]]
    for j, ax in enumerate(axes):
        ax.set_title(("Exact hits", "Near hits", "Offset MAE", "Scale MAE")[j],
                     loc="left", fontsize=12, pad=11, weight="bold")
        ax.set_xlim(0, 1.42 if j < 2 else 1.55)
        ax.set_ylim(-.7, 16.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for g, group in enumerate(groups):
            rows = data["groups"][group]
            for a, arm in enumerate(arms):
                y = 16 - 6*g - a
                r = rows[arm]
                if j < 2:
                    metric = ("exact", "near")[j]
                    val = r["metrics"][metric]
                    label = f'{r["metrics"][metric+"_n"]}/{r["metrics"]["n"]}'
                else:
                    val = r["mae"][("b", "a")[j-2]]
                    label = f"{val:.3f}"
                    val /= 1.0 if j == 2 else .6
                if j == 0:
                    ax.text(-.11, y, NAMES[arm], ha="right", va="center", color=colors[a])
                    if a == 0:
                        ax.text(-1.78, y-2, titles[g], ha="center", va="center",
                                rotation=90, color=INK, weight="bold", fontsize=11)
                ax.barh(y, 1., .22, color=LIGHT)
                ax.barh(y, val, .22, color=colors[a])
                ax.text(1.055, y, label, va="center", color=colors[a], fontsize=10)
            if g < 2:
                ax.axhline(y-1, color="#c9d8df", lw=.9)
        ax.set_xlabel(("Fraction of views", "Fraction of views", "V   ·   full bar 1 V",
                       "V per filling   ·   full bar 0.6")[j], fontsize=9, labelpad=6)
    finish(fig, dest, "injections",
           "Known arms receive the injected coordinates. MAE averages absolute error within each source, then over the 12 sources.",
           data["run"], preview)

def competition(data, dest, preview):
    d = data["ambiguity"]
    profile = d["profile"]
    fig = page("Affine registration also helps competing templates",
               "Each clean reference is compared with 85 different material triples. The right panel follows the closest competing pair.",
               "03    /    DIRECTED SIMILARITY ON 12 CLEAN REFERENCES")
    left = fig.add_axes([.066, .235, .335, .49])
    left.set_title("Mean of the best correlations", loc="left", weight="bold", pad=24)
    left.set(xlim=(.848, 1.022), ylim=(-.58, 2.55))
    left.set_xticks([.85, .9, .95, 1.])
    left.set_xlabel("Pearson correlation", labelpad=9)
    left.set_yticks([])
    left.grid(axis="x", lw=.8, color=LIGHT)
    for y, key, label in ((2, "correct", "Generating material"), (1, "rival", "Strongest wrong triple"),
                          (0, "distant", "Strongest outside near range")):
        a, b = [d[arm][key]["mean"] for arm in ("nominal", "affine")]
        left.text(.85, y+.31, label, fontsize=11, weight="bold", color=INK)
        left.plot([a, b], [y, y], color=INK, lw=2, zorder=3)
        left.scatter(a, y, color=BLUE, s=115, zorder=4)
        left.scatter(b, y, color=ORANGE, marker="D", s=42, zorder=5)
        left.text(.85, y-.26, f"{a:.4f}  →  {b:.4f}", fontsize=10)
    left.scatter([], [], s=55, color=BLUE, label="Nominal")
    left.scatter([], [], s=42, color=ORANGE, marker="D", label="Affine")
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.04, - .31), ncol=2, fontsize=10)
    ax = fig.add_axes([.502, .235, .444, .49])
    ax.set_title("Offset optimized at each gate scale", loc="left", weight="bold", pad=24)
    ax.set_xlim(8.74, 10.26)
    ax.set_xlabel("Gate scale  (V per filling)", labelpad=9)
    ax.set_ylabel("Pearson correlation", labelpad=8)
    ax.grid(axis="y", color=LIGHT)
    ax.axvline(9.5, color="#90a6b2", ls=":", zorder=0)
    ax.set_xticks([8.76, 9.1, 9.5, 9.9, 10.24])
    for key, label, color, style in (("all_max", "Best of 86", "#8098a7", "--"),
                                      ("true", "Source", BLUE, "-"),
                                      ("rival", "Closest rival", ORANGE, "-")):
        ax.plot(profile["a"], profile[key], style, color=color, linewidth=2.3 if key != "all_max" else 1.7,
                label=label, marker="o" if key != "all_max" else None, markersize=3.3)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.05, -.31), ncol=3, fontsize=10)
    finish(fig, dest, "competition",
           f'{d["wrong_increased"]} of {d["wrong_count"]:,} wrong matches improved. '
           f'The closest rival peaked at {d["strongest_after"]:.4f}. '
           f'The top label changed {profile["switches"]} times across 33 scales.',
           data["run"], preview)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?", default=os.environ.get("A1_OUTPUT"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not args.destination or args.destination.resolve() != args.destination.absolute():
        parser.error("Provide a regular destination directory")
    args.destination.mkdir(exist_ok=True, parents=True)
    for stem in ("tuning", "injections", "competition"):
        for ext in ("svg", "png"):
            path = args.destination / f"{stem}.{ext}"
            if path.exists() or path.is_symlink():
                parser.error("Use a fresh output folder")
    for stem, draw in (("tuning", tuning), ("controls", injections), ("controls", competition)):
        data = json.loads((args.source / f"{stem}.json").read_text())
        data["run"] = json.loads((args.source / "sources.json").read_text())[stem]["run"]
        draw(data, args.destination, args.preview)


if __name__ == "__main__":
    main()
