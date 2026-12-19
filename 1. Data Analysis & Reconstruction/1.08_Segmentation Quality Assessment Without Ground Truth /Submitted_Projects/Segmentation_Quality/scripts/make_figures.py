"""Figures for the write-up and video: python scripts/make_figures.py -> docs/figures/

Numbers are read from results/ where a table exists; the rest are copied from
results/validation/report.txt of the frozen run (17 Dec 2026), as noted below.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "docs" / "figures"
OURS, BASE, TEXT, MUTED = "#257de0", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT,
                     "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})


def bars(ax, labels, values, ours_index, fmt, xmax, title, xlabel):
    """Horizontal bars, ours highlighted, values labelled at the bar end."""
    y = range(len(labels))[::-1]
    colors = [OURS if i == ours_index else BASE for i in range(len(labels))]
    ax.barh(list(y), values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for yi, v, i in zip(y, values, range(len(labels))):
        ax.text(max(v, 0) + xmax * 0.015, yi, fmt(v), va="center", color=TEXT,
                fontweight="bold" if i == ours_index else "normal")
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)


def per_roi(name):
    return pd.read_csv(RESULTS / "validation" / f"per_roi_{name}.csv")


def fig_results():
    ves, pla = per_roi("vesicles"), per_roi("placenta")
    lam = pd.read_csv(RESULTS / "lamellae" / "proofread_answers.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    bars(axes[0], ["Unlabeled", "Labelled volume alone", "PCA score (no training)", "Random order"],
         [ves["spearman"].mean(), ves["volume_spearman"].mean(), ves["pca_spearman"].mean(), 0],
         0, lambda v: f"{v:.2f}", 1.1, "Vesicles (5 volumes with truth)", "Spearman with true Dice")
    bars(axes[1], ["Unlabeled", "Labelled volume alone", "PCA score (no training)", "Random order"],
         [pla["spearman"].mean(), pla["volume_spearman"].mean(), pla["pca_spearman"].mean(), 0],
         0, lambda v: f"{v:.2f}", 1.1, "Placenta (2 volumes with truth)", "Spearman with true Dice")
    # shuffled-answer accuracy: results/validation/report.txt (5 shuffles)
    bars(axes[2], ["Unlabeled", "Always label A", "Guessing", "Trained on shuffled answers"],
         [100 * lam["correct"].mean(), 100 * (lam["proofread"] == "A").mean(), 25, 23.9],
         0, lambda v: f"{v:.0f}%", 110, "Lamellae (169 images)", "Proofread label found")
    fig.suptitle("How well Unlabeled ranks, tested only on data it never trained on",
                 x=0.01, ha="left", fontsize=14, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "1_results.png")
    plt.close(fig)


def fig_dice_lost():
    ves, pla = per_roi("vesicles"), per_roi("placenta")
    a = pd.read_csv(RESULTS / "lamellae" / "proofread_answers.csv").set_index("image_id")
    q = pd.read_csv(RESULTS / "lamellae" / "quality_alarm.csv")
    q["p"] = [a.at[i, f"p_{s}"] for i, s in zip(q["image_id"], q["slot"])]
    g = q.groupby("image_id")
    lam_ours = g.apply(lambda d: d["true_dice"].max() - d["true_dice"].iloc[d["p"].argmax()],
                       include_groups=False).mean()
    lam_rand = g["true_dice"].apply(lambda d: d.max() - d.mean()).mean()
    fig, axes = plt.subplots(1, 3, figsize=(15, 2.6))
    for ax, title, ours, rand in (
            (axes[0], "Vesicles", ves["dice_lost"].mean(), ves["random_dice_lost"].mean()),
            (axes[1], "Placenta", pla["dice_lost"].mean(), pla["random_dice_lost"].mean()),
            (axes[2], "Lamellae", lam_ours, lam_rand)):
        bars(ax, ["Unlabeled's top pick", "Random pick"], [ours, rand], 0,
             lambda v: f"{v:.3f}", 0.065, title, "Dice lost vs the true best candidate")
    fig.suptitle("What taking Unlabeled's first choice costs (lower is better)",
                 x=0.01, ha="left", fontsize=14, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "2_dice_lost.png")
    plt.close(fig)


def fig_robustness():
    """Placenta, one damage kind left out of training (WL011). Values from
    results/validation/report.txt; 'one kind per copy' from the backup report."""
    kinds = ["bites", "cuts", "erosion", "noise", "dilation", "network"]
    old = [0.061, 0.415, 0.622, 0.646, 0.793, 0.890]
    new = [0.585, 0.573, 0.573, 0.793, 0.793, 0.951]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(kinds))
    ax.bar([i - 0.2 for i in x], old, 0.38, color=BASE, label="One damage kind per copy (first version)",
           edgecolor="white", linewidth=2)
    ax.bar([i + 0.2 for i in x], new, 0.38, color=OURS, label="Kinds also combined (final)",
           edgecolor="white", linewidth=2)
    for i, (o, n) in enumerate(zip(old, new)):
        ax.text(i - 0.2, o + 0.02, f"{o:.2f}", ha="center", fontsize=9, color=MUTED)
        ax.text(i + 0.2, n + 0.02, f"{n:.2f}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(list(x), [f"without\n{k}" for k in kinds])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Spearman with true Dice (WL011)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Placenta: still works when a kind of damage was never seen in training",
                 loc="left", color=TEXT)
    fig.savefig(OUT / "3_robustness_placenta.png")
    plt.close(fig)


def fig_strategy():
    review = RESULTS / "review_priority.csv"
    counts = pd.read_csv(review)["tier"].value_counts() if review.exists() else {}
    steps = [("All candidates",
              "ranked best-first\nin every volume or image\n(the submission)", "#eef4fc"),
             ("Tier 1: nothing usable",
              f"{counts.get(1, 0)} items\nno lamella label passes\nthe alarm; vesicle top\n"
              "pick misplaced", "#fde8e8"),
             ("Tier 2: top pick doubtful",
              f"{counts.get(2, 0)} items\nchosen label flagged, odd\npatch or low confidence;\n"
              "PCA cross-check disagrees", "#fff3dc"),
             ("Tier 3: where to look",
              f"{counts.get(3, 0)} items\nflagged regions of the 3D\ntop picks; flagged labels\n"
              "that are not chosen", "#eef4fc")]
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (head, body, color) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i + 0.05, 0.06), 0.8, 0.86, boxstyle="round,pad=0.02",
                                    fc=color, ec="#cccccc"))
        ax.text(i + 0.45, 0.8, head, ha="center", fontsize=11.5, fontweight="bold", color=TEXT)
        ax.text(i + 0.45, 0.42, body, ha="center", va="center", fontsize=10, color=TEXT,
                linespacing=1.5)
        if i < 3:
            ax.annotate("", (i + 1.03, 0.5), (i + 0.89, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))
    ax.set_title("Where an expert should look first (results/review_priority.csv, top to bottom)",
                 loc="left", color=TEXT)
    fig.savefig(OUT / "4_review_strategy.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (fig_results, fig_dice_lost, fig_robustness, fig_strategy):
        make()
        print("ok", make.__name__)
