"""Figure: where each QMC reference lands when fitted with the IPT library, against real data.
Numbers are the logged ones (lab log entries 41, 54); nothing is recomputed here.

    python scripts/a_figure_strain.py          # writes figures/a_strain_signature.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "a_strain_signature.png"

# (label, fraction fitted at w0/w1 = 0.7, fraction fitted at eps >= 9, n, is_real)
ROWS = [
    ("Real STM data\n(±40 mV fits, entry 41)", 15 / 16, 13 / 16, 16, True),
    ("Unstrained QMC, 11.6 K", 0 / 120, 120 / 120, 120, False),
    ("Strained + relaxed QMC, 11.6 K", 120 / 120, 120 / 120, 120, False),
    ("Ordered QMC, 5.8 K", 0 / 120, 120 / 120, 120, False),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
REAL, REF = "#666666", "#257de0"          # neutral for real data, categorical slot 1 for references


def panel(ax, col, title, subtitle):
    labels = [r[0] for r in ROWS][::-1]
    vals = [r[col] for r in ROWS][::-1]
    colors = [REAL if r[4] else REF for r in ROWS][::-1]
    y = range(len(ROWS))
    ax.barh(list(y), vals, height=0.56, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + 0.02 if v < 0.9 else v - 0.02, yi, f"{v:.0%}", va="center",
                ha="left" if v < 0.9 else "right", fontsize=11,
                color=TEXT if v < 0.9 else "white", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=10.5, color=TEXT)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=TEXT2)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=TEXT2, va="bottom")


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    panel(a1, 1, "Fitted at w0/w1 = 0.7", "the strain signature: only the strained calculation matches real data")
    panel(a2, 2, "Fitted at ε ≥ 9 (true ε = 6)", "the approximate theory inflates ε for every calculation")
    a2.tick_params(axis="y", labelleft=False)
    fig.suptitle("Fitting accurate reference calculations with the IPT theory library, as we fit real data",
                 x=0.01, ha="left", fontsize=14, color=TEXT, fontweight="bold", y=0.995)
    fig.text(0.01, 0.01, "QMC rows: 120 synthetic maps each, organisers' forward model at medium and hard distortion, "
             "|V_b| ≤ 40 mV, gate −20..20 V (lab log entry 54). One strained calculation (0.15 %, with relaxation).",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.965))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
