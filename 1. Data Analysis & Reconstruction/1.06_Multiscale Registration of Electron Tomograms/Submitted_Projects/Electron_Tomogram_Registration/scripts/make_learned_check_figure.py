"""Learned channel (trained on medium-vs-medium pairs only) as an independent cross-check:
2D margin per placed tomogram, existing channels vs learned.

    python scripts/make_learned_check_figure.py --out docs/figures/kd/learned_check.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, INK2, GRID = "#1f2933", "#52606d", "#e4e7eb"
SERIES = [("fused_classical", "intensity + membrane", "#7b8794", "o"),
          ("learned", "learned alone", "#2f6fb0", "s"),
          ("fused_all", "all three fused", "#d9480f", "D")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/improvements/learned_synthetic/learned_synthetic.csv")
    ap.add_argument("--out", default="docs/figures/kd/learned_check.png")
    a = ap.parse_args()
    d = pd.read_csv(a.csv, dtype={"tomogram": str})
    m = d[d.margin_z.notna()].pivot(index="tomogram", columns="channel", values="margin_z")
    m = m.sort_values("fused_classical")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = range(len(m))
    for i, t in enumerate(m.index):
        v = m.loc[t, [c for c, *_ in SERIES]]
        ax.plot([v.min(), v.max()], [i, i], color=GRID, lw=3, zorder=1)
    for col, lab, c, mk in SERIES:
        ax.scatter(m[col], y, s=55, color=c, marker=mk, edgecolor="white", lw=1, zorder=3,
                   label=f"{lab} (mean {m[col].mean():.1f})")
    ax.axvline(4, color=INK2, ls="--", lw=1)
    ax.text(4.4, len(m) - 0.6, "label threshold 4 z", fontsize=9, color=INK2)
    ax.set_yticks(list(y), [f"ts_{t}" for t in m.index], fontsize=9.5, color=INK2)
    ax.set_xlabel("2D margin Δ: correct spot above the best wrong spot (z)", fontsize=10, color=INK2)
    ax.set_title("Learned channel, never trained on a high-mag tomogram: same spot for all 12, wider margins",
                 loc="left", fontsize=11.5, color=INK)
    ax.set_xlim(0, max(36, m.values.max() + 2))
    ax.grid(axis="x", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
