"""Harder benchmark figure: true error of each synthetic tomogram (smooth distortion, dose blur,
shallow depth) by label.

    python scripts/make_hard_figure.py --out docs/figures/kd/hard_benchmark.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"reliable": "#0aac23", "uncertain": "#e8a200", "unreliable": "#dc3c3d"}
INK, INK2, GRID = "#1f2933", "#52606d", "#e4e7eb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/improvements/hard_bench/benchmark_summary.csv")
    ap.add_argument("--out", default="docs/figures/kd/hard_benchmark.png")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    d = d[d.kind == "synthetic"]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.axhspan(0.3, 4, color="#e2f5e5", zorder=0)
    ax.text(-0.45, 3.3, "≤ 1 medium-mag voxel (4 nm)", ha="left", fontsize=9.5, color="#0a7a1a")
    levels = sorted(d.target_ncc.unique(), reverse=True)
    rng = np.random.default_rng(0)
    for lab in ("reliable", "uncertain", "unreliable"):
        g = d[d.reliability == lab]
        if not len(g):
            continue
        x = [levels.index(v) + rng.uniform(-0.25, 0.25) for v in g.target_ncc]
        ax.scatter(x, g.true_error_nm, s=60, color=COL[lab], edgecolor="white", lw=1.2, zorder=3,
                   label=f"{lab} ({len(g)})")
    ax.set_yscale("log")
    ax.set_ylim(0.3, max(60.0, 1.6 * float(d.true_error_nm.max())))
    ax.set_xlim(-0.5, len(levels) - 0.5)
    ax.set_xticks(range(len(levels)), [f"true-pose NCC {v:.2f}" for v in levels], fontsize=10, color=INK2)
    ax.set_ylabel("true error, worst corner (nm, log)", fontsize=10, color=INK2)
    rel = d[d.reliability == "reliable"].true_error_nm
    n4 = int((rel <= 4).sum())
    head = (f"all {len(rel)} labelled reliable are within {rel.max():.1f} nm" if n4 == len(rel) else
            f"{n4} of {len(rel)} labelled reliable within 4 nm (worst {rel.max():.1f} nm)")
    ax.set_title(f"Harder synthetic tests (warped, blurred, shallow): {head}", loc="left", fontsize=11.5, color=INK)
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
