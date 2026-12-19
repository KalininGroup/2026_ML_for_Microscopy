"""Depth posterior figure: p(depth) for the tomograms whose depth was in question, from the depth
scans, with the depths the final fit chose on the three reconstructions marked.

    python scripts/make_posterior_figure.py --out docs/figures/kd/depth_posterior.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from depth_posterior import curve, posterior  # noqa: E402

NM = 4.0
C = np.array([33.5, 275.5, 275.5, 1.0])
INK, INK2, GRID = "#1f2933", "#52606d", "#e4e7eb"
OV, PAD = "#7b8794", "#d9480f"  # overlap only / outside counted in full
REC = {"isonet": ("#1f2933", "o"), "raw": ("#2f6fb0", "s"), "deconv": ("#0a7a1a", "D")}
TEMPS = {"j_ov": 1.0, "j_pad": 4.0}  # calibrated in results/improvements/depth_posterior*/summary.md


def ts(name):
    return re.search(r"ts_(\d+)", name).group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tomos", nargs="+", default=["003", "001", "002", "005", "010"])
    ap.add_argument("--out", default="docs/figures/kd/depth_posterior.png")
    args = ap.parse_args()
    scan = {ts(k): v for k, v in json.loads(Path("results/depth_scan_isonet/depth_scan.json").read_text()).items()}
    fin = {s: {ts(k): v for k, v in json.loads(Path(f"results/joint_final_{s}/results.json").read_text()).items()}
           for s in REC}
    fig, axs = plt.subplots(1, len(args.tomos), figsize=(3.1 * len(args.tomos), 3.3), sharey=True)
    dens = {}
    for t in args.tomos:
        for key in TEMPS:
            z, J, _ = curve(scan[t], key)
            dens[t, key] = (NM * z, posterior(J, TEMPS[key]) / (NM * np.median(np.diff(z))))  # per nm
    ymax = 1.1 * max(d.max() for _, d in dens.values())
    for ax, t in zip(axs, args.tomos):
        for key, col, lab in (("j_ov", OV, "box overhang ignored"), ("j_pad", PAD, "overhang counted in full")):
            ax.plot(*dens[t, key], color=col, lw=2, label=lab)
        for k, (s, (col, mk)) in enumerate(REC.items()):
            zc = (np.asarray(fin[s][t]["matrix"]) @ C)[0] - 0.2  # box centre on the depth-scan axis
            ax.scatter(NM * zc, -ymax * (0.07 + 0.05 * k), color=col, marker=mk, s=34, clip_on=False, zorder=3,
                       label=f"final fit, {s}" if t == args.tomos[0] else None)
        lab = fin["isonet"][t]["reliability"]
        ax.set_title(f"ts_{t}  ({lab})", loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlim(-30, 130)
        ax.set_ylim(-ymax * 0.22, ymax)
        ax.set_xlabel("box centre depth (nm)", fontsize=9.5, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.axhline(0, color="#9aa5b1", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=INK2)
    axs[0].set_ylabel("probability per nm", fontsize=9.5, color=INK2)
    axs[0].set_yticks([v for v in axs[0].get_yticks() if 0 <= v <= ymax])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("How sure is each depth?  p(depth) from the 3D score; markers = depth chosen on each reconstruction",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
