"""Figures for the Titan column L1 submission (document and video).

Reads only versioned or regenerable artifacts:
  outputs/run_L1_seed3/            raw images of practice seed 3
  submissions/titan-l1/data/profile_barrier.json  research/profile_barrier.py
  submissions/titan-l1/results.json  research/deliverable_results.py

Usage:
    python submissions/titan-l1/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / "figures"
RUN = ROOT / "outputs" / "run_L1_seed3"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220})

BLUE, ORANGE, GREY, RED = "#1f5fa8", "#e07b20", "#9a9a9a", "#c0392b"


def crop(shot: str, half: int = 32) -> np.ndarray:
    a = np.load(RUN / "images" / f"{shot}.npy").astype(float)
    cy, cx = np.unravel_index(np.argmax(a), a.shape)
    ys, xs = np.nonzero(a > 0.05 * a.max())
    cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    return a[cy - half:cy + half, cx - half:cx + half]


def fig_images() -> None:
    shots = [("L1-ref-013-a0", "projector 2 = 0.90"),
             ("L1-ref-000-a0", "nominal"),
             ("L1-ref-015-a0", "projector 2 = 1.03"),
             ("L1-ref-016-a0", "projector 2 = 1.10\n(grating near Nyquist)")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for ax, (shot, label) in zip(axes, shots):
        img = crop(shot)
        ax.imshow(np.sqrt(img), cmap="magma", interpolation="nearest")
        ax.set_title(label, fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Camera images of the 463 nm cross grating (64x64 px crops, "
                 "binning 4): one lens moved at a time", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_images.png")
    plt.close(fig)


def fig_barrier() -> None:
    d = json.loads((HERE / "data" / "profile_barrier.json").read_text())
    alpha = [r["alpha"] for r in d["rows"]]
    cost = [r["cost"] for r in d["rows"]]
    single = []
    for r in d["rows"]:
        c = sum(e["cost"] for e in r["worst_entries"]
                if e["shot_id"] == "L1-ref-016-a0"
                and e["observable"] == "log_magnification")
        single.append(c)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.semilogy(alpha, cost, "o-", color=BLUE, label="total data cost")
    ax.semilogy(alpha, np.maximum(single, 1e-1), "s--", color=RED,
                label="one entry: log M of\nprojector 2 = 1.10")
    ax.set_xlabel("path: best estimate (0) -> truth (1)")
    ax.set_ylabel("cost (chi^2 / 2)")
    ax.set_title("A 54x barrier, 82 % from one image", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIG / "fig_barrier.png")
    plt.close(fig)


def fig_results() -> None:
    d = json.loads((HERE / "results.json").read_text())
    seeds = [r["seed"] for r in d["seeds"]]
    nominal = [r["nominal"]["total"] for r in d["seeds"]]
    median = [r["median"]["total"] for r in d["seeds"]]
    shrunk = [r["median_shrunk"]["total"] for r in d["seeds"]]
    labels = [f"seed {s}" for s in seeds] + ["mean"]
    nominal.append(d["mean_total"]["nominal"])
    median.append(d["mean_total"]["median"])
    shrunk.append(d["mean_total"]["median_shrunk"])
    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    ax.bar(x - w, nominal, w, color=GREY, label="nominal design")
    ax.bar(x, median, w, color=ORANGE, label="median of 4 fits")
    ax.bar(x + w, shrunk, w, color=BLUE, label="+ shrinkage (submitted)")
    for xi, v in zip(x + w, shrunk):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("official total score")
    ax.set_ylim(0, 0.78)
    ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center",
              handlelength=1.0, columnspacing=0.8)
    ax.set_title("Same frozen protocol on 3 practice seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_results.png")
    plt.close(fig)


def fig_errors() -> None:
    d = json.loads((HERE / "results.json").read_text())
    names = list(d["seeds"][0]["error_over_prior_sigma"])
    mat = np.array([[r["error_over_prior_sigma"][n] for r in d["seeds"]]
                    for n in names])
    order = np.argsort(mat.mean(axis=1))
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    im = ax.imshow(mat[order], cmap="RdYlGn_r", vmin=0, vmax=2, aspect="auto")
    ax.set_yticks(range(len(names)), [names[i].replace("_mT_per_unit", "")
                                      for i in order], fontsize=6.5)
    ax.set_xticks(range(len(d["seeds"])),
                  [str(r["seed"]) for r in d["seeds"]], fontsize=7)
    ax.set_xlabel("practice seed", fontsize=7)
    for i, row in enumerate(mat[order]):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("|error| / prior sigma", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("Where the estimate fails", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_errors.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_images()
    fig_barrier()
    fig_results()
    fig_errors()
    print("figures written to", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
