"""Build the artifact montage used on page 2 of the hackathon summary.

Reads the raw temtwin frames produced by the artifact study (defocus, beam
damage, support film and tilt series) and renders one labelled strip:

    python3 archive_code/build_summary_artifact_figure.py [--artifact-dir DIR]

The raw frame archives (defocus_frames.npz, damage_frames.npz, tilt_frames.npz,
explore_S1_thin/thick.npy) live with the artifact study in output/artifact_report/
and are too large to keep in the repository; the rendered PNG is committed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "output" / "visualisations"

NAVY = "#0B3C49"
TEAL_DARK = "#00616E"
CORAL = "#B94A32"
GREY = "#5C6E74"


def crop(frame, width=300, height=190):
    h, w = frame.shape
    y0, x0 = (h - height) // 2, (w - width) // 2
    return frame[y0:y0 + height, x0:x0 + width]


def show(ax, frame, title, note, bad):
    f = crop(np.asarray(frame, dtype=float))
    lo, hi = np.percentile(f, [0.5, 99.5])
    ax.imshow(f, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(CORAL if bad else TEAL_DARK)
        s.set_linewidth(1.1)
    ax.set_title(title, fontsize=7.0, color=NAVY, pad=2.2)
    ax.set_xlabel(note, fontsize=6.6, color=CORAL if bad else GREY, labelpad=2.5)


def main(artifact_dir: Path):
    defocus = np.load(artifact_dir / "defocus_frames.npz")
    damage = np.load(artifact_dir / "damage_frames.npz")
    tilt = np.load(artifact_dir / "tilt_frames.npz")
    thin = np.load(artifact_dir / "explore_S1_thin.npy")
    thick = np.load(artifact_dir / "explore_S1_thick.npy")

    columns = [
        ("Defocus / Fresnel fringes",
         (defocus["-42"], "\u221242 nm underfocus", "reads 3.4\u20133.7 nm", False),
         (defocus["42"], "+42 nm overfocus", "contrast inverts \u2014 reads 17.0 nm", True)),
        ("Beam damage with dose",
         (damage["kv300_1"], "300 kV, first frame", "601 e/\u00c5\u00b2 \u2014 reads 7.92 nm", False),
         (damage["kv300_24"], "300 kV, 48 s later", "14,412 e/\u00c5\u00b2 \u2014 reads 8.05 nm, noisier", True)),
        ("Amorphous support film",
         (thick, "5.7 nm tube, 80 kV", "wall bands clear \u2014 detected", False),
         (thin, "0.9 nm tube, same film", "buried in grain \u2014 0 detections", True)),
        ("Stage tilt",
         (tilt["0.0"], "0\u00b0 tilt", "3 segments, 3.4\u20133.8 nm", False),
         (tilt["0.1"], "5.7\u00b0 tilt", "out of focal plane \u2014 0 detections", True)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(9.8, 3.05))
    fig.subplots_adjust(left=0.010, right=0.990, top=0.780, bottom=0.085,
                        wspace=0.07, hspace=0.58)
    for col, (heading, good, bad) in enumerate(columns):
        for row, (frame, title, note, is_bad) in enumerate((good, bad)):
            show(axes[row][col], frame, title, note, is_bad)
        x = (axes[0][col].get_position().x0 + axes[0][col].get_position().x1) / 2
        fig.text(x, 0.915, heading, ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    fig.text(0.010, 0.975,
             "Top row: the usable condition.   Bottom row: the same tube with the artifact.",
             ha="left", fontsize=7.6, color=GREY)

    VIS.mkdir(parents=True, exist_ok=True)
    out = VIS / "summary_artifacts.png"
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=ROOT / "output" / "artifact_report")
    main(ap.parse_args().artifact_dir)
