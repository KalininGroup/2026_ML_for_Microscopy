# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Regenerate the report figures from the eight saved simulated line scans."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE, RED, BLACK = "#1F5D95", "#AE3C20", "#202020"
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 8.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.35,
        "legend.frameon": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.labelpad": 3,
        "legend.handletextpad": 0.5,
        "legend.borderpad": 0.2,
        "legend.labelspacing": 0.2,
    }
)


def subplots(n, w=6.9, h=2.15):
    fig, axes = plt.subplots(1, n, figsize=(w, h), layout="constrained", squeeze=False)
    for k, ax in enumerate(axes[0]):
        ax.set_title(
            "(" + chr(97 + k) + ")", loc="left", weight="bold", fontsize=9, pad=4
        )
    return fig, axes[0]


def save(fig, name):
    fig.savefig(OUT / name, dpi=340, facecolor="white")
    plt.close(fig)


def afm():
    with (OUT.parent / "data/scans.csv").open() as f:
        r = list(csv.DictReader(f))
    data = {key: np.array([float(row[key]) for row in r]) for key in r[0]}
    x = data["x_nm"]
    fig, (a, b, c) = subplots(3, h=2.08)
    for ax in (a, b, c):
        ax.set(xlabel="Position (nm)", xlim=(0, 800), xticks=[0, 200, 400, 600, 800])
    a.plot(x, data["surface_nm"], color=BLACK)
    a.set(ylabel="Height (nm)", ylim=(-1.16, 0.45), yticks=[-1, -0.5, 0])
    a.axvspan(160, 320, facecolor="#d8e8f4")
    a.text(240, 0.13, "Inclusion", ha="center", color=BLUE, fontsize=8)
    a.text(555, 0.13, "Recess", ha="center", fontsize=8)
    for load, label, col, ls in [
        ("high", "1 nN", RED, "-"),
        ("low", "0.125 nN", BLUE, "--"),
    ]:
        z = data[f"slow_{load}_z_nm"]
        b.plot(x, z - z[:20].mean(), color=col, label=label, ls=ls)
    b.set(ylabel="Apparent height (nm)", ylim=(-1.14, 0.57), yticks=[-1, -0.5, 0])
    b.legend(
        title="Applied load",
        title_fontsize=8,
        loc="upper center",
        fontsize=7.5,
        ncol=2,
        columnspacing=1.2,
        handlelength=1.6,
    )
    for typ, label, col, ls in [
        ("sticky", "0.25 nN", RED, "-"),
        ("slow", "0 nN", BLACK, "--"),
    ]:
        z = data[f"{typ}_recovered_nm"]
        c.plot(x, z - z[:20].mean(), color=col, label=label, ls=ls)
    c.set(ylabel="Estimated height (nm)", ylim=(-1.14, 0.57), yticks=[-1, -0.5, 0])
    c.legend(
        title="Adhesive force",
        title_fontsize=8,
        loc="upper center",
        fontsize=7.5,
        ncol=2,
        columnspacing=1.2,
        handlelength=1.6,
    )
    save(fig, "contact.png")
    fig, (a, b) = subplots(2, h=2.08)
    for ax in (a, b):
        ax.set(
            xlim=(400, 580), xlabel="Position (nm)", xticks=[400, 440, 480, 520, 560]
        )
        ax.axvline(480, ls=":", color="#838383", lw=1)
    for key, label, col, ls in [
        ("fast_high_z_nm", "Forward", BLUE, "-"),
        ("reverse_high_z_nm", "Reverse", RED, "--"),
    ]:
        z = data[key]
        a.plot(x, z - z[0], label=label, color=col, ls=ls)
    a.set(ylabel="Scanner position (nm)", ylim=(-1.15, 0.18))
    a.legend(fontsize=8, loc="center right")
    for typ, label, col, ls in [
        ("slow", "24 updates", BLACK, "--"),
        ("fast", "1 update", BLUE, "-"),
    ]:
        b.plot(x, data[f"{typ}_low_mean_force_nn"], label=label, color=col, ls=ls)
    b.set(ylabel="Mean force (nN)", ylim=(-0.018, 0.154), yticks=[0, 0.05, 0.10, 0.125])
    b.legend(fontsize=8, loc="center left")
    save(fig, "feedback.png")


if __name__ == "__main__":
    afm()
