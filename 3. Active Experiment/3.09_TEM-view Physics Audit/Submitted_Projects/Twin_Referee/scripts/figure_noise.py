"""Redraws docs/what_the_agent_saw.png from the saved images in evidence/m1/what_the_agent_saw.npz.

    python scripts/figure_noise.py

The three images are the autofocus scene (carbon support film, 224 x 224 pixels of 0.893 A) as TEM-view returns it to a script at
0.5 e/A2, and the same scene with TEM-view's own Poisson noise (fix 02) at 0.5 and at 20 e/A2. 0.5 e/A2 on a 0.893 A pixel is
0.40 electrons per pixel reaching the specimen; after the camera's efficiency of 0.9, 0.36 are counted. Bottom row: the logarithm of
each image's power spectrum, the rings the organisers' autofocus fits.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def spectrum(im, keep=0.5):
    f = np.fft.fftshift(np.abs(np.fft.fft2(im - im.mean())) ** 2)
    n = f.shape[0]
    h = int(n * keep / 2)
    return np.log(f[n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h] + 1e-12)


def show(ax, a, lo=1, hi=99):
    ax.imshow(a, cmap="gray", vmin=np.percentile(a, lo), vmax=np.percentile(a, hi), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    d = np.load(ROOT / "evidence/m1/what_the_agent_saw.npz")
    px = float(d["pixel_A"])
    ims = [d["as_supplied_0p5"], d["noise_0p5"], d["noise_20"]]
    tops = ["As TEM-view returns it\nto a script, 0.5 e/\u00c5\u00b2", "Same dose with TEM-view's\nown noise: 0.36 e\u207b per pixel",
            "With that noise, 20 e/\u00c5\u00b2:\n14 e\u207b per pixel"]
    bottoms = ["Power spectrum: the rings\nthe autofocus fits", "Rings gone", "Rings back"]
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6))
    for i, im in enumerate(ims):
        show(axes[0, i], im)
        axes[0, i].set_title(tops[i], loc="left", fontsize=8)
        show(axes[1, i], spectrum(im), 2, 99.5)
        axes[1, i].set_title(bottoms[i], loc="left", fontsize=8)
    n = 50 / px  # a 5 nm scale bar, in pixels
    axes[0, 0].plot([8, 8 + n], [212, 212], color="white", lw=2.5)
    axes[0, 0].text(8 + n / 2, 205, "5 nm", color="white", ha="center", va="bottom", fontsize=7)
    for ax, s in ((axes[0, 0], "a"), (axes[1, 0], "b")):
        ax.text(-0.12, 1.12, s, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(h_pad=1.5)
    out = ROOT / "docs" / "what_the_agent_saw.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
