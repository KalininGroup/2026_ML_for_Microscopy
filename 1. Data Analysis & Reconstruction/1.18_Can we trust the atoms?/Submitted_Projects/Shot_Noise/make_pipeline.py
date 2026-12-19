"""Graphical abstract: the trust layer as five steps, each panel drawn from real data.

theme: light (document) or dark (slides).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.ndimage import convolve, gaussian_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import make_hero as H  # noqa: E402
from make_twin_figs import THEMES  # noqa: E402
from noise_confidence import _IMMERKAER, fit_noise_model  # noqa: E402

ROOT = Path(__file__).resolve().parent
STARTER = ROOT.parent / "repos" / "DL4EM_michack3-trustworthy-atoms" / "outputs"


def main(theme="light"):
    C = THEMES[theme]
    image, truth = H.load()
    raw, z, keep, xy, r95, conf = H.trust(image)
    fig = plt.figure(figsize=(16, 4.6), facecolor=C["bg"])
    W = 0.150
    xs = [0.035 + i * 0.196 for i in range(5)]
    axes = [fig.add_axes([x, 0.2, W, W * 16 / 4.6]) for x in xs]
    crop = (slice(30, 100), slice(40, 110))
    ext = (40 - 0.5, 110 - 0.5, 100 - 0.5, 30 - 0.5)
    vmin, vmax = np.percentile(image, [1, 99.5])

    # 1 noise model
    ax = axes[0]
    e = convolve(image, _IMMERKAER, mode="reflect") / 6
    mu = gaussian_filter(image, 1.5)
    bins = np.quantile(mu, np.linspace(0, 1, 16))
    mids, var = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (mu >= lo) & (mu <= hi)
        if s.sum() > 30:
            mids.append(mu[s].mean()); var.append((1.4826 * np.median(np.abs(e[s] - np.median(e[s])))) ** 2)
    a, b = fit_noise_model(image)
    ax.scatter(mids, var, s=22, color=C["blue"], zorder=3)
    xx = np.linspace(0, max(mids) * 1.05, 50)
    ax.plot(xx, a * xx + b, color=C["aqua"], lw=2)
    ax.set_xlabel("local mean intensity", color=C["ink2"], fontsize=8.5)
    ax.set_ylabel("noise variance", color=C["ink2"], fontsize=8.5)
    ax.text(0.04, 0.92, "var = a·μ + b\n(shot noise)", transform=ax.transAxes, color=C["ink"], fontsize=9, va="top")

    # 2 support test
    ax = axes[1]
    ax.imshow(image[crop], cmap="gray", vmin=vmin, vmax=vmax, extent=ext)
    inb = (raw["xy"][:, 0] > 40) & (raw["xy"][:, 0] < 109) & (raw["xy"][:, 1] > 30) & (raw["xy"][:, 1] < 99)
    sc = ax.scatter(*raw["xy"][inb & keep].T, c=np.minimum(z[inb & keep], 40), cmap="Blues", vmin=0, vmax=40, s=40,
                    edgecolors=C["blue"], linewidths=0.8)
    ax.scatter(*raw["xy"][inb & ~keep].T, marker="x", s=40, c=C["orange"], lw=1.6)
    ax.text(0.03, 0.03, "blue: z > 5   orange: rejected", transform=ax.transAxes, color="#efefef", fontsize=8,
            bbox=dict(facecolor="#111418", alpha=0.7, edgecolor="none", pad=2))

    # 3 certified acceptance
    ax = axes[2]
    st = pd.read_csv(STARTER / "ladder500-test" / "per_image.csv")
    st = st[st.method == "raw"]
    tr = pd.read_csv(ROOT / "out" / "ladder500-test" / "eval-raw" / "per_image.csv")
    for df, colr in [(st, C["orange"]), (tr, C["blue"])]:
        d = df.sort_values(["image_confidence", "image_id"], ascending=[False, True])
        f = (d.f1 < 0.8).to_numpy()
        n = np.arange(1, len(f) + 1)
        ax.plot(n / len(f), np.cumsum(f) / n * 100, color=colr, lw=2.2)
    ax.axhline(5, color=C["ink2"], ls="--", lw=1)
    ax.set_ylim(0, 35)
    ax.set_xlabel("images accepted (fraction)", color=C["ink2"], fontsize=8.5)
    ax.text(0.03, 0.97, "% failing among accepted", transform=ax.transAxes, color=C["ink2"], fontsize=8, va="top")
    ax.text(0.97, 0.9, "starter", transform=ax.transAxes, color=C["orange"], ha="right", fontsize=9)
    ax.text(0.40, 0.08, "trust layer", transform=ax.transAxes, color=C["blue"], ha="left", fontsize=9)
    ax.text(0.03, 0.2, "≤ 5% certified", transform=ax.transAxes, color=C["ink2"], fontsize=8)

    # 4 precision with error circles
    ax = axes[3]
    ax.imshow(image[crop], cmap="gray", vmin=vmin, vmax=vmax, extent=ext)
    for (x, y), r in zip(xy, r95):
        if 40 < x < 109 and 30 < y < 99:
            ax.add_patch(Circle((x, y), r * 3, fill=False, ec=C["blue"], lw=1.4))
    ax.scatter(*truth.T, marker="+", s=50, c=C["aqua"], lw=1.6)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.text(0.03, 0.03, "95% circles ×3   + truth", transform=ax.transAxes, color="#efefef", fontsize=8,
            bbox=dict(facecolor="#111418", alpha=0.7, edgecolor="none", pad=2))

    # 5 decision
    ax = axes[4]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for i, (lab, colr, sub) in enumerate([("ACCEPT", C["blue"], "certified failure ≤ 5%"),
                                          ("ACQUIRE MORE", C["aqua"], "until error bars meet target"),
                                          ("FLAG", C["orange"], "unsupported atoms / low dose")]):
        y = 0.78 - i * 0.32
        ax.add_patch(FancyBboxPatch((0.04, y - 0.1), 0.92, 0.22, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc=colr, ec="none", alpha=0.9))
        ax.text(0.5, y + 0.04, lab, ha="center", va="center", color="#ffffff", fontsize=11, fontweight="bold")
        ax.text(0.5, y - 0.05, sub, ha="center", va="center", color="#ffffff", fontsize=8)

    titles = ["1  Noise from the image itself", "2  Is each atom there?", "3  Can I trust this image?",
              "4  Where exactly, and how sure?", "5  Decide"]
    subs = ["Poisson model, dose recovered within 3%", "matched-filter test at 5σ, raw data",
            "accept rule with certified failure rate", "joint fit + Cramer-Rao error circles", "label-free, per image"]
    for ax, t, s in zip(axes, titles, subs):
        ax.set_facecolor(C["bg"])
        for sp in ax.spines.values():
            sp.set_color(C["ink2"])
        ax.tick_params(colors=C["ink2"], labelsize=7.5)
        if ax in (axes[1], axes[3], axes[4]):
            ax.set_xticks([]); ax.set_yticks([])
            if ax is axes[4]:
                for sp in ax.spines.values():
                    sp.set_visible(False)
        ax.text(0, 1.2, t, transform=ax.transAxes, color=C["ink"], fontsize=11.5, fontweight="bold", va="bottom")
        ax.text(0, 1.08, s, transform=ax.transAxes, color=C["ink2"], fontsize=8.5, va="bottom")
    for i in range(4):
        x0 = xs[i] + W + 0.004
        fig.patches.append(FancyArrowPatch((x0, 0.45), (xs[i + 1] - 0.004, 0.45), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=18, color=C["ink2"], lw=1.5))
    fig.text(0.035, 0.04, "Wraps any atom finder or denoiser.  Labels are used only to evaluate, never by the method.",
             color=C["ink2"], fontsize=9)
    out = ROOT / "figures" / f"fig_pipeline{'_dark' if theme == 'dark' else ''}.png"
    fig.savefig(out, dpi=200, facecolor=C["bg"])
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "light")
