"""Main figure: pixels fixed in advance, direct detection against rebuilding first, and one failure. python figure_fixed.py   (after same_pixels.py; downloads two images)
Example: the first image of the test list, centre of the image. Failure: the test image with most marked defects that are not selenium, window around the densest group."""
import json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from crystal import *
from direct import match
H = pathlib.Path(__file__).resolve().parent; T = json.load(open(H / "results/same_pixels.json")); Z = np.load(H / "results/found.npz"); F = .25; W = 230
INK, GREY, GREEN, RED, YELLOW = "#191919", "#666666", "#00d084", "#ff4d4f", "#ffd400"
STYLE = {"direct, network": ("#f2a600", "D", "-"), "direct, crystal fit": ("#8a8a8a", "o", "-"), "rebuilt by network": ("#257de0", "s", "--"), "rebuilt linearly": ("#ee7fac", "v", "--")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c8c8c8", "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": GREY})


def show(a, i, method, f, r0, c0, title, names=False):
    """Smoothed full image (for the eye only), with what the method reported: right, invented, missed. Returns the three numbers for the whole image."""
    I, d = load(i); J = gaussian_filter(I, 1.3); x = Z[f"{method}/{f}/{i}"] / 8; h = match(x, d); d = d - .5; ok = h >= 0; lost = np.setdiff1d(np.arange(len(d)), h[ok]); box = lambda p: p[((p > [r0 + 3, c0 + 3]) & (p < [r0 + W - 3, c0 + W - 3])).all(1)]
    a.imshow(J, cmap="gray", vmin=np.quantile(J, .005), vmax=np.quantile(J, .998)); a.set_xlim(c0, c0 + W); a.set_ylim(r0 + W, r0)
    a.scatter(*box(x[ok]).T[::-1], s=230, fc="none", ec=GREEN, lw=2.4); a.scatter(*box(x[~ok]).T[::-1], s=230, fc="none", ec=RED, lw=2.4); a.scatter(*box(d[lost]).T[::-1], s=110, marker="x", c=YELLOW, lw=2.4)
    a.set_title(title, loc="left", fontsize=11.5, color=INK); a.set_xlabel(f"whole image: {ok.sum()} right, {(~ok).sum()} invented, {len(lost)} missed", loc="left", fontsize=10.5); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]


def window(i):
    """Corner of the window, away from the border, that holds most defects that are not selenium, and these defects."""
    n = load(i)[1][Z[f"not_selenium/{i}"]] - .5; e = W / 2 + 8; c = max(n[((n > e) & (n < N - e)).all(1)], key=lambda q: (np.abs(n - q).max(1) < W / 2 - 10).sum()); near = n[np.abs(n - c).max(1) < W / 2 - 10]
    r0, c0 = np.clip((near.min(0) + near.max(0)) / 2 - W / 2, 8, N - W - 8); return r0, c0, near


if __name__ == "__main__":
    plt.switch_backend("Agg")
    test = split()[2]; i = int(test[0]); worst = int(max(test, key=lambda k: len(Z[f"not_selenium/{k}"]))); fetch(i, worst); fig, ax = plt.subplots(2, 3, figsize=(14, 10.6), dpi=130); o = (N - W) // 2
    I, d = load(i); M = mask(i, F); a = ax[0, 0]; J = np.where(M, I, np.nan); cm = plt.get_cmap("gray").copy(); cm.set_bad("#123a63"); a.imshow(J, cmap=cm, vmin=np.quantile(I, .005), vmax=np.quantile(I, .998), interpolation="nearest"); a.set_xlim(o, o + W); a.set_ylim(o + W, o); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
    a.set_title(f"Measured: {100*F:.0f} % of the pixels, fixed in advance", loc="left", fontsize=11.5, color=INK); a.set_xlabel("blue: never measured", loc="left", fontsize=10.5); a.plot([o + 8, o + 8 + 48.5], [o + W - 8] * 2, color="white", lw=4); a.text(o + 32, o + W - 12, "1 nm", color="white", ha="center", va="bottom", fontweight="bold")
    show(ax[0, 1], i, "direct, network", F, o, o, "Direct: network, no rebuilding"); show(ax[0, 2], i, "rebuilt by network", F, o, o, "Rebuilt first, then detected")
    r0, c0, near = window(worst)
    show(ax[1, 2], worst, "direct, crystal fit", 1., r0, c0, "Failure: missing atoms that are not selenium"); ax[1, 2].scatter(near[:, 1], near[:, 0], s=520, marker="s", fc="none", ec=YELLOW, lw=1.6)
    q = [r for r in T if r["method"] == "direct, crystal fit" and r["pixels"] == 1][0]; ax[1, 2].set_xlabel(ax[1, 2].get_xlabel() + f"\ncrystal fit, 100 % of the pixels: it finds {q['not_selenium_found']} of the\n{q['not_selenium']} defects of this kind (squares) in 30 images", loc="left", fontsize=10.5)
    g = ax[1, 0].get_gridspec(); [x.remove() for x in ax[1, :2]]; a = fig.add_subplot(g[1, :2])
    for k, (c, m, ls) in STYLE.items(): R = [r for r in T if r["method"] == k]; X = [100 * r["pixels"] for r in R]; a.plot(X, [r["f1"] for r in R], ls, color=c, marker=m, ms=7, lw=2.2, mec="white", label=k); a.fill_between(X, [r["lo"] for r in R], [r["hi"] for r in R], color=c, alpha=.15, lw=0)
    a.axhline(.9, color=INK, lw=.8, ls=":"); a.text(2, .915, "F1 0.90", color=INK, fontsize=10); a.set_xscale("log"); a.set_xticks([2, 5, 10, 25, 35, 50, 70, 100], ["2", "5", "10", "25", "35", "50", "70", "100"]); a.minorticks_off(); a.set_ylim(0, 1.03); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False)
    a.set_xlabel("pixels measured, % of the image (same pixels for every method)"); a.set_ylabel("F1 of the defects (1 = perfect)"); a.set_title("How many fixed pixels are needed? 30 test images", loc="left", fontsize=11.5, color=INK); a.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.text(.012, .977, "Green ring: right.  Red ring: invented.  Yellow cross: missed.  The images under the rings are the full ones, smoothed, only for the eye.", fontsize=11.5, color=GREY, va="center"); fig.tight_layout(rect=(0, 0, 1, .955), h_pad=2.2); fig.savefig(H / "fixed_pixels.png")
