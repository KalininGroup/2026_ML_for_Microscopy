"""Switching bias map of series HH.

State of a pixel = sign of the smoothed signed response: "favored" is the out-of-plane
polarization sign that grows under positive tip bias, "unfavored" the opposite sign. For each pixel the single
step "unfavored before frame k, favored from frame k on" that disagrees with
the fewest frames gives the switching frame k. k = 0 means already favored
at the start; k = N means never switched. Agreement = fraction of frames that fit.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

import originstyle as ls
from load import PROCESSED, ROOT, load
from quicklook import signed_response
from register import align, common_window, drift_shifts

FIG = ROOT / "figures"
SIGMA, AGREE = 1.0, 0.9   # smoothing (pixels), minimum agreement


def fit_single_step(favored):
    """favored: bool (frames, ny, nx). Return (k, agreement, reverse_agreement)."""
    n = len(favored)
    ones = np.concatenate([np.zeros((1,) + favored.shape[1:], int), np.cumsum(favored, 0)])
    k = np.arange(n + 1)[:, None, None]
    wrong = ones + (n - k) - (ones[-1] - ones)     # 1s before k plus 0s from k on
    reverse = n - wrong                            # same step in the opposite sense
    return wrong.argmin(0), 1 - wrong.min(0) / n, 1 - reverse.min(0) / n


def classify(r, sigma=SIGMA, agree=AGREE):
    """0 = already favored, 1 = switched, 2 = never switched, 3 = unclear,
    4 = switched in the opposite direction (favored to unfavored)."""
    favored = np.stack([gaussian_filter(x, sigma) if sigma else x for x in r]) < 0
    k, a, rev = fit_single_step(favored)
    cls = np.where(k == 0, 0, np.where(k == len(r), 2, 1))
    cls[a < agree] = 3
    cls[(rev > a) & (rev >= agree)] = 4
    return k, a, cls, favored


def maps_figure(h0, h1, favored, vmap, cls, size):
    """Top: topography of the first and last frame and its change. Bottom: states and map."""
    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 9.6), layout="constrained",
                           sharex=True, sharey=True)
    kw = dict(origin="lower", extent=[0, size[1], 0, size[0]], interpolation="nearest")
    h0, h1 = h0 - np.median(h0), h1 - np.median(h1)
    lo, hi = np.percentile([h0, h1], [1, 99])
    for a, h in zip(ax[0], (h0, h1)):
        im = a.imshow(h, cmap="gray", vmin=lo, vmax=hi, **kw)
    fig.colorbar(im, ax=ax[0, 1], label="Height (nm)")
    lim = np.percentile(np.abs(h1 - h0), 99)
    im = ax[0, 2].imshow(h1 - h0, cmap="coolwarm", vmin=-lim, vmax=lim, **kw)
    fig.colorbar(im, ax=ax[0, 2], label="Height change (nm)")
    two = ListedColormap(["#d9a066", "#4a6fa5"])
    ax[1, 0].imshow(favored[0], cmap=two, vmin=0, vmax=1, **kw)
    ax[1, 1].imshow(favored[-1], cmap=two, vmin=0, vmax=1, **kw)
    code = np.select([cls == 0, cls == 2, cls == 3, cls == 4], [0.0, 1, 2, 3], np.nan)
    ax[1, 2].imshow(code, cmap=ListedColormap(["#e6e6e6", "#000000", "#e377c2", "#d62728"]),
                    vmin=0, vmax=3, **kw)
    im = ax[1, 2].imshow(np.where(cls == 1, vmap, np.nan), cmap="viridis", **kw)
    fig.colorbar(im, ax=ax[1, 2], label="Tip bias (V)")
    for a, t in zip(ax.flat, ["Topography, first", "Topography, last", "Height change",
                              "State, first", "State, last", "Switching bias"]):
        a.set_title(t)
    for a in ax[1]:
        a.set_xlabel("x (µm)")
    for a in ax[:, 0]:
        a.set_ylabel("y (µm)")
    fig.legend(handles=[Patch(color="#d9a066", label="Unfavored"),
                        Patch(color="#4a6fa5", label="Favored"),
                        Patch(color="#e6e6e6", label="Favored from start"),
                        Patch(color="#000000", label="Never switched"),
                        Patch(color="#d62728", label="Switched back"),
                        Patch(color="#e377c2", label="Unclear")],
               loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(FIG / "hh_switching_map.png", dpi=200)
    plt.close(fig)


def main():
    s, m = load("HH")
    v, n = m.bias_V.values, len(m)
    shifts, check = drift_shifts(s["height"])
    win = (slice(None),) + common_window(shifts)
    print("window", win[1:], "| chained vs 5-frame drift, max disagreement (px):", check.max(0).round(2))
    r = align(signed_response(s, m, "HH") * 1e12, shifts)[win]
    h = align(s["height"] * 1e9, shifts)[win]
    assert np.isfinite(r).all() and np.isfinite(h).all()

    k, agree, cls, favored = classify(r)
    vmap = np.where(cls == 1, v[np.minimum(k, n - 1)], np.nan)
    area = [np.mean(cls == c) for c in range(5)]
    print("area: already %.3f switched %.3f never %.3f unclear %.3f opposite %.3f" % tuple(area))
    sw = cls == 1
    q = np.percentile(vmap[sw], [10, 25, 50, 75, 90])
    print("switching bias percentiles 10/25/50/75/90:", q)
    prev_max = np.r_[-np.inf, np.maximum.accumulate(v)[:-1]]
    not_new = v <= prev_max
    share = not_new[k[sw]].mean()
    print(f"switched in frames not exceeding the earlier maximum bias: {share:.2f} "
          f"of switched area, in {not_new[1:].sum()} of {n - 1} frames")
    lower = v < prev_max
    lower[0] = False
    print(f"  of which at a strictly lower bias: {lower[k[sw]].mean():.2f} in {lower.sum()} frames")
    newly = np.array([np.mean(sw & (k == i)) for i in range(n)])
    for i in range(1, n):
        print(f"  #{i:2d} {v[i]:5.1f} V new {newly[i] * 100:5.2f}% {'(not above earlier max)' if not_new[i] else ''}")

    print("Robustness (smoothing px, agreement): switched area, median bias, "
          "pixels within 0.5 V of the reference")
    for sig in (0, 1, 2):
        for ag in (0.85, 0.9, 0.95):
            k2, _, c2, _ = classify(r, sig, ag)
            both = sw & (c2 == 1)
            dv = np.abs(v[k2[both]] - v[k[both]])
            print(f"  {sig} {ag}: {np.mean(c2 == 1):.3f}  {np.median(v[k2[c2 == 1]]):.1f} V  "
                  f"{np.mean(dv <= 0.5):.2f}")
    print("Bias-dependent background: signed response in areas that never change state")
    for c, name in ((0, "favored from start"), (2, "never switched")):
        mean = r[:, cls == c].mean(1)
        slope, icpt = np.polyfit(v, mean, 1)
        print(f"  {name}: first {mean[0]:.2f} last {mean[-1]:.2f} pm, slope {slope:.3f} pm/V")

    px = m.pixel_m[0] * 1e6
    maps_figure(h[0], h[-1], favored, vmap, cls, (h.shape[1] * px, h.shape[2] * px))
    np.savez_compressed(PROCESSED / "HH_switching.npz", k=k, vmap=vmap, cls=cls, agree=agree,
                        shifts=shifts, rows=[win[1].start, win[1].stop], cols=[win[2].start, win[2].stop])

    ls.apply(12)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    frac = favored.mean((1, 2))
    ax[0].plot(m.frame, v, "-s", ms=5, color=ls.K)
    ax[0].set(xlabel="Frame", ylabel="Tip bias (V)")
    ax[1].plot(m.frame, frac, "-s", ms=5, color=ls.K)
    ax[1].set(xlabel="Frame", ylabel="Favored area fraction")
    up = ~not_new
    up[0] = False
    ax[2].plot(m.frame[1:], 100 * newly[1:], "-", color=ls.GREY)
    ax[2].plot(m.frame[up], 100 * newly[up], "s", ms=6, color=ls.K, label="new maximum bias")
    ax[2].plot(m.frame[not_new], 100 * newly[not_new], "o", ms=6, color=ls.R,
               label="not above earlier maximum")
    ax[2].legend(loc="upper right")
    ax[2].set(xlabel="Frame", ylabel="Newly switched area (%)")
    for a, t in zip(ax, "abc"):
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.2 * (hi - lo))
        ls.label(a, f"({t})")
    fig.savefig(FIG / "hh_switching_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
