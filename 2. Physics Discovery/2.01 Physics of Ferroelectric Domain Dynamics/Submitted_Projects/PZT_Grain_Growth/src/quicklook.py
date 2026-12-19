"""Data check figures: frames of all channels, phase histograms, signed response, drift.

Signed response: r = A cos(phase - axis), where axis is the phase of one of the two
antiparallel lobes (fixed per series, read off the histograms). DD phases are first
corrected for the lock-in PhaseOffset change from 90 to -90 deg after frame 56.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation

import originstyle as ls
from load import ROOT, load

FIG = ROOT / "figures"
AXIS = {"CC": 137.0, "DD": 137.0, "HH": 37.0}
SHOW = {"CC": [0, 10, 21, 40, 55, 80], "DD": [0, 20, 37, 47, 56, 57], "HH": [0, 8, 10, 11, 22, 38]}
HIST = {"CC": [0, 10, 37, 55], "DD": [6, 37, 47, 60], "HH": [0, 22, 38]}


def corrected_phase(stacks, meta):
    """Phase referred to the PhaseOffset of frame 0, wrapped to [-90, 270) deg."""
    off = meta["PhaseOffset"].values
    return (stacks["phase"] + (off[0] - off)[:, None, None] + 90) % 360 - 90


def signed_response(stacks, meta, tag):
    return stacks["amplitude"] * np.cos(np.deg2rad(corrected_phase(stacks, meta) - AXIS[tag]))


def drift(height, pixel):
    """Cumulative drift (nm) from frame-to-frame registration of band-passed topography."""
    h = [gaussian_filter(x, 1) - gaussian_filter(x, 12) for x in height * 1e9]
    step = [phase_cross_correlation(a, b, upsample_factor=20, normalization=None)[0]
            for a, b in zip(h[:-1], h[1:])]
    return np.vstack([[0, 0], -np.cumsum(step, axis=0)]) * pixel * 1e9


def frames_figure(tag, stacks, meta):
    plt.rcParams.update({"font.family": "Arial", "font.size": 12})
    idx = SHOW[tag]
    h, a = stacks["height"] * 1e9, stacks["amplitude"] * 1e12
    size = meta["ScanSize"].iloc[0] * 1e6
    rows = [("Height (nm)", h, "gray", np.percentile(h[idx], [1, 99])),
            ("Amplitude (pm)", a, "viridis", (0, np.percentile(a[idx], 99))),
            ("Raw phase (°)", stacks["phase"], "twilight_shifted", (-90, 270))]
    fig, ax = plt.subplots(3, len(idx), figsize=(14.5, 7.4), layout="constrained")
    for r, (name, arr, cmap, (lo, hi)) in enumerate(rows):
        for c, i in enumerate(idx):
            im = ax[r, c].imshow(arr[i], origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                                 extent=[0, size, 0, size], interpolation="nearest")
            ax[r, c].set(xticks=[], yticks=[])
            if r == 0:
                ax[r, c].set_title(f"#{i}   {meta.bias_V[i]:+.1f} V", fontsize=12)
        fig.colorbar(im, ax=ax[r, :], label=name, pad=0.01)
    ax[2, 0].set_xlabel(f"{size:.0f} µm")
    fig.savefig(FIG / f"check_{tag}_frames.png", dpi=150)
    plt.close(fig)


def print_checks(data):
    """Numbers quoted in NOTES.md."""
    s, m = data["DD"]
    d = np.abs((np.diff(s["phase"], axis=0) + 180) % 360 - 180)
    print(f"DD raw phase, frame 56->57: {np.mean(d[56] > 90):.0%} of pixels change by > 90 deg, "
          f"median change {np.median(d[56]):.0f} deg")
    r, v = signed_response(s, m, "DD") * 1e12, m.bias_V.values
    k = slice(31, 47)  # return branch, +9.5 to -5.5 V
    mean = r[k].mean((1, 2))
    slope, icpt = np.polyfit(v[k], mean, 1)
    print(f"DD return branch: slope {slope:.2f} pm/V, zero at {-icpt / slope:.1f} V, "
          f"R2 {np.corrcoef(v[k], mean)[0, 1] ** 2:.3f}")
    ps, pi = np.polyfit(v[k], r[k].reshape(len(mean), -1), 1)
    print("  per-pixel slope, 5/50/95 percentiles:", np.percentile(ps, [5, 50, 95]).round(2))
    rows = s["amplitude"][46:49].mean(2) * 1e12
    for i, row in zip(range(46, 49), rows):
        print(f"DD frame {i}: row-mean amplitude every 16 rows (pm)", row[::16].round(0))
    for t, (s, m) in data.items():
        f = (signed_response(s, m, t) > 0).mean((1, 2))
        h = [(gaussian_filter(x, 1) - gaussian_filter(x, 12)).std() for x in s["height"] * 1e9]
        print(f"{t}: positive-lobe fraction first {f[0]:.2f} last {f[-1]:.2f}; "
              f"band-passed height rms first {h[0]:.2f} last {h[-1]:.2f} nm")


def main():
    FIG.mkdir(exist_ok=True)
    data = {t: load(t) for t in ("CC", "DD", "HH")}
    for t, (s, m) in data.items():
        frames_figure(t, s, m)
    ls.apply(12)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (t, (s, m)), lab in zip(axes, data.items(), "abc"):
        p = corrected_phase(s, m)
        for i, c in zip(HIST[t], ls.SERIES):
            d, e = np.histogram(p[i], bins=120, range=(-90, 270), density=True)
            ax.plot((e[1:] + e[:-1]) / 2, d, color=c, label=f"#{i}, {m.bias_V[i]:+.1f} V")
        ax.set(xlabel="Phase (deg)", ylabel="Density (1/deg)", xlim=(-90, 270))
        ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
        ls.label(ax, f"({lab}) {t}")
        ax.legend(loc="upper center")
    fig.savefig(FIG / "check_phase_histograms.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (t, (s, m)), lab in zip(axes, data.items(), "abc"):
        r, v = signed_response(s, m, t).mean((1, 2)) * 1e12, m.bias_V.values
        if t == "HH":
            new = v > np.r_[-np.inf, np.maximum.accumulate(v)[:-1]]
            ax.plot(v, r, "-", color=ls.GREY, lw=1.0)
            ax.plot(v[new], r[new], "s", ms=6, color=ls.K, label="new maximum bias")
            ax.plot(v[~new], r[~new], "o", ms=6, color=ls.R, label="not above earlier maximum")
            ax.legend(loc="lower left")
        else:
            k, n = int(np.argmax(v)), int(np.argmin(v))
            for seg, c, mk, name in ((slice(0, k + 1), ls.SERIES[0], "s", "1. up"),
                                 (slice(k, n + 1), ls.SERIES[1], "o", "2. down"),
                                 (slice(n, None), ls.SERIES[2], "^", "3. back up")):
                ax.plot(v[seg], r[seg], "-" + mk, ms=5, color=c, label=name)
            ax.legend(loc="upper right")
            ax.set_ylim(top=1.2 * ax.get_ylim()[1])
        ax.axhline(0, **ls.REF)
        ax.set(xlabel="Tip bias (V)", ylabel="Mean signed response (pm)")
        ls.label(ax, f"({lab}) {t}")
    fig.savefig(FIG / "check_signed_response.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, (t, (s, m)), lab in zip(axes, data.items(), "abc"):
        d = drift(s["height"], m.pixel_m[0])
        ax.plot(m.frame, d[:, 1], "-", color=ls.SERIES[0], label="$x$ (fast)")
        ax.plot(m.frame, d[:, 0], "--", color=ls.SERIES[1], label="$y$ (slow)")
        ax.axhline(0, **ls.REF)
        ax.set(xlabel="Frame", ylabel="Cumulative drift (nm)")
        ls.label(ax, f"({lab}) {t}, {m.pixel_m[0] * 1e9:.1f} nm/pixel")
        ax.legend(loc="lower left")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
        print(t, "max |drift| nm", np.abs(d).max(0).round(0), "end", d[-1].round(0))
    fig.savefig(FIG / "check_drift.png", dpi=200)
    plt.close(fig)
    print_checks(data)


if __name__ == "__main__":
    main()
