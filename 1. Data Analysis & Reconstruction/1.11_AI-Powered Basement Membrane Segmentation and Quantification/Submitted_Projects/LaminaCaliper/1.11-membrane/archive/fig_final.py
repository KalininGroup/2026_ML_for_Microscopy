"""Final figures 01, 02, 03, 05 (04: fig_04_thickness.py, 06: fig_06 in this file
after the detector summary exists). Every number used in a legend is written
to results/figures_final/figure_numbers.txt.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import separation as sep
from profile_check import OUT
from profile_all import CASES

FIG = OUT / "figures_final"
FIG.mkdir(exist_ok=True)
TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"
C338, C551, C1561, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRIDC})
NUM = []
rng = np.random.default_rng(0)


def note(s):
    print(s)
    NUM.append(s)


def tidy(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRIDC, lw=0.7)


def panel(ax, letter):
    ax.text(-0.08, 1.04, letter, transform=ax.transAxes, fontsize=15, fontweight="bold",
            va="bottom", ha="left")


# ---------------------------------------------------------------- figure 01
def fig01():
    from sens_window import prepare
    groups = {"3.38": [], "5.51": [], "15.61": []}
    ex = None
    for c in CASES:
        d = prepare(c)
        groups[f"{d['px']:.2f}"].append(d["P"])
        if c[0] == "TEM 17":
            ex = d
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw=dict(width_ratios=[1, 1.5]))
    # A: crop of image 17 at point index 100, with profile line
    k = 100
    ro = ex["rows"][k]
    px = ex["px"]
    h = int(round(350 / px))
    r0, c0 = int(ro["row"]), int(ro["col"])
    from profile_all import load
    mask, img, _, _ = load(*CASES[2][1:])
    crop = img[r0 - h:r0 + h + 1, c0 - h:c0 + h + 1]
    a.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="none",
             extent=[-350, 350, 350, -350])
    a.contour(np.linspace(-350, 350, crop.shape[1]), np.linspace(-350, 350, crop.shape[0]),
              mask[r0 - h:r0 + h + 1, c0 - h:c0 + h + 1], [0.5], colors="yellow", linewidths=0.8)
    n = np.array([ro["normal_r"], ro["normal_c"]]) * ex["sg"][k]
    a.plot([-300 * n[1], 300 * n[1]], [-300 * n[0], 300 * n[0]], color=C338, lw=1.2)
    a.plot([-300 * n[1]], [-300 * n[0]], "o", color=C338, ms=5)
    a.plot([0, 0 + 100], [320, 320], color="white", lw=3)
    a.text(50, 300, "100 nm", color="white", ha="center", fontsize=9)
    a.set_axis_off()
    a.set_title("image 17 (3.38 nm/px): doctor's mask (yellow)\nand one measured profile (blue)",
                fontsize=10.5)
    panel(a, "A")
    # B: pooled oriented mean profile with 95% CI
    G = sep.GRID
    for g, col in (("3.38", C338), ("5.51", C551), ("15.61", GREY)):
        P = np.vstack(groups[g])
        m = P.mean(0)
        boots = np.array([P[rng.integers(0, len(P), len(P))].mean(0) for _ in range(500)])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        lab = {"3.38": "3.38 nm pixels, 4 images", "5.51": "5.51 nm pixels, 4 images",
               "15.61": "15.61 nm pixels, image 05"}[g]
        b.fill_between(G, lo, hi, color=col, alpha=0.25, lw=0)
        b.plot(G, m, color=col, lw=2, ls="--" if g == "15.61" else "-",
               label=f"{lab} (n = {len(P)} profiles)")
        iL = np.argmin(np.where((G >= -150) & (G <= -10), m, np.inf))
        iR = np.argmin(np.where((G >= 10) & (G <= 150), m, np.inf))
        ic = iL + np.argmax(m[iL:iR + 1])
        note(f"FIG01 {g}: n={len(P)} profiles; mean-profile troughs at {G[iL]:.0f} and {G[iR]:+.0f} nm "
             f"(distance {G[iR]-G[iL]:.0f} nm); bright max {m[ic]:.1f} at {G[ic]:+.0f} nm; "
             f"trough depths {m[ic]-m[iL]:.1f} / {m[ic]-m[iR]:.1f} grey; "
             f"95% CI half-width at troughs {(hi[iL]-lo[iL])/2:.1f} / {(hi[iR]-lo[iR])/2:.1f}")
    b.axvline(0, color=TEXT2, lw=0.8, ls=":")
    b.set_xlabel("position across the membrane, nm (0 = centre of the doctor's mask)")
    b.set_ylabel("mean grey level")
    b.legend(frameon=False, fontsize=9.5, loc="lower left")
    b.set_title("mean profile across the membrane, 95% confidence band", fontsize=10.5)
    tidy(b)
    panel(b, "B")
    fig.suptitle("Two dark lines with a brighter band between them, in the finer images but not in image 05",
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "01_structure_is_real.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure 02
def fig02():
    d = pd.read_csv(OUT / "synth_check.csv")
    d["distractor"] = d.distractor.astype(str) == "True"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for px, col in ((3.38, C338), (5.51, C551), (15.61, C1561)):
        x = d[(d.px == px) & (d.w == 40) & (~d.distractor) & (d.rule == "b")].sort_values("S")
        a.fill_between(x.S, x.q10, x.q90, color=col, alpha=0.2, lw=0)
        a.plot(x.S, x.bias, "o-", color=col, ms=3.5, lw=1.8, label=f"{px} nm pixels")
        big = x[x.S >= 100]
        note(f"FIG02A px {px} w40 rule b no distractor: S>=100 median bias range "
             f"{big.bias.min():+.1f}..{big.bias.max():+.1f}, 1-sigma scatter {big.err_actual.min():.1f}-"
             f"{big.err_actual.max():.1f}, readable {100*big.readable.min():.0f}-{100*big.readable.max():.0f}%, "
             f"coverage {100*big.coverage.median():.0f}%, fit fail {100*x.fit_fail.mean():.1f}%, "
             f"n=200 profiles per point")
    sem = d[(d.px == 7.0) & (d.w == 40) & (~d.distractor) & (d.rule == "b")]
    note(f"FIG02 SEM noise (7 nm, rule b, w40): readable {100*sem.readable.min():.0f}-{100*sem.readable.max():.0f}%")
    a.axhspan(-10, 10, color="0.92", zorder=0)
    a.axhline(0, color=TEXT, lw=0.6)
    a.set_ylim(-40, 100)
    a.set_xlabel("true distance between the two lines, nm")
    a.set_ylabel("measured − true distance, nm")
    a.set_title("no competing structure: rule (b), three pixel sizes", fontsize=10.5)
    a.legend(frameon=False, fontsize=9.5)
    tidy(a)
    panel(a, "A")
    for rule, col, ls, lab in (("a", GREY, "--", "rule (a): deepest dark line"),
                               ("b", TEXT, "-", "rule (b): nearest dark line > 3σ")):
        x = d[(d.px == 3.38) & (d.w == 40) & (d.distractor) & (d.rule == rule)].sort_values("S")
        b.fill_between(x.S, x.q10, x.q90, color=col, alpha=0.15, lw=0)
        b.plot(x.S, x.bias, "o", ls=ls, color=col, ms=3.5, lw=1.8, label=lab)
        at = x.set_index("S")
        note(f"FIG02B 3.38 w40 distractor rule {rule}: bias at S=100/150/200 = "
             f"{at.bias[100]:+.1f}/{at.bias[150]:+.1f}/{at.bias[200]:+.1f}")
    b.axhspan(-10, 10, color="0.92", zorder=0)
    b.axhline(0, color=TEXT, lw=0.6)
    b.set_xlabel("true distance between the two lines, nm")
    b.set_title("with a deeper dark structure 70 nm outside one line (3.38 nm pixels)", fontsize=10.5)
    b.legend(frameon=False, fontsize=9.5)
    tidy(b)
    panel(b, "B")
    fig.suptitle("The measurement recovers a known distance to within a few nm",
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "02_validated_1d.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure 03
def fig03():
    import synth_image as si
    t = si.build_truth()
    res = {}
    for px in (3.38, 5.51):
        img = np.load(OUT / f"synth_image_{px}.npy").astype(float)
        mask = np.load(OUT / f"synth_mask_{px}.npy")
        sep.RULE = "b"
        rows, *_ = sep.analyse_arrays(f"synth {px}", img, mask, px)
        ev = si.evaluate(t, rows, px)
        res[px] = (ev, img)
        pd.DataFrame(ev).to_csv(OUT / f"synth_image_points_{px}.csv", index=False)
        ok = [e for e in ev if e["readable"] and not e["near_gap"]]
        err = np.array([e["sep"] - e["S_true"] for e in ok])
        cont = [e for e in ev if not e["near_gap"]]
        fi = sum(not e["readable"] for e in cont)
        det = sum(any(not e["readable"] for e in ev if a - 10 <= e["s"] <= b + 10) for a, b in t["gaps"])
        gp = [e for e in ev if e["in_gap"]]
        note(f"FIG03 px {px}: points {len(ev)}; continuous readable n={len(err)}, median error "
             f"{np.median(err):+.1f} nm, 10-90% {np.percentile(err,10):+.1f}..{np.percentile(err,90):+.1f}, "
             f"within ±10 nm {100*np.mean(np.abs(err)<=10):.0f}%; gaps detected {det}/6; "
             f"false interruptions {fi}/{len(cont)} ({100*fi/len(cont):.1f}%); "
             f"gap points interrupted {sum(not e['readable'] for e in gp)}/{len(gp)}")
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    a = fig.add_subplot(gs[0, 0])
    ev, img = res[3.38]
    a.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none",
             extent=[0, 6, 6, 0])
    a.set_xlabel("µm"); a.set_ylabel("µm")
    a.set_title("synthetic image, 3.38 nm pixels (as the method sees it)", fontsize=10.5)
    panel(a, "A")
    b = fig.add_subplot(gs[0, 1])
    b.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none", extent=[0, 6, 6, 0])
    C, s, S = t["C"], t["s"], si.S_of(t["s"], t["L"])
    inside = (C[:, 0] >= 0) & (C[:, 0] <= 6000)
    sc = b.scatter(C[inside, 0][::30] / 1000, C[inside, 1][::30] / 1000, c=S[inside][::30], s=3,
                   cmap="viridis", vmin=60, vmax=200)
    for (g0, g1), gl in zip(t["gaps"], si.GAP_LEN):
        m = (s >= g0) & (s <= g1)
        b.plot(C[m, 0] / 1000, C[m, 1] / 1000 - 0.22, color="#ec4647", lw=3)
        b.text(C[m, 0].mean() / 1000, C[m, 1].mean() / 1000 - 0.33, f"{gl}", color="#ec4647",
               ha="center", fontsize=8.5)
    m = (s >= t["d1"][0]) & (s <= t["d1"][1])
    b.plot(C[m, 0] / 1000, C[m, 1] / 1000 + 0.25, color="#f2a600", lw=3)
    b.set_xlim(0, 6); b.set_ylim(6, 0)
    b.set_xlabel("µm")
    fig.colorbar(sc, ax=b, shrink=0.7, label="true distance between the lines, nm")
    b.set_title("truth: centre line, gaps (red, length in nm),\ncompeting line (yellow)", fontsize=10.5)
    panel(b, "B")
    c = fig.add_subplot(gs[1, :])
    for px, col, off in ((3.38, C338, 0), (5.51, C551, 0)):
        ev = res[px][0]
        ok = [e for e in ev if e["readable"]]
        c.errorbar([e["s"] / 1000 for e in ok], [e["sep"] - e["S_true"] for e in ok],
                   yerr=[e["sep_err"] for e in ok], fmt="o", ms=3, color=col, lw=0.7,
                   label=f"{px} nm pixels: readable point, ±1σ")
        bad = [e for e in ev if not e["readable"]]
        c.plot([e["s"] / 1000 for e in bad], [52 if px == 3.38 else 60] * len(bad), "x",
               color=col, ms=6, label=f"{px} nm pixels: interruption reported")
    for g0, g1 in t["gaps"]:
        c.axvspan(g0 / 1000, g1 / 1000, color="#ec4647", alpha=0.15, lw=0)
    c.axvspan(t["d1"][0] / 1000, t["d1"][1] / 1000, color="#f2a600", alpha=0.15, lw=0)
    c.axhspan(-10, 10, color="0.92", zorder=0)
    c.axhline(0, color=TEXT, lw=0.6)
    c.set_ylim(-70, 70)
    c.set_xlabel("position along the membrane, µm (true distance rises from 60 to 200 nm)")
    c.set_ylabel("measured − true distance, nm")
    c.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left")
    tidy(c)
    panel(c, "C")
    fig.suptitle("On an image with known truth, distances are right and every gap is found",
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "03_validated_2d.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- figure 05
def fig05():
    d = pd.read_csv(OUT / "separation_ruleb.csv")
    d = d[d.image.str.startswith("TEM") & d.readable]
    cal = pd.read_csv(OUT / "synth_check.csv")
    cal["distractor"] = cal.distractor.astype(str) == "True"
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, px, col, letter in ((axs[0], 3.38, C338, "A"), (axs[1], 5.51, C551, "B")):
        x = d[d.px.round(2) == px]
        fw = pd.concat([x.fwhm_left, x.fwhm_right]).dropna().values
        c8 = cal[(cal.px == px) & (cal.w == 8) & (~cal.distractor) & (cal.rule == "b") & (cal.S >= 100)].fwhm.median()
        c40 = cal[(cal.px == px) & (cal.w == 40) & (~cal.distractor) & (cal.rule == "b") & (cal.S >= 100)].fwhm.median()
        ax.hist(fw, bins=np.arange(0, 121, 3), color=col, alpha=0.7)
        ax.axvline(c8, color=TEXT, lw=2, ls=":")
        ax.text(c8 + 1.5, ax.get_ylim()[1] * 0.97, f"a true 8 nm line\nreads {c8:.0f} nm",
                fontsize=9, va="top")
        ax.axvline(c40, color=TEXT, lw=2, ls="--")
        ax.text(c40 + 1.5, ax.get_ylim()[1] * 0.97, f"a true 40 nm line\nreads {c40:.0f} nm",
                fontsize=9, va="top")
        q25, q50, q75 = np.percentile(fw, [25, 50, 75])
        hist, edges = np.histogram(fw, bins=np.arange(0, 121, 3))
        mode = edges[np.argmax(hist)] + 1.5
        note(f"FIG05 px {px}: n lines={len(fw)} (from {len(x)} readable profiles); median FWHM {q50:.1f} "
             f"(IQR {q25:.1f}-{q75:.1f}); most common bin {mode:.1f} nm; calibration 8 nm->{c8:.1f}, "
             f"40 nm->{c40:.1f}; share >120 nm {100*np.mean(fw>120):.1f}%")
        ax.set_xlim(0, 120)
        ax.set_xlabel("width of each dark line at half depth, nm")
        ax.set_title(f"{px} nm pixels: {len(fw)} dark lines", fontsize=10.5)
        tidy(ax)
        panel(ax, letter)
    axs[0].set_ylabel("number of dark lines")
    fig.suptitle("The most common dark line is wider than one cell membrane but thinner than a lamina densa",
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "05_what_are_the_lines.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure 04 numbers
def numbers04():
    d = pd.read_csv(OUT / "separation_ruleb.csv")
    for g in (3.38, 5.51):
        x = d[(d.px.round(2) == g) & d.image.str.startswith("TEM")]
        v = x[x.readable].sep.values
        b = np.median(rng.choice(v, (2000, len(v))), axis=1)
        q10, q90 = np.percentile(v, [10, 90])
        note(f"FIG04 {g}: {len(v)} of {len(x)} readable; median {np.median(v):.1f} nm, bootstrap 95% CI "
             f"{np.percentile(b,2.5):.1f}-{np.percentile(b,97.5):.1f}; 10-90% {q10:.0f}-{q90:.0f}; images "
             + ", ".join(sorted(x.image.unique())))
    x = d[d.image == "TEM 05"]
    note(f"FIG04 05: {int(x.readable.sum())} of {len(x)} readable, median {x[x.readable].sep.median():.0f} nm")


# ---------------------------------------------------------------- figure 06
def fig06():
    s = pd.read_csv(OUT / "detector_synth_summary.csv")
    for _, r in s.iterrows():
        note(f"FIG06 {r.version} px {r.px}: sigma {r.sigma}, found {100*r.found_share:.1f}%, false "
             f"{r.false_len_um} of {r.total_len_um} µm ({100*r.false_share:.1f}%), Dice band {r.dice_band}, "
             f"gap cover {r.gap_cover_150_500_50_350_100_250}, time {r.time_s} s")
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.4))
    for ax, fn, letter, title in (
            (axs[0], "detector_synth.png", "A", "v1: score from single profiles"),
            (axs[1], "detector_synth_v2.png", "B", "v2: profiles averaged over 200 nm along the line")):
        im = plt.imread(OUT / fn)
        ax.imshow(im[45:, :])   # drop the original title strip
        ax.set_axis_off()
        r = s[(s.version == ("v1" if letter == "A" else "v2")) & (s.px == 3.38)].iloc[0]
        ax.set_title(f"{title}\nfound {100*r.found_share:.0f}% of the membrane, "
                     f"{100*r.false_share:.0f}% of detections false", fontsize=11)
        panel(ax, letter)
    fig.suptitle("The two-line signature alone cannot find the membrane: texture matches it everywhere",
                 fontsize=13, x=0.02, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "06_detector.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["01", "02", "03", "04", "05"]
    for w in which:
        {"01": fig01, "02": fig02, "03": fig03, "04": numbers04, "05": fig05, "06": fig06}[w]()
    with open(FIG / "figure_numbers.txt", "a") as f:
        f.write("\n".join(NUM) + "\n")
