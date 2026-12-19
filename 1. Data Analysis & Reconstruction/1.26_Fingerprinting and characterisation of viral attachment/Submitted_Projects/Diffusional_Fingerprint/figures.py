"""
Figures for the fingerprinting analysis.

Colours come from the validated reference palette of the dataviz skill, used in slot
order (blue, orange, aqua, yellow). Scatter panels use at most the first three slots,
which are the ones that clear the all-pairs colour-vision gates; the four motion states
appear only in stacked bars (adjacent pairs) and carry direct labels, because three of
the four slots sit below 3:1 contrast on a white surface.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.patches import Patch      # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
STATE_C = {"immobile": SLOT[0], "confined": SLOT[1], "free": SLOT[2], "directed": SLOT[3]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

PRETTY = {"alpha": "α (anomalous exponent)", "log_msd1": "log MSD(1 frame)",
          "log_Rg": "log radius of gyration", "straightness": "straightness",
          "turn_meancos": "turning-angle correlation", "nongauss": "non-Gaussian param.",
          "asphericity": "asphericity", "msd_ratio_8_1": "MSD(8)/MSD(1)",
          "sigma_loc_um": "localisation noise σ", "switch_rate_pooled_s": "switching rate",
          "frac_multistate": "fraction multi-state",
          "occ_immobile": "occupancy immobile", "occ_confined": "occupancy confined",
          "occ_free": "occupancy free", "occ_directed": "occupancy directed"}


def pretty(names):
    return [PRETTY.get(n, n.replace("_", " ")) for n in names]
STATES = ["immobile", "confined", "free", "directed"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def fig_length_artifact(tracks_full: pd.DataFrame, out):
    """Why a fixed window is needed: state fractions depend on track length, and track
    length depends on condition."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    bins = [0, 20, 40, 80, 160, 320, 10**9]
    lab = ["<20", "20-40", "40-80", "80-160", "160-320", ">320"]
    t = tracks_full.copy()
    t["bin"] = pd.cut(t["n_seg_points"], bins, labels=lab)
    for i, (cl, g) in enumerate(t.groupby("cell_line")):
        s = g.groupby("bin", observed=True)["occ_immobile"].mean()
        ax.plot(range(len(s)), s.values, "-o", color=SLOT[i], lw=2, ms=6, label=cl)
        ax.annotate(cl, (len(s) - 1, s.values[-1]), xytext=(6, 0),
                    textcoords="offset points", color=SLOT[i], fontweight="bold", va="center")
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_xlim(-0.3, len(lab) + 1.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("track length (localisations)")
    ax.set_ylabel("mean immobile fraction")
    ax.set_title("State fractions rise with track length")
    _grid(ax)

    ax = axes[1]
    order = (tracks_full.groupby("condition")["n_seg_points"].median().sort_values().index)
    lo, hi = np.inf, 0.0
    for i, c in enumerate(order):
        v = pd.to_numeric(tracks_full.loc[tracks_full["condition"] == c,
                                          "n_seg_points"], errors="coerce").dropna().to_numpy(float)
        ax.scatter(np.median(v), i, color=SLOT[0], s=45, zorder=3)
        ax.hlines(i, np.percentile(v, 25), np.percentile(v, 75), color=SLOT[0], lw=3, zorder=2)
        ax.hlines(i, np.percentile(v, 10), np.percentile(v, 90), color=SLOT[0], lw=1, zorder=1)
        lo, hi = min(lo, np.percentile(v, 10)), max(hi, np.percentile(v, 90))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xscale("log")
    ax.set_xlim(lo * 0.8, hi * 1.25)
    ax.axvline(40, color=INK2, lw=1, ls="--")
    ax.annotate("40-point window", (40, -0.45), xytext=(5, 0),
                textcoords="offset points", color=INK2, fontsize=8, va="center")
    ax.set_xlabel("track length (localisations, log scale)")
    ax.set_title("...and track length differs by condition")
    _grid(ax, "x")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_day_effect(w: pd.DataFrame, out):
    """Wells in the plane of two scale-free descriptors, coloured by experiment."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    exps = sorted(w["experiment"].unique())
    marks = {"Wuhan (ancestral)": "o", "Omicron BA.1": "s", "NL63": "^"}
    for i, e in enumerate(exps):
        g = w[w["experiment"] == e]
        for v, gg in g.groupby("variant"):
            ax.scatter(gg["alpha"], gg["log_Rg"], c=SLOT[i], marker=marks.get(v, "o"),
                       s=70, lw=1.2, edgecolor="white", zorder=3)
        ax.scatter([], [], c=SLOT[i], s=70, label=e)
    for v, mk in marks.items():
        ax.scatter([], [], c=INK2, marker=mk, s=55, label=v)
    ax.set_xlabel("anomalous exponent  α  (well median)")
    ax.set_ylabel("log₁₀ radius of gyration / µm")
    ax.set_title("Experiment day separates the wells more than virus does")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    _grid(ax, "both")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_contrast(contrast: pd.DataFrame, out, title, labels=("day 1", "day 2")):
    """Per-day contrast for each descriptor, in units of the well-to-well noise."""
    c = contrast.dropna(subset=["well_noise_sd"]).copy()
    c = c[c["well_noise_sd"] > 0]
    fig, ax = plt.subplots(figsize=(8.4, 0.33 * len(c) + 1.6))
    y = np.arange(len(c))
    for i, (_, r) in enumerate(c.iterrows()):
        parts = [p.split(":") for p in r["per_day"].split(", ")]
        for j, (_, v) in enumerate(parts):
            ax.scatter(float(v) / r["well_noise_sd"], i, color=SLOT[j], s=55,
                       zorder=3, edgecolor="white", lw=1)
    for j, lb in enumerate(labels):
        ax.scatter([], [], color=SLOT[j], s=55, label=lb)
    ax.axvline(0, color=INK, lw=1)
    for x in (-1, 1):
        ax.axvline(x, color=GRID, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(pretty(c["feature"]))
    ax.invert_yaxis()
    ax.set_xlabel("difference between conditions, in well-to-well SD")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    for i, (_, r) in enumerate(c.iterrows()):
        ax.annotate("sign flips" if not r["same_sign"] else "same sign",
                    (1.015, i), xycoords=("axes fraction", "data"),
                    ha="left", va="center", fontsize=7,
                    color=INK2 if not r["same_sign"] else SLOT[5],
                    fontweight="normal" if not r["same_sign"] else "bold",
                    annotation_clip=False)
    _grid(ax, "x")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_occupancy(w: pd.DataFrame, out):
    """Pooled state occupancy per well, grouped by condition; one bar per well."""
    w = w.sort_values(["cell_line", "variant", "virus_state", "replicate", "well_id"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(w))
    bottom = np.zeros(len(w))
    for s in STATES:
        v = w[f"occ_{s}"].to_numpy(float)
        ax.bar(x, v, bottom=bottom, color=STATE_C[s], width=0.78,
               edgecolor="white", lw=1.5, zorder=2)
        for xi, (vi, bi) in enumerate(zip(v, bottom)):
            if vi > 0.08:
                ax.text(xi, bi + vi / 2, f"{vi:.2f}", ha="center", va="center",
                        fontsize=7, color="white", fontweight="bold")
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.well_id}\n{r.replicate}" for r in w.itertuples()],
                       fontsize=7, rotation=90)
    ax.set_ylim(0, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("fraction of frame intervals")
    ax.set_title("Motion-state occupancy per well, first 40 localisations of every track",
                 pad=26)
    ax.legend(handles=[Patch(facecolor=STATE_C[s], label=s) for s in STATES],
              frameon=False, fontsize=8, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.34))
    cur, start, groups = None, 0, []
    for i, r in enumerate(w.itertuples()):
        if r.condition != cur:
            if cur is not None:
                ax.text((start + i - 1) / 2, 1.09 if len(groups) % 2 else 1.035, cur,
                        ha="center", fontsize=7, color=INK2)
                groups.append(cur)
                ax.axvline(i - 0.5, color=GRID, lw=1)
            cur, start = r.condition, i
    ax.text((start + len(w) - 1) / 2, 1.09 if len(groups) % 2 else 1.035, cur,
            ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_clusters(profile: pd.DataFrame, comp: pd.DataFrame, feats, out, names=None):
    """What each behavioural class is, and how the classes are mixed per condition."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.05, 1.3]})
    ax = axes[0]
    z = profile[feats].apply(lambda c: (c - c.mean()) / c.std(ddof=0))
    im = ax.imshow(z.to_numpy(float), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(pretty(feats), rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(profile)))
    ax.set_yticklabels([names[i] if names else f"class {i}" for i in profile.index],
                       fontsize=8)
    for i in range(len(profile)):
        for j in range(len(feats)):
            ax.text(j, i, f"{profile[feats].to_numpy(float)[i, j]:.2f}", ha="center",
                    va="center", fontsize=6.5,
                    color="white" if abs(z.to_numpy(float)[i, j]) > 1.2 else INK)
    ax.set_title("Behavioural classes (median descriptor, colour = z across classes)")
    fig.colorbar(im, ax=ax, shrink=0.75, label="z")

    ax = axes[1]
    cl = [c for c in comp.columns if c.startswith("cl")]
    agg = comp.groupby(["condition", "replicate"])[cl].mean()
    agg = agg.sort_index()
    y = np.arange(len(agg))
    left = np.zeros(len(agg))
    cols = [SLOT[i % len(SLOT)] for i in range(len(cl))]
    for j, c in enumerate(cl):
        v = agg[c].to_numpy(float)
        ax.barh(y, v, left=left, color=cols[j], edgecolor="white", lw=1.2, zorder=2)
        for yi, (vi, li) in enumerate(zip(v, left)):
            if vi > 0.13:
                ax.text(li + vi / 2, yi, f"{vi:.2f}", ha="center", va="center",
                        fontsize=6.5, color="white", fontweight="bold")
        left += v
    ax.legend(handles=[Patch(facecolor=cols[j],
                             label=(names[j] if names else cl[j]))
                       for j in range(len(cl))],
              frameon=False, fontsize=7.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} · {b}" for a, b in agg.index], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of tracks")
    ax.set_title("Class mix per condition and day")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_noise_floor(w: pd.DataFrame, out):
    """What the per-well measurement noise does to the DC-MSS labels.

    The x axis of panels A and B is `sigma_floor_um`, estimated from the stillest
    5 % of tracks in the well (analyze.noise_floor). The per-track MSD intercept
    `sigma_loc_um` is NOT used against the immobile fraction here: an immobile
    track has a small intercept by construction, so that pairing is circular.
    """
    panels = [("sigma_floor_um", "occ_immobile",
               "noise floor σ (stillest 5 % of tracks) / µm", "immobile fraction",
               "A · immobile fraction vs the noise floor", False, False),
              ("sigma_floor_um", "D_med_immobile",
               "noise floor σ (stillest 5 % of tracks) / µm",
               "median D of immobile segments / µm²s⁻¹",
               "B · DC-MSS D_immobile IS the noise floor", False, True),
              ("D_med_immobile", "occ_immobile",
               "median D of immobile segments / µm²s⁻¹", "immobile fraction",
               "C · immobile fraction vs DC-MSS floor", True, False)]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    exps = sorted(w["experiment"].unique())
    for ax, (xcol, ycol, xlab, ylab, title, logx, logy) in zip(axes, panels):
        if xcol not in w or ycol not in w:
            continue
        for i, e in enumerate(exps):
            g = w[w["experiment"] == e]
            ax.scatter(g[xcol], g[ycol], color=SLOT[i], s=60, edgecolor="white",
                       lw=1, zorder=3, label=e if ax is axes[0] else None)
        x = pd.to_numeric(w[xcol], errors="coerce")
        y = pd.to_numeric(w[ycol], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() > 2:
            a, b = (np.log10(x[ok]) if logx else x[ok]), (np.log10(y[ok]) if logy else y[ok])
            r = np.corrcoef(a, b)[0, 1]
            ax.annotate(f"r = {r:+.2f}{'  (log)' if logx or logy else ''}",
                        (0.03, 0.93), xycoords="axes fraction", fontsize=9, color=INK2,
                        zorder=5, bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                            ec="none", alpha=0.85))
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        _grid(ax, "both")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_window_sensitivity(ret: pd.DataFrame, con: pd.DataFrame, ver: pd.DataFrame, out):
    """Window-size sensitivity: what W costs in tracks, and what survives it.

    A: the selection cost -- share of tracks a window keeps, per condition. The
       curves separate, which is the point: W selects on track length and track
       length is confounded with condition.
    B/C: signed effect in well-to-well SD against W, for the two contrasts that
       matter (the virus comparison and the internal control). The shaded band is
       +-1 SD, below which an effect is smaller than the noise between replicate
       wells. A line crossing zero means the result changes sign with W.
    """
    fig = plt.figure(figsize=(13.2, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    conds = sorted(ret["condition"].unique())
    for i, c in enumerate(conds):
        g = ret[ret["condition"] == c].sort_values("window")
        ax.plot(g["window"], 100 * g["frac_kept"], "-o", ms=4, lw=1.6,
                color=SLOT[i % len(SLOT)], label=c)
    ax.set_xlabel("window W / localisations")
    ax.set_ylabel("tracks kept / %")
    ax.set_title("A · what the window costs", fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks(sorted(ret["window"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(frameon=False, fontsize=7.5)
    _grid(ax, "both")

    panels = [("Omicron vs Wuhan (Calu-3)", "B · virus contrast"),
              ("NL63 active vs inactive (Calu-3)", "C · internal control")]
    for j, (label, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j + 1])
        c = con[con["contrast"] == label]
        if c.empty:
            continue
        top = (ver[ver["contrast"] == label]
               .sort_values("median_effect_sd", ascending=False)["feature"].head(5))
        ax.axhspan(-1, 1, color=GRID, alpha=0.55, zorder=0)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        for i, f in enumerate(top):
            g = c[c["feature"] == f].sort_values("window")
            signed = np.sign(g["mean_diff"]) * g["diff_over_noise"]
            ax.plot(g["window"], signed, "-o", ms=4, lw=1.6,
                    color=SLOT[i % len(SLOT)], label=PRETTY.get(f, f), zorder=3)
        ax.set_xlabel("window W / localisations")
        ax.set_ylabel("signed effect / well-to-well SD")
        ax.set_title(title, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(sorted(c["window"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.legend(frameon=False, fontsize=7.5)
        _grid(ax, "both")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
