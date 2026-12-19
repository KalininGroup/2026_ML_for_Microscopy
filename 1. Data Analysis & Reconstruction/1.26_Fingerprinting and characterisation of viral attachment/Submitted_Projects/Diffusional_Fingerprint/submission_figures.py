"""
Submission figures for the SARS-CoV-2 surface-dynamics fingerprinting project.

One figure per section of the submission narrative:

    F1  Virions on a surface walk in four different ways
    F2  Fifteen numbers per track, from two independent hands
    F3  The imaging day is louder than the virus
    F4  Why every track is cut to the same length
    F5  A virus difference the size of two wells of the same virus
    F6  Landing particles settle, residents never moved
    F7  Dropping the residents
    F8  What survived

Everything reads from cached outputs, so a rebuild takes seconds.

    python submission_figures.py            # build all eight
    python submission_figures.py F3 F5      # rebuild only these

To restyle, edit STYLE and COLOR. To re-word anything at all, edit LABEL -
every title, axis label, legend entry and caption in these figures comes from
that one dictionary and from nowhere else.
"""
from __future__ import annotations

import os
import re
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402
import numpy as np                                 # noqa: E402
import pandas as pd                                # noqa: E402
from matplotlib.lines import Line2D                # noqa: E402
from matplotlib.patches import Patch               # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
W = 40                      # the window every descriptor is measured on
BAND_MAX = 80               # windows above this are outside the usable band

# ----------------------------------------------------------------------------
# STYLE - fonts, sizes, weights. Edit freely.
# ----------------------------------------------------------------------------
STYLE = dict(
    dpi=200,
    font_family="DejaVu Sans",
    font_size=9,            # base text
    title_size=11,          # panel titles
    label_size=9.5,         # axis labels
    tick_size=8.5,
    legend_size=8.5,
    caption_size=8.5,
    panel_tag_size=12,      # the bold a / b / c in the corner
    title_weight="bold",
    line_width=2.0,
    marker_size=6.0,
    grid_width=0.8,
    show_panel_tags=True,   # set False to drop the a/b/c tags
    show_captions=True,     # set False to drop the italic footer line
)

# ----------------------------------------------------------------------------
# COLOR - every colour used anywhere. Edit freely.
# ----------------------------------------------------------------------------
COLOR = dict(
    ink="#191919",          # primary text
    ink2="#666666",         # secondary text, ticks, captions
    grid="#e6e6e6",
    rule="#b0b0b0",         # threshold / reference lines
    hilite="#d62728",       # the "this matters" accent
    shade="#f3f3f3",        # shaded-out regions
    pos="#257de0",          # positive / first group
    neg="#f47230",          # negative / second group
    flat="#9e9e9e",         # null, noise, "nothing here"
)

STATE_COLOR = {
    "immobile":  "#257de0",
    "confined":  "#f47230",
    "free":      "#00b894",
    "directed":  "#f2a600",
}

COND_COLOR = {
    "Wuhan":          "#257de0",
    "Omicron BA.1":   "#f47230",
    "NL63 active":    "#008a17",
    "NL63 inactive":  "#6a4ce2",
}

DAY_COLOR = {
    "240228_LLC_D1":   "#257de0",
    "240305_Calu3_D1": "#f47230",
    "240313_Calu3_D2": "#00b894",
}

# diverging map for the scoreboard
CMAP_EFFECT = "RdBu_r"

# Descriptors whose value moves with the sampling rate. The frame interval is
# confounded with condition on both Calu-3 days, so a contrast carried by one
# of these cannot be attributed to the virus.
DT_DISQUALIFIED = {"log_msd1"}

# ----------------------------------------------------------------------------
# LABEL - all user-visible text. Edit freely; nothing here affects the maths.
# ----------------------------------------------------------------------------
LABEL = {}

LABEL["descriptors"] = {
    # coordinate-only hand (computed from x,y alone)
    "log_msd1":             "log MSD, 1 frame",
    "log_Rg":               "log radius of gyration",
    "alpha":                "\u03b1 (anomalous exponent)",
    "msd_ratio_8_1":        "MSD(8) / MSD(1)",
    "asphericity":          "asphericity",
    "straightness":         "straightness",
    "turn_meancos":         "turning-angle correlation",
    "nongauss":             "non-Gaussian parameter",
    "sigma_loc_um":         "localisation noise \u03c3",
    # segmentation-derived hand (needs the DC-MSS state sequence)
    "occ_immobile":         "time fraction immobile",
    "occ_confined":         "time fraction confined",
    "occ_free":             "time fraction free",
    "occ_directed":         "time fraction directed",
    "switch_rate_pooled_s": "state-switching rate",
    "frac_multistate":      "fraction multi-state",
}

# which hand each descriptor belongs to
HAND_COORD = ["log_msd1", "log_Rg", "alpha", "msd_ratio_8_1", "asphericity",
              "straightness", "turn_meancos", "nongauss", "sigma_loc_um"]
HAND_STATE = ["occ_immobile", "occ_confined", "occ_free", "occ_directed",
              "switch_rate_pooled_s", "frac_multistate"]

# two descriptors are named differently in the per-track table than in the
# per-well table; the per-track table is where the correlation panel looks
TRACK_ALIAS = {"switch_rate_pooled_s": "switch_rate_s",
               "frac_multistate": "_multistate"}

LABEL["states"] = {
    "immobile": "immobile",
    "confined": "confined",
    "free":     "free",
    "directed": "directed",
}

LABEL["common"] = {
    "noise_floor":   "localisation-noise floor",
    "replicate_sd":  "between-replicate-well spread (1 SD)",
    "landing":       "landing (arrival observed)",
    "resident":      "resident (already there at frame 0)",
    "usable_band":   f"usable band (W \u2264 {BAND_MAX})",
    "outside_band":  "outside usable band",
}

LABEL["F1"] = dict(
    file="F1_motion_types",
    suptitle="A virion on a cell surface walks in four distinguishable ways",
    a_title="Single-particle trajectories, coloured by motion state",
    a_xlabel="x / \u00b5m",
    a_ylabel="y / \u00b5m",
    b_title="Each leaves a different MSD signature",
    b_xlabel="lag time / s",
    b_ylabel="MSD / \u00b5m\u00b2",
    c_title="Time per state = the fingerprint",
    c_xlabel="fraction of track time",
    caption=("Trajectories are real tracks from the dataset, segmented by DC-MSS. "
             "Dashed guides in b mark sub-diffusive, diffusive and super-diffusive "
             "scaling. Bars in c pool every QC-passing track at W = 40."),
)

LABEL["F2"] = dict(
    file="F2_fingerprint_panel",
    suptitle="Fifteen descriptors per track, measured by two independent routes",
    a_title="The two hands",
    a_coord_head="From coordinates alone",
    a_state_head="From the motion-state sequence",
    a_note=("The two hands share no intermediate step: the coordinate descriptors "
            "never see the segmentation, so a fault in one cannot produce the other."),
    b_title="But they are not fifteen independent measurements",
    b_cbar="Spearman \u03c1 between descriptors",
    caption=("Correlation over all QC-passing tracks at W = 40, ordered by "
             "hierarchical clustering. The blocks show roughly three to four "
             "effective dimensions, not fifteen."),
)

LABEL["F3"] = dict(
    file="F3_day_effect",
    suptitle="Wells group by the day they were imaged, not by the virus they hold",
    a_title="Well fingerprints in their own principal-component space",
    a_xlabel="PC1",
    a_ylabel="PC2",
    a_legend_day="imaging day",
    a_legend_cond="condition",
    b_title="Every descriptor changes more between days than within a well",
    b_xlabel="day effect \u00f7 within-well noise",
    b_rule="equal to within-well noise",
    caption=("Left: each point is one well, described by all 15 descriptors at "
             "W = 40, projected onto its first two principal components. Right: "
             "all 15 descriptors exceed their own within-well noise over different days."),
)

LABEL["F4"] = dict(
    file="F4_windows",
    suptitle="Every track is cut to the same length, because length itself is a signal",
    a_title="The same tracks give a different answer\nfor every observation length",
    a_xlabel="localisations used per track",
    a_ylabel="descriptor shift from its W = 15 value",
    b_title="Longer windows cost tracks",
    b_xlabel="window W / localisations",
    b_ylabel="fraction of tracks retained",
    c_title="Conclusions only hold inside the usable band",
    c_xlabel="window W / localisations",
    c_ylabel="effect size / between-well SD",
    caption=("Cutting every track to its first W localisations removes track length "
             "as a hidden covariate. Beyond W = 80 too few tracks survive for the "
             "well-level estimate to be stable."),
)

LABEL["F5"] = dict(
    file="F5_virus_vs_replicate",
    suptitle="Virus effects look large on one day and vanish on the next",
    a_title="Day 1 against day 2, every descriptor and window",
    a_xlabel="effect on day 1 / between-well SD",
    a_ylabel="effect on day 2 / between-well SD",
    a_agree="days agree",
    a_disagree="days disagree",
    a_note="{pct:.0f} % of effects change sign between the two days",
    b_title="Agreement across the window scan",
    b_xlabel="fraction of windows where both days share a sign",
    b_note="Only three pairs out of thirty agree everywhere",
    caption=("Each point is one descriptor, one virus contrast, one window "
             "inside the usable band, with landing tracks only. A real virus "
             "effect must land in a shaded quadrant on both days; most do not."),
)

LABEL["F6"] = dict(
    file="F6_arrival_transient",
    suptitle="",
    a_ylabel="log$_{10}$ MSD(1 frame) / \u00b5m\u00b2",
    b_ylabel="paired shift vs window 1",
    xlabel="window position  (40 localisations each)",
    panel_titles=["Calu-3 \u00b7 day 1 (5 Mar)", "Calu-3 \u00b7 day 2 (13 Mar)",
                  "LLC \u00b7 one day (28 Feb)"],
    leg_landing="lands during the movie",
    leg_resident="already on the surface",
    caption=("Error bars: spread of the per-well medians (2-3 wells per "
             "condition). No curve pools imaging days or cell lines."),
    caption_y=0.005,
)

LABEL["F7"] = dict(
    file="F7_drop_residents",
    suptitle="",
    a_title="Particles already on the surface sit at the noise floor",
    a_xlabel="log MSD, 1 frame",
    a_ylabel="density",
    caption=("Residents are tracks already present in the first frame, so their "
             "arrival was never observed. They carry almost no motion signal, "
             "and they are not evenly spread across conditions."),
)

LABEL["F8"] = dict(
    file="F8_scoreboard",
    caption_y=-0.09,
    suptitle="One descriptor survives, and it is the one the frame interval cannot move",
    a_title="Virus contrasts: effect size in units of replicate-well spread",
    a_cbar="effect size / between-well SD   (sign = direction)",
    a_robust="robust: same sign on both days, above 1 SD at every window",
    a_disq="robust, but moves with the frame interval",
    b_title="Sensitivity to the frame interval",
    b_xlabel="d log(descriptor) / d log(frame interval)",
    b_note=("Measured inside one condition on one day that happens to contain two "
            "frame intervals, so only the sampling rate differs."),
    caption=("Left: all 15 descriptors against all three virus contrasts, landing "
             "tracks, median over the usable band. Right: sensitivity measured "
             "inside one condition on one day that contains two frame intervals, "
             "so only the sampling rate differs. log MSD(1) tracks the frame "
             "interval almost one-for-one and the frame interval is confounded "
             "with condition on both days; log Rg does not."),
)

LABEL["F9"] = dict(
    file="F9_settling",
    suptitle="Landing particles settle within a few frames; residents never moved",
    a_title="Landing particles: step size decays after arrival",
    b_title="Residents: no decay to find",
    xlabel="time since the particle appeared / s",
    ylabel="median single-frame d\u00b2 / \u00b5m\u00b2",
    panel_titles=["Calu-3 \u00b7 day 1", "Calu-3 \u00b7 day 2", "LLC-MK2 \u00b7 one day"],
    caption=("Balanced panel: the first 60 localisations of every track with at "
             "least that many, true one-frame steps only. Points are medians over "
             "tracks, lines are fitted exponentials. The residents are the "
             "control: fitting them returns essentially zero amplitude. The time "
             "constant scales with the frame interval, so it is not a physical "
             "settling time."),
)

# ----------------------------------------------------------------------------
# plumbing - you should not need to touch anything below to restyle or re-word
# ----------------------------------------------------------------------------


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": COLOR["grid"], "axes.labelcolor": COLOR["ink"],
        "text.color": COLOR["ink"],
        "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"],
        "font.family": STYLE["font_family"], "font.size": STYLE["font_size"],
        "axes.titlesize": STYLE["title_size"],
        "axes.titleweight": STYLE["title_weight"],
        "axes.labelsize": STYLE["label_size"],
        "xtick.labelsize": STYLE["tick_size"],
        "ytick.labelsize": STYLE["tick_size"],
        "legend.fontsize": STYLE["legend_size"],
        "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": STYLE["dpi"], "savefig.bbox": "tight",
        "figure.dpi": STYLE["dpi"],
    })


def grid(ax, axis="y") -> None:
    ax.grid(axis=axis, color=COLOR["grid"], lw=STYLE["grid_width"], zorder=0)
    ax.set_axisbelow(True)


def tag(ax, letter: str) -> None:
    """The bold a / b / c in the top-left corner of a panel."""
    if not STYLE["show_panel_tags"]:
        return
    ax.text(-0.08, 1.06, letter, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=STYLE["panel_tag_size"], fontweight="bold", color=COLOR["ink"])


def finish(fig, spec: dict, tight=True) -> Path:
    """Suptitle, caption and save. Returns the path written."""
    if spec.get("suptitle"):
        fig.suptitle(spec["suptitle"], fontsize=STYLE["title_size"] + 2,
                     fontweight="bold", color=COLOR["ink"], y=1.0)
    if tight:
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    if STYLE["show_captions"] and spec.get("caption"):
        fig.text(0.5, spec.get("caption_y", -0.02), spec["caption"],
                 ha="center", va="top",
                 fontsize=STYLE["caption_size"], color=COLOR["ink2"],
                 style="italic", wrap=True)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{spec['file']}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ->", path.name)
    return path


def nice(name: str) -> str:
    return LABEL["descriptors"].get(name, name.replace("_", " "))


def short_cond(c: str) -> str:
    """'Calu-3 / Omicron BA.1' or 'Omicron BA.1' -> 'Omicron BA.1'."""
    c = str(c).split(" / ")[-1]
    return {"Wuhan (ancestral)": "Wuhan"}.get(c, c)


_CACHE: dict = {}


def cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def tracks() -> pd.DataFrame:
    """Per-track descriptors at W=40, with metadata and the landing flag."""
    def _load():
        t = pd.read_parquet(DATA / f"track_fingerprint_W{W}.parquet")
        t = t.copy()
        t["cond"] = t["condition"].map(short_cond)
        # "multi-state" = the track was not spent entirely in one state
        occ = t[[f"occ_{s_}" for s_ in STATE_COLOR]]
        t["_multistate"] = (occ.max(axis=1) < 0.999).astype(float)
        return t
    return cached("tracks", _load)


def wells() -> pd.DataFrame:
    def _load():
        w = pd.read_csv(OUT / f"well_fingerprint_W{W}.csv")
        w["cond"] = w["condition"].map(short_cond)
        return w
    return cached("wells", _load)


def csv(name: str) -> pd.DataFrame:
    return cached(f"csv:{name}", lambda: pd.read_csv(OUT / name))


def root() -> Path:
    """Dataset root, for the few panels that need raw spot coordinates."""
    import sarsfp
    return sarsfp.LOCAL


# ----------------------------------------------------------------------------
# F1  Virions on a surface walk in four different ways
# ----------------------------------------------------------------------------
def _example_tracks(min_len=150, max_len=400, purity=0.80) -> pd.DataFrame:
    """One clean exemplar per motion state."""
    t = tracks()
    t = t[(t.n_spots >= min_len) & (t.n_spots <= max_len)]
    picks = []
    for st in STATE_COLOR:
        c = t[t["occ_" + st] >= purity]
        if c.empty:                       # directed is rare; relax if needed
            c = t.nlargest(1, "occ_" + st)
        picks.append(c.nlargest(1, "occ_" + st).assign(state=st))
    return pd.concat(picks)


def _spots_for(ex: pd.DataFrame) -> dict:
    wmap = pd.read_csv(root() / "metadata" / "wells.csv").set_index("well_id")["folder"]
    out = {}
    for _, r in ex.iterrows():
        f = root() / "wells" / wmap[r.well_id] / "spots" / f"{r.movie_id}.parquet"
        sp = pd.read_parquet(f, columns=["track_id", "frame", "x", "y"])
        out[r.track_id] = sp[sp.track_id == r.track_id].sort_values("frame")
    return out


def _segs_for(ids) -> pd.DataFrame:
    s = pd.read_parquet(root() / "tables" / "segments_all.parquet",
                        columns=["track_id", "analysis", "start_idx", "end_idx",
                                 "class_final"])
    s = s[(s.analysis == "All") & (s.track_id.isin(list(ids)))]
    return s.rename(columns={"class_final": "state"})


def _msd_curve(sp: pd.DataFrame, max_lag=25):
    x, y = sp.x.to_numpy(), sp.y.to_numpy()
    lags, vals = [], []
    for L in range(1, min(max_lag, len(x) - 1) + 1):
        d = (x[L:] - x[:-L]) ** 2 + (y[L:] - y[:-L]) ** 2
        lags.append(L)
        vals.append(np.mean(d))
    return np.array(lags), np.array(vals)


def f1_motion_types():
    S = LABEL["F1"]
    ex = _example_tracks()
    sp = _spots_for(ex)
    sg = _segs_for(ex.track_id)

    fig = plt.figure(figsize=(13.4, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.15],
                          wspace=0.38, top=0.80, bottom=0.14)

    # --- a: trajectories, offset onto a shared canvas ---------------------
    gsa = gs[0].subgridspec(2, 2, wspace=0.28, hspace=0.42)
    for i, (_, r) in enumerate(ex.iterrows()):
        ax = fig.add_subplot(gsa[i // 2, i % 2])
        s = sp[r.track_id]
        x = (s.x.to_numpy() - s.x.mean()) * 1.0
        y = (s.y.to_numpy() - s.y.mean()) * 1.0
        segs = sg[sg.track_id == r.track_id]
        for _, g in segs.iterrows():
            a = max(int(g.start_idx) - 1, 0)
            b = min(int(g.end_idx), len(x))
            ax.plot(x[a:b], y[a:b], "-", lw=1.3,
                    color=STATE_COLOR.get(g.state, COLOR["flat"]))
        ax.set_aspect("equal")
        ax.set_title(LABEL["states"][r.state], fontsize=STYLE["font_size"],
                     color=STATE_COLOR[r.state], pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        # scale bar: 0.5 um
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
        ax.plot([x0, x0 + 0.5], [y0, y0], "-", color=COLOR["ink"], lw=2.2,
                solid_capstyle="butt")
        ax.text(x0 + 0.25, y0, "0.5 \u00b5m", ha="center", va="bottom",
                fontsize=STYLE["tick_size"] - 1, color=COLOR["ink2"])
        if i == 0:
            tag(ax, "a")
            ax.text(0.0, 1.30, S["a_title"], transform=ax.transAxes,
                    fontsize=STYLE["title_size"], fontweight="bold",
                    color=COLOR["ink"])

    # --- b: MSD curves ------------------------------------------------------
    axb = fig.add_subplot(gs[1])
    for _, r in ex.iterrows():
        L, m = _msd_curve(sp[r.track_id])
        dt = float(r.frame_interval_s)
        axb.loglog(L * dt, m, "-", lw=STYLE["line_width"],
                   color=STATE_COLOR[r.state], label=LABEL["states"][r.state])
    xs = np.array([2e-2, 6e-1])
    for slope, txt in [(0.5, "\u03b1 = 0.5"), (1.0, "\u03b1 = 1"), (1.5, "\u03b1 = 1.5")]:
        ys = 3e-3 * (xs / xs[0]) ** slope
        axb.loglog(xs, ys, "--", lw=1.0, color=COLOR["rule"], zorder=1)
        axb.text(xs[-1], ys[-1], " " + txt, fontsize=STYLE["tick_size"] - 0.5,
                 color=COLOR["ink2"], va="center")
    from matplotlib.ticker import LogLocator, NullFormatter
    axb.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    axb.xaxis.set_minor_formatter(NullFormatter())
    axb.set_title(S["b_title"]); axb.set_xlabel(S["b_xlabel"])
    axb.set_ylabel(S["b_ylabel"])
    axb.legend(frameon=False, loc="upper left")
    grid(axb, "both"); tag(axb, "b")

    # --- c: occupancy bars --------------------------------------------------
    axc = fig.add_subplot(gs[2])
    t = tracks()
    order = ["Wuhan", "Omicron BA.1", "NL63 active", "NL63 inactive"]
    occ = (t.groupby("cond")[[f"occ_{s}" for s in STATE_COLOR]].mean()
             .reindex([c for c in order if c in set(t.cond)]))
    left = np.zeros(len(occ))
    ypos = np.arange(len(occ))
    for st in STATE_COLOR:
        v = occ[f"occ_{st}"].to_numpy()
        axc.barh(ypos, v, left=left, color=STATE_COLOR[st], height=0.68,
                 label=LABEL["states"][st], zorder=3)
        for yi, (li, vi) in enumerate(zip(left, v)):
            if vi > 0.07:
                axc.text(li + vi / 2, yi, f"{100*vi:.0f}", ha="center",
                         va="center", fontsize=STYLE["tick_size"] - 0.5,
                         color="white", fontweight="bold", zorder=4)
        left += v
    axc.set_yticks(ypos); axc.set_yticklabels(occ.index)
    axc.set_xlim(0, 1); axc.invert_yaxis()
    axc.set_title(S["c_title"]); axc.set_xlabel(S["c_xlabel"])
    axc.legend(frameon=False, ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, -0.13), columnspacing=1.0,
               handlelength=1.2, fontsize=STYLE["legend_size"] - 1)
    grid(axc, "x"); tag(axc, "c")
    return finish(fig, S, tight=False)


# ----------------------------------------------------------------------------
# F2  Fifteen descriptors, two independent hands
# ----------------------------------------------------------------------------
def f2_fingerprint_panel():
    S = LABEL["F2"]
    t = tracks()
    feats, cols = [], []
    for f in HAND_COORD + HAND_STATE:
        c = TRACK_ALIAS.get(f, f)
        if c in t.columns:
            feats.append(f); cols.append(c)
    sub = t[cols].replace([np.inf, -np.inf], np.nan).dropna()
    sub.columns = feats
    if len(sub) > 40000:
        sub = sub.sample(40000, random_state=0)
    C = sub.corr(method="spearman")

    # hierarchical order
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform
        d = squareform(1 - C.abs().to_numpy(), checks=False)
        order = leaves_list(linkage(d, method="average"))
    except Exception:
        order = np.arange(len(feats))
    C = C.iloc[order, order]

    fig = plt.figure(figsize=(13.0, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.15], wspace=0.08)

    # --- a: the two hands, as text -----------------------------------------
    axa = fig.add_subplot(gs[0]); axa.axis("off")
    axa.set_title(S["a_title"], loc="left")
    y = 0.95
    for head, group, col in [(S["a_coord_head"], HAND_COORD, COLOR["pos"]),
                             (S["a_state_head"], HAND_STATE, COLOR["neg"])]:
        axa.text(0.02, y, head, transform=axa.transAxes, fontweight="bold",
                 fontsize=STYLE["label_size"], color=col)
        y -= 0.062
        for f in group:
            axa.text(0.06, y, "\u2022  " + nice(f), transform=axa.transAxes,
                     fontsize=STYLE["font_size"], color=COLOR["ink"])
            y -= 0.052
        y -= 0.03
    axa.text(0.02, max(y, 0.04), textwrap.fill(S["a_note"], 46),
             transform=axa.transAxes, fontsize=STYLE["caption_size"],
             color=COLOR["ink2"], style="italic", va="top")
    tag(axa, "a")

    # --- b: correlation heatmap --------------------------------------------
    axb = fig.add_subplot(gs[1])
    im = axb.imshow(C.to_numpy(), cmap=CMAP_EFFECT, vmin=-1, vmax=1)
    names = [nice(f) for f in C.columns]
    axb.set_xticks(range(len(names)))
    axb.set_xticklabels(range(1, len(names) + 1), fontsize=STYLE["tick_size"])
    axb.set_yticks(range(len(names)))
    axb.set_yticklabels([f"{i+1}  {n}" for i, n in enumerate(names)])
    axb.set_title(S["b_title"])
    for sp_ in axb.spines.values():
        sp_.set_visible(False)
    cb = fig.colorbar(im, ax=axb, fraction=0.042, pad=0.03)
    cb.set_label(S["b_cbar"], fontsize=STYLE["label_size"])
    cb.outline.set_visible(False)
    tag(axb, "b")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F3  The imaging day is louder than the virus
# ----------------------------------------------------------------------------
def f3_day_effect():
    S = LABEL["F3"]
    w = wells()
    feats = [f for f in HAND_COORD + HAND_STATE if f in w.columns]
    X = w[feats].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    Z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    U, s, Vt = np.linalg.svd(Z.to_numpy(), full_matrices=False)
    pc = U[:, :2] * s[:2]
    var = 100 * s**2 / np.sum(s**2)

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(13.0, 5.0), gridspec_kw=dict(width_ratios=[1.0, 1.0],
                                                    wspace=0.3))

    marks = {"Wuhan": "o", "Omicron BA.1": "s", "NL63 active": "^",
             "NL63 inactive": "D"}
    for i, r in enumerate(w.itertuples()):
        axa.scatter(pc[i, 0], pc[i, 1], s=110,
                    color=DAY_COLOR.get(r.experiment, COLOR["flat"]),
                    marker=marks.get(r.cond, "o"), edgecolor="white", lw=1.2,
                    zorder=3)
    axa.set_xlabel(f"{S['a_xlabel']}  ({var[0]:.0f} %)")
    axa.set_ylabel(f"{S['a_ylabel']}  ({var[1]:.0f} %)")
    axa.set_title(S["a_title"])
    h1 = [Line2D([], [], ls="", marker="o", ms=9, color=c, label=k)
          for k, c in DAY_COLOR.items() if k in set(w.experiment)]
    h2 = [Line2D([], [], ls="", marker=m, ms=8, color=COLOR["ink2"], label=k)
          for k, m in marks.items() if k in set(w.cond)]
    lg1 = axa.legend(handles=h1, title=S["a_legend_day"], frameon=False,
                     loc="upper left", fontsize=STYLE["legend_size"] - 0.5)
    axa.add_artist(lg1)
    axa.legend(handles=h2, title=S["a_legend_cond"], frameon=False, ncol=4,
               loc="center right", bbox_to_anchor=(0.5, -0.14),
               fontsize=STYLE["legend_size"] - 0.5)
    grid(axa, "both"); tag(axa, "a")

    rep = csv("descriptor_reproducibility.csv")
    rep = rep[rep.feature.isin(feats)].sort_values("day_over_noise")
    ypos = np.arange(len(rep))
    axb.barh(ypos, rep.day_over_noise, color=COLOR["pos"], height=0.7, zorder=3)
    axb.axvline(1.0, color=COLOR["hilite"], lw=1.6, ls="--", zorder=4)
    axb.text(1.0, -1.15, S["b_rule"], color=COLOR["hilite"], ha="center",
             fontsize=STYLE["caption_size"], va="top")
    axb.set_yticks(ypos)
    axb.set_yticklabels([nice(f) for f in rep.feature])
    axb.set_xlabel(S["b_xlabel"]); axb.set_title(S["b_title"])
    grid(axb, "x"); tag(axb, "b")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F4  Why every track is cut to the same length
# ----------------------------------------------------------------------------
def f4_windows():
    S = LABEL["F4"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))
    axa, axb, axc = axes

    # --- a: the same tracks, measured over different observation lengths ---
    # Only tracks long enough for every window are kept, so the track set is
    # identical at every point: any change comes from the window alone.
    grid_w = [15, 20, 30, 40, 60, 80, 100, 150]
    frames = {}
    for ww in grid_w:
        f = DATA / f"spotfp_W{ww}.parquet"
        if f.exists():
            frames[ww] = pd.read_parquet(
                f, columns=["track_id", "msd1_um2", "Rg_um", "alpha"])
    common = set.intersection(*[set(d.track_id) for d in frames.values()])
    xs = sorted(frames)
    series = {"log_msd1": [], "log_Rg": [], "alpha": []}
    for ww in xs:
        d = frames[ww]
        d = d[d.track_id.isin(common)]
        series["log_msd1"].append(
            float(np.log10(d.msd1_um2.where(d.msd1_um2 > 0)).median()))
        series["log_Rg"].append(
            float(np.log10(d.Rg_um.where(d.Rg_um > 0)).median()))
        series["alpha"].append(float(d.alpha.median()))
    for (k, v), col in zip(series.items(),
                           [COLOR["pos"], COLOR["neg"], COLOR["hilite"]]):
        a = np.asarray(v, dtype=float)
        axa.plot(xs, a - a[0], "o-", color=col, lw=STYLE["line_width"],
                 ms=STYLE["marker_size"], label=nice(k))
    axa.axhline(0, color=COLOR["rule"], ls="--", lw=1.2)
    axa.axvspan(BAND_MAX, max(xs) * 1.05, color=COLOR["shade"], zorder=0)
    axa.axvline(W, color=COLOR["hilite"], ls=":", lw=1.6)
    axa.set_xlabel(S["a_xlabel"]); axa.set_ylabel(S["a_ylabel"])
    axa.set_title(S["a_title"], fontsize=STYLE["title_size"] - 0.5)
    axa.legend(frameon=False, loc="lower left",
               fontsize=STYLE["legend_size"] - 0.5,
               title=f"n = {len(common):,} tracks, fixed")
    grid(axa); tag(axa, "a")

    # --- b: retention ------------------------------------------------------
    ret = csv("window_retention.csv")
    g = ret.groupby("window").frac_kept.mean()
    axb.plot(g.index, g.to_numpy(), "o-", color=COLOR["pos"],
             lw=STYLE["line_width"], ms=STYLE["marker_size"])
    axb.axvspan(BAND_MAX, g.index.max() * 1.05, color=COLOR["shade"], zorder=0)
    axb.axvline(W, color=COLOR["hilite"], ls="--", lw=1.4)
    axb.text(W, 1.0, f" W = {W}", color=COLOR["hilite"],
             fontsize=STYLE["caption_size"], va="top")
    axb.set_xlabel(S["b_xlabel"]); axb.set_ylabel(S["b_ylabel"])
    axb.set_title(S["b_title"]); axb.set_ylim(0, 1.05)
    grid(axb); tag(axb, "b")

    # --- c: the usable band -------------------------------------------------
    sc = csv("landing_scan.csv")
    sc = sc[(sc.population == "landing_allseg") & sc.is_virus_contrast &
            (sc.contrast == "Omicron vs Wuhan (Calu-3)")]
    for feat, col in [("log_msd1", COLOR["pos"]), ("log_Rg", COLOR["neg"])]:
        d = sc[sc.feature == feat].sort_values("window")
        if d.empty:
            continue
        axc.plot(d.window, d.diff_over_noise, "o-", color=col,
                 lw=STYLE["line_width"], ms=STYLE["marker_size"], label=nice(feat))
    axc.axvspan(BAND_MAX, sc.window.max() * 1.05, color=COLOR["shade"], zorder=0)
    axc.text(BAND_MAX * 1.05, axc.get_ylim()[1], " " + LABEL["common"]["outside_band"],
             color=COLOR["ink2"], fontsize=STYLE["caption_size"], va="top")
    axc.axhline(1.0, color=COLOR["rule"], ls="--", lw=1.3)
    axc.set_xlabel(S["c_xlabel"]); axc.set_ylabel(S["c_ylabel"])
    axc.set_title(S["c_title"]); axc.legend(frameon=False, loc="lower left")
    grid(axc); tag(axc, "c")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F5  A virus difference the size of two wells of the same virus
# ----------------------------------------------------------------------------
def _per_day_effects() -> pd.DataFrame:
    """Each descriptor x contrast x window, split into its two days."""
    def _load():
        sc = csv("landing_scan.csv")
        sc = sc[(sc.population == "landing_allseg") & sc.is_virus_contrast &
                (sc.window <= BAND_MAX)]
        rows = []
        for r in sc.itertuples():
            if not r.well_noise_sd:
                continue
            d = re.findall(r"(\w+):([+-][\d.]+)", str(r.per_day))
            if len(d) != 2:
                continue
            (k1, v1), (k2, v2) = d
            rows.append(dict(contrast=r.contrast, feature=r.feature,
                             window=r.window,
                             d1=float(v1) / r.well_noise_sd,
                             d2=float(v2) / r.well_noise_sd))
        out = pd.DataFrame(rows)
        out["agree"] = np.sign(out.d1) == np.sign(out.d2)
        return out
    return cached("perday", _load)


def f5_virus_vs_replicate():
    S = LABEL["F5"]
    D = _per_day_effects()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(14.2, 6.0),
                                   gridspec_kw=dict(width_ratios=[1.0, 1.0],
                                                    wspace=0.06))

    lim = float(np.nanmax(np.abs(D[["d1", "d2"]].to_numpy()))) * 1.12
    # the two quadrants where a real effect could live
    for sx, sy in [(1, 1), (-1, -1)]:
        axa.add_patch(plt.Rectangle((0 if sx > 0 else -lim, 0 if sy > 0 else -lim),
                                    lim, lim, color=COLOR["shade"], zorder=0))
    cmap = {c: col for c, col in zip(sorted(D.contrast.unique()),
                                     [COLOR["pos"], COLOR["neg"], "#008a17"])}
    for c, g in D.groupby("contrast"):
        axa.scatter(g.d1, g.d2, s=42, color=cmap[c], alpha=0.75,
                    edgecolor="white", lw=0.7, label=c, zorder=3)
    axa.axhline(0, color=COLOR["rule"], lw=1.2, zorder=2)
    axa.axvline(0, color=COLOR["rule"], lw=1.2, zorder=2)
    axa.set_xlim(-lim, lim); axa.set_ylim(-lim, lim)
    axa.set_aspect("equal")
    axa.set_xlabel(S["a_xlabel"]); axa.set_ylabel(S["a_ylabel"])
    axa.set_title(S["a_title"], pad=22)
    pct = 100 * (1 - D.agree.mean())
    axa.text(0.5, 1.012, S["a_note"].format(pct=pct), transform=axa.transAxes,
             ha="center", va="bottom", fontsize=STYLE["label_size"],
             color=COLOR["hilite"], fontweight="bold")
    axa.legend(frameon=False, loc="upper left", fontsize=STYLE["legend_size"] - 1,
               handletextpad=0.3, borderpad=0.2)
    grid(axa, "both"); tag(axa, "a")

    g = (D.groupby(["contrast", "feature"]).agree.mean()
          .sort_values().reset_index())
    ypos = np.arange(len(g))
    cols = [COLOR["hilite"] if v == 1.0 else COLOR["flat"] for v in g.agree]
    axb.barh(ypos, g.agree, color=cols, height=0.74, zorder=3)
    axb.set_yticks(ypos)
    axb.yaxis.tick_right()
    axb.set_yticklabels([f"{nice(r.feature)}  \u00b7  {r.contrast.split(' (')[0]}"
                         for r in g.itertuples()],
                        fontsize=STYLE["tick_size"] - 1.5)
    axb.invert_xaxis()
    axb.set_xlim(0, 1.05)
    axb.set_xlabel(S["b_xlabel"]); axb.set_title(S["b_title"])
    axb.text(0.02, 0.02, S["b_note"], transform=axb.transAxes, ha="left",
             va="bottom", fontsize=STYLE["caption_size"], color=COLOR["hilite"],
             style="italic")
    grid(axb, "x")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F6  Landing particles settle, residents never moved
# ----------------------------------------------------------------------------
def _settle_curves(panel=60):
    """Median single-frame d^2 against lag, for landing and resident."""
    def _load():
        s = pd.read_parquet(DATA / "settle_steps.parquet")
        s = s[(s.gap == 1) & (s.k < panel)]
        s["cond"] = s["condition"].map(short_cond)
        s["pop"] = np.where(s.in_land_analysis, "landing", "resident")
        g = (s.groupby(["cell_line", "replicate", "cond", "pop", "k"])
               .agg(d2=("d2", "median"), dt=("frame_interval_s", "median"),
                    n=("d2", "size")).reset_index())
        return g[g.n >= 60]
    return cached("settle", _load)


def f9_settling():
    S = LABEL["F9"]
    cur = _settle_curves()
    fits = csv("settle_fits.csv")
    fits["cond"] = fits["condition"].map(short_cond)
    exps = [("Calu-3", "D1"), ("Calu-3", "D2"), ("LLC", "D1")]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.0),
                             gridspec_kw=dict(hspace=0.40, wspace=0.34,
                                              left=0.11))
    for col, (cl, rep) in enumerate(exps):
        for row, pop in enumerate(["landing", "resident"]):
            ax = axes[row, col]
            hi = []
            for cond, c in COND_COLOR.items():
                g = cur[(cur.cell_line == cl) & (cur.replicate == rep) &
                        (cur.cond == cond) & (cur["pop"] == pop)].sort_values("k")
                if g.empty:
                    continue
                dt = float(g.dt.median())
                ax.plot(g.k * dt, g.d2, "o", ms=2.4, color=c, alpha=0.40, zorder=2)
                hi.append(float(g.d2.iloc[:int(len(g) * 0.9)].max()))
                f = fits[(fits.cell_line == cl) & (fits.replicate == rep) &
                         (fits.cond == cond) & (fits.population == pop)]
                if len(f):
                    kk = np.linspace(0, g.k.max(), 200)
                    yy = (f.d2_inf.iloc[0] +
                          f.A.iloc[0] * np.exp(-kk / f.k0.iloc[0]))
                    lab = (f"{cond}  \u03c4={1000*f.tau_s.iloc[0]:.0f} ms"
                           if pop == "landing" else cond)
                    ax.plot(kk * dt, yy, "-", lw=STYLE["line_width"], color=c,
                            zorder=3, label=lab)
            if hi:
                ax.set_ylim(0, 1.18 * max(hi))
            if row == 0:
                ax.set_title(LABEL["F6"]["panel_titles"][col])
            if row == 1:
                ax.set_xlabel(S["xlabel"])
            if col == 0:
                ax.set_ylabel(S["ylabel"], fontsize=STYLE["label_size"] - 1)
                ax.text(-0.30, 0.5, S["a_title"] if row == 0 else S["b_title"],
                        transform=ax.transAxes, rotation=90, va="center",
                        ha="center", fontsize=STYLE["label_size"],
                        fontweight="bold", color=COLOR["ink"])
            ax.legend(frameon=False, fontsize=STYLE["legend_size"] - 1)
            grid(ax)
    tag(axes[0, 0], "a"); tag(axes[1, 0], "b")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F7  Dropping the residents
# ----------------------------------------------------------------------------
def f7_drop_residents():
    S = LABEL["F7"]
    t = tracks()
    w = wells()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13.0, 4.8),
                                   gridspec_kw=dict(width_ratios=[1.15, 1.0],
                                                    wspace=0.28))

    land = t[t.in_land_analysis].log_msd1.replace([np.inf, -np.inf], np.nan).dropna()
    resi = t[~t.in_land_analysis].log_msd1.replace([np.inf, -np.inf], np.nan).dropna()
    bins = np.linspace(min(land.min(), resi.min()), max(land.max(), resi.max()), 90)
    axa.hist(land, bins=bins, density=True, color=COLOR["pos"], alpha=0.75,
             label=f"{LABEL['common']['landing']}  (n = {len(land):,})", zorder=3)
    axa.hist(resi, bins=bins, density=True, color=COLOR["neg"], alpha=0.75,
             label=f"{LABEL['common']['resident']}  (n = {len(resi):,})", zorder=3)
    if "msd1_floor_um2" in w.columns:
        fl = np.log10(w.msd1_floor_um2.dropna())
        if len(fl):
            axa.axvspan(fl.quantile(0.25), fl.quantile(0.75),
                        color=COLOR["hilite"], alpha=0.14, zorder=1)
            axa.text(fl.median(), axa.get_ylim()[1] * 0.60,
                     LABEL["common"]["noise_floor"], rotation=90, ha="center",
                     va="center", fontsize=STYLE["caption_size"],
                     color=COLOR["hilite"], backgroundcolor="white")
    axa.set_xlabel(S["a_xlabel"]); axa.set_ylabel(S["a_ylabel"])
    axa.set_title(S["a_title"]); axa.legend(frameon=False, loc="upper left")
    grid(axa); tag(axa, "a")

    sh = (t.assign(res=~t.in_land_analysis)
            .groupby(["experiment", "cond"]).res.mean().reset_index())
    sh = sh[sh.experiment.str.contains("Calu3")]
    order = ["Wuhan", "Omicron BA.1", "NL63 active", "NL63 inactive"]
    sh["cond"] = pd.Categorical(sh["cond"], order, ordered=True)
    sh = sh.sort_values(["cond", "experiment"])
    labs, vals, cols = [], [], []
    for _, r in sh.iterrows():
        nm = str(r["cond"]).replace(" BA.1", "").replace("NL63 ", "NL63\n")
        labs.append(f"{nm}\n{'day 1' if 'D1' in r.experiment else 'day 2'}")
        vals.append(r.res); cols.append(COND_COLOR.get(r["cond"], COLOR["flat"]))
    xp = np.arange(len(vals))
    axb.bar(xp, vals, color=cols, width=0.68, zorder=3)
    for x, v in zip(xp, vals):
        axb.text(x, v, f"{100*v:.1f}%", ha="center", va="bottom",
                 fontsize=STYLE["tick_size"], color=COLOR["ink"])
    axb.set_xticks(xp); axb.set_xticklabels(labs, fontsize=STYLE["tick_size"] - 0.5)
    axb.set_ylabel(S["b_xlabel"]); axb.set_title(S["b_title"], pad=20)
    axb.set_ylim(0, max(vals) * 1.32)
    axb.text(0.5, 1.005, S["b_note"], transform=axb.transAxes, ha="center",
             va="bottom", fontsize=STYLE["caption_size"], color=COLOR["hilite"],
             style="italic")
    grid(axb); tag(axb, "b")
    return finish(fig, S)


# ----------------------------------------------------------------------------
# F8  What survived
# ----------------------------------------------------------------------------
def f8_scoreboard():
    S = LABEL["F8"]
    sc = csv("landing_scan.csv")
    sc = sc[(sc.population == "landing_allseg") & sc.is_virus_contrast &
            (sc.window <= BAND_MAX)].copy()
    sc["signed"] = np.sign(sc.mean_diff) * sc.diff_over_noise
    M = sc.pivot_table(index="feature", columns="contrast", values="signed",
                       aggfunc="median")
    feats = [f for f in HAND_COORD + HAND_STATE if f in M.index]
    M = M.reindex(feats)

    ver = csv("landing_verdict.csv")
    ver = ver[(ver.population == "landing_allseg") & ver.is_virus_contrast]
    robust = {(r.feature, r.contrast) for r in ver.itertuples()
              if bool(getattr(r, "robust_band", False))}

    fig = plt.figure(figsize=(13.2, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.85], wspace=0.62)
    axa = fig.add_subplot(gs[0])
    vmax = float(np.nanmax(np.abs(M.to_numpy()))) or 1.0
    im = axa.imshow(M.to_numpy(), cmap=CMAP_EFFECT, vmin=-vmax, vmax=vmax,
                    aspect="auto")
    axa.set_xticks(range(M.shape[1]))
    axa.set_xticklabels([c.replace(" vs ", "\nvs ") for c in M.columns],
                        fontsize=STYLE["tick_size"])
    axa.set_yticks(range(len(M.index)))
    axa.set_yticklabels([nice(f) for f in M.index])
    for i, f in enumerate(M.index):
        for j, c in enumerate(M.columns):
            v = M.iloc[i, j]
            if not np.isfinite(v):
                continue
            axa.text(j, i, f"{v:+.1f}", ha="center", va="center",
                     fontsize=STYLE["tick_size"] - 0.5,
                     color="white" if abs(v) > 0.6 * vmax else COLOR["ink"])
            if (f, c) in robust:
                disq = f in DT_DISQUALIFIED
                axa.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, fill=False,
                    edgecolor=COLOR["ink2"] if disq else COLOR["hilite"],
                    ls=(0, (3, 2)) if disq else "-", lw=3.0))
    axa.set_title(S["a_title"])
    for sp_ in axa.spines.values():
        sp_.set_visible(False)
    cb = fig.colorbar(im, ax=axa, fraction=0.035, pad=0.02)
    cb.set_label(S["a_cbar"], fontsize=STYLE["label_size"] - 1)
    cb.outline.set_visible(False)
    axa.legend(handles=[
        Patch(fill=False, edgecolor=COLOR["hilite"], lw=3, label=S["a_robust"]),
        Patch(fill=False, edgecolor=COLOR["ink2"], lw=3, ls="--",
              label=S["a_disq"])],
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1,
        fontsize=STYLE["legend_size"] - 0.5)
    tag(axa, "a")

    axb = fig.add_subplot(gs[1])
    cal = csv("dt_calibration.csv")
    cal = cal.sort_values("beta")
    names = {"msd1_um2": "log_msd1", "Rg_um": "log_Rg",
             "msd8_um2": "log MSD, 8 frames", "D_app_um2s": "apparent D"}
    yp = np.arange(len(cal))
    cols = [COLOR["hilite"] if abs(b) > 0.4 else COLOR["pos"] for b in cal.beta]
    axb.barh(yp, cal.beta, color=cols, height=0.46, zorder=3)
    axb.set_yticks(yp)
    axb.set_yticklabels([nice(names.get(d, d)) for d in cal.descriptor])
    axb.axvline(0, color=COLOR["rule"], lw=1.2)
    axb.set_xlabel(S["b_xlabel"]); axb.set_title(S["b_title"])
    grid(axb, "x"); tag(axb, "b")
    return finish(fig, S)


# ----------------------------------------------------------------------------
FIGURES = {
    "F1": f1_motion_types,
    "F2": f2_fingerprint_panel,
    "F3": f3_day_effect,
    "F4": f4_windows,
    "F5": f5_virus_vs_replicate,
    "F6": f6_arrival_transient,
    "F7": f7_drop_residents,
    "F8": f8_scoreboard,
    "F9": f9_settling,
}

# The four that carry the talk. Everything else is supporting material that
# belongs in the appendix or the README, not in a two-minute video.
MAIN = ["F1", "F3", "F6", "F7"]
APPENDIX = ["F2", "F4", "F5", "F8", "F9"]
GROUPS = {"MAIN": MAIN, "APPENDIX": APPENDIX, "ALL": list(FIGURES)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    want: list[str] = []
    for a in [x.upper() for x in argv] or ["MAIN"]:
        want.extend(GROUPS.get(a, [a]))
    bad = [a for a in want if a not in FIGURES]
    if bad:
        sys.exit(f"unknown figure(s): {', '.join(bad)}\n"
                 f"available: {', '.join(FIGURES)}\n"
                 f"or a group: {', '.join(GROUPS)}")
    _apply_style()
    for key in dict.fromkeys(want):
        print(key, FIGURES[key].__doc__ or "")
        FIGURES[key]()
    print(f"\n{len(set(want))} figure(s) written to {OUT}")


if __name__ == "__main__":
    main()
