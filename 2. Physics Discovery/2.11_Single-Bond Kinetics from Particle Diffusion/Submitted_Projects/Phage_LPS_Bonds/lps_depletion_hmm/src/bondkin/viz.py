"""Figures of the project (WP9, WP10). Every public function returns a matplotlib ``Figure``.

One module draws every figure, so the figure in a notebook is the figure of the documents:

- ``scripts/make_figures.py`` saves F1–F15 under ``results/figures/`` and publishes copies under
  ``docs/figures/`` (the versioned ones);
- ``notebooks/01_demo.ipynb`` uses the one-movie plots (``movie_overview``, ``confusion``,
  ``track_detail``, ``ladder_check``, ``reliability``);
- ``notebooks/02_results_tour.ipynb`` shows F1–F15 from the stored results.

Figures are built on ``matplotlib.figure.Figure`` with an Agg canvas (no pyplot state, no
display needed); ``to_png`` / ``show`` turn one into PNG bytes or a notebook image. Units are on
every axis (µm, s, µm²/s, 1/s) and every figure states its counts. Nothing here estimates: the
functions read stored outputs (``results/tables/``, ``data/processed/``) or take arrays.

Colours: categorical slots 1–3 of the reference palette (blue, orange, aqua; validated for all
pairs), one blue ramp for ordered quantities (bond count, probability), grey for references.
"""

from __future__ import annotations

import functools
import io
import json
import re
import textwrap
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import bondkin
from bondkin.scoring import parse_bonds_output

TABLES = bondkin.REPO_ROOT / "results" / "tables"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GREY, GRID, AXIS = "#191919", "#666666", "#9c9c9c", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]   # steps 100…700
CITE = "Data: Conca & Bally 2026, doi:10.5281/zenodo.24957323 (CC BY 4.0)"

STYLE = {
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2.0, "savefig.dpi": 160, "savefig.bbox": "tight",
    "figure.facecolor": "white", "savefig.facecolor": "white"}

# probability (0 = surface): one blue hue, white to dark
CMAP_PROB = LinearSegmentedColormap.from_list("prob", ["#ffffff", *BLUE_RAMP])
# ordered bond count: reversed viridis from BOND_LIGHT_END (k = 1) to 0 (darkest k); above ~0.85
# viridis turns yellow and fades on white. Even k = 1 (#9bd93c) is only 1.7:1 on white, so the
# marks wear a thin dark ring (BOND_RING).
BOND_LIGHT_END = 0.85
BOND_RING = (0.098, 0.098, 0.098, 0.55)


def styled(fn):
    """Run a figure function under the project's matplotlib style."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(STYLE):
            return fn(*args, **kwargs)
    return wrapper


def new_figure(nrows: int = 1, ncols: int = 1, figsize=(6.4, 4.0), **kwargs):
    """A Figure with an Agg canvas and its axes (as ``Figure.subplots``)."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols, **kwargs)


def finish(fig: Figure, note: str | None = None) -> Figure:
    """Add an optional note and the dataset citation right below the figure's content."""
    r = fig.canvas.get_renderer()
    y = fig.get_tightbbox(r).y0 / fig.get_figheight() - 0.01
    if note:
        note = textwrap.fill(note, int(fig.get_figwidth() * 19))
        t = fig.text(0.0, y, note, fontsize=6.8, color=INK2, ha="left", va="top",
                     linespacing=1.3)
        y = t.get_window_extent(r).y0 / fig.dpi / fig.get_figheight() - 0.005
    fig.text(0.0, y, CITE, fontsize=6.5, color=INK2, ha="left", va="top")
    return fig


def to_png(fig: Figure, dpi: int = 160) -> bytes:
    """PNG bytes of a figure (tight bounding box, white background)."""
    buf = io.BytesIO()
    with mpl.rc_context(STYLE):
        fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


def save_png(fig: Figure, path: Path, dpi: int = 160) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_png(fig, dpi))
    return path


def show(fig: Figure, dpi: int = 110):
    """The figure as a notebook image (works with the Agg backend the project runs on)."""
    from IPython.display import Image
    return Image(data=to_png(fig, dpi))


def bond_colors(k_top: int) -> list[str]:
    """One hex colour per bond count k = 1…k_top: reversed viridis, light green (few bonds,
    mobile) to dark purple (many, slow). Lightness falls monotonically, so the order reads light
    to dark, and the hue turns so that neighbouring k stay apart: the smallest neighbour distance
    is 12.3 OKLab×100 over six levels (protanopia 12.3, deuteranopia 11.3, tritanopia 10.1,
    Machado 2009 simulation; the one-hue blue ramp used until 17 Dec gave 7.6), 6.8 over ten and
    3.5 over eighteen, hence ``bond_scale_top``."""
    cmap = mpl.colormaps["viridis"]
    return [to_hex(cmap(BOND_LIGHT_END * (1 - i / max(k_top - 1, 1)))) for i in range(k_top)]


def bond_scale_top(n_sites: int, k_max: int) -> int:
    """Highest k of the colour scale: the largest k drawn, at least 6 (so N for every N = 6
    movie). In N = 18 movies no position is decoded above k ≈ 10; spreading the colours over 18
    levels would leave every track in the light half of the scale."""
    return int(max(min(n_sites, 6), k_max))


def read_md_tables(path: Path) -> list[pd.DataFrame]:
    """The pipe tables of a generated markdown report, in order, as text DataFrames."""
    tables, block = [], []
    for line in [*path.read_text().splitlines(), ""]:
        if line.lstrip().startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            if len(block) > 2:
                tables.append(pd.DataFrame(block[2:], columns=block[0]))
            block = []
    return tables


def setting_label(c: pd.Series) -> str:
    """What distinguishes a condition from the reference settings (from the conditions table)."""
    parts = []
    if int(c["max_multivalency"]) != 6:
        parts.append(f"N = {int(c['max_multivalency'])}")
    for col, name in (("rel_particle_conc", "particles"), ("rel_lps_conc", "LPS")):
        v = float(c[col])
        if abs(v - 1) > 0.01:
            parts.append(f"{v:.0f}× {name}" if v > 1 else f"1/{1 / v:.0f} {name}")
    if abs(float(c["dt_s"]) - 1) > 1e-9:
        parts.append(f"dt = {float(c['dt_s']):g} s")
    if str(c["noise"]) != "standard":
        parts.append(f"{c['noise']} noise")
    return ", ".join(parts) if parts else "reference settings"


def _all_movies() -> pd.DataFrame:
    return pd.concat([bondkin.load_movies(s) for s in bondkin.SETS]).set_index("movie_id")


def _posterior(set_name: str, movie: str, version: str = "v4") -> pd.DataFrame:
    return pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / version / set_name /
                           f"{movie}.parquet")


# F1 -------------------------------------------------------------------------------------------
@styled
def pipeline() -> Figure:
    """F1: tracks → model → likelihood → posterior and decisions, with the twin loop."""
    fig, ax = new_figure(figsize=(9.5, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    boxes = [
        (0.1, 2.3, "Tracks\n150 movies, 56 M positions\n(x, y, frame; gaps, censoring)"),
        (2.6, 2.3, "Model M1 per movie\nbonds k: CTMC, ±1 steps\nD(k) = D_anchor/(k + δ)\n"
                   "particle scale s; noise σ²; gaps"),
        (5.1, 2.3, "Exact likelihood\nforward–backward over k,\nscale marginalised; L-BFGS-B"),
        (7.6, 2.3, "Posterior & decisions\nk per position (mode);\n"
                   "kon, kloss, D_anchor, N"),
        (5.1, 0.2, "LPS clock c(t)\ndepletion only by cleavage\n→ kdig / kloss per movie"),
        (7.6, 0.2, "Class hierarchy\nf = kdig/kloss pooled per class;\n"
                   "answers minimise the\nscorer's expected loss"),
        (0.1, 0.2, "Digital twin\nsimulate M1 with known truth;\n"
                   "ceiling, bias, coverage")]
    for x, y, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.25, 1.45,
                                    boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc="#f4f8fd", ec=S1, lw=1.2))
        head, rest = t.split("\n", 1)
        ax.text(x + 1.125, y + 1.12, head, ha="center", va="center", fontsize=8.5,
                fontweight="bold")
        ax.text(x + 1.125, y + 0.5, rest, ha="center", va="center", fontsize=6.8, color=INK2,
                linespacing=1.25)

    def arrow(a, b, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color,
                                     lw=1.2, linestyle=ls))
    arrow((2.38, 3.02), (2.6, 3.02))
    arrow((4.88, 3.02), (5.1, 3.02))
    arrow((7.38, 3.02), (7.6, 3.02))
    arrow((6.22, 2.28), (6.22, 1.68))
    arrow((7.38, 0.92), (7.6, 0.92))
    arrow((2.35, 0.92), (5.08, 0.92), color=S2, ls="--")
    arrow((1.22, 1.68), (1.22, 2.28), color=S2, ls="--")
    ax.text(3.7, 1.05, "validates every step", color=INK2, fontsize=7, ha="center")
    ax.set_title("F1. Inverting the experiment: from tracks to bonds and rates", loc="left")
    return finish(fig)


# F2 -------------------------------------------------------------------------------------------
@styled
def ladder() -> Figure:
    """F2: D(1)/D(k) against k on the three bond examples (WP2 fits), with the 1/k law."""
    em = json.loads((TABLES / "emission_fit.json").read_text())
    laws = pd.DataFrame(em["laws"])
    fig, ax = new_figure(figsize=(5.2, 3.8))
    k = np.arange(1, 7)
    for (mid, part), c, off in zip([("8PXAOX", "9NA"), ("BWPU3Z", "9NA"), ("9HV39E", "P22")],
                                   (S1, S2, S3), (-0.07, 0.07, 0.0)):
        fr = laws[(laws.movie == mid) & (laws.law == "free")].iloc[0]
        rho = [0.0] + [float(v) for v in re.findall(r"rho\d=(-?[\d.]+)", fr["shape"])]
        ratio = np.exp(-np.asarray(rho))          # D(1)/D(k)
        d = float(laws[(laws.movie == mid) & (laws.law == "k_plus_delta")].iloc[0]["shape"]
                  .split("=")[1])
        kk = np.linspace(1, 6, 50)
        ax.plot(kk, (kk + d) / (1 + d), color=c, lw=1.5, alpha=0.8)
        ax.plot(k + off, ratio, "o", color=c, ms=6, mec="white", mew=1.2,
                label=f"{mid} ({part}), δ = {d:.2f}")
    ax.plot(k, k, "--", color=GREY, lw=1.2, label="1/k law (δ = 0)")
    ax.set_xlabel("bonds k")
    ax.set_ylabel("D(1) / D(k)  (mobility drop, dimensionless)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.text(0.98, 0.04, "points: free level per k; lines: D(k) = D_anchor/(k + δ)\n"
            "3 bond examples, 1.11 M steps with true k (WP2, in-sample)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.8, color=INK2)
    ax.set_title("F2. Each bond slows the phage: 1/D is linear in k, offset δ", loc="left")
    return finish(fig)


# F3 -------------------------------------------------------------------------------------------
def pick_track(m: pd.DataFrame) -> int:
    """The track drawn in F3: 250–450 positions, k up to at least 4, the fourth by number of
    true changes (a typical long track, not the best decoded one)."""
    g = m.groupby("track_id").agg(n=("frame", "size"), kmax=("bonds", "max"),
                                  ch=("bonds", lambda b: int((np.diff(b.to_numpy()) != 0).sum())))
    cand = g[(g.n.between(250, 450)) & (g.kmax >= 4)].sort_values("ch", ascending=False)
    return int(cand.index[min(3, len(cand) - 1)])


def _bond_colorbar(fig: Figure, ax, k_top: int, label: str = "decoded bonds k"):
    cmap = ListedColormap(bond_colors(k_top))
    norm = BoundaryNorm(np.arange(0.5, k_top + 1), k_top)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.16,
                      ticks=np.arange(1, k_top + 1) if k_top <= 12
                      else np.arange(2, k_top + 1, 2))
    cb.set_label(label, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.5)
    return cmap, norm


def _draw_path(ax, x, y, k, cmap, norm, ms: float = 11) -> None:
    ax.plot(x, y, color=GREY, lw=0.6, zorder=1)
    ax.scatter(x, y, c=k, cmap=cmap, norm=norm, s=ms, edgecolors=[BOND_RING], linewidths=0.3,
               zorder=2)
    ax.plot(x[0], y[0], "o", ms=7, mfc="white", mec=INK, mew=1.2, zorder=3)
    box = {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.2}
    ax.annotate("lands", (x[0], y[0]), textcoords="offset points", xytext=(-7, -3), fontsize=7,
                color=INK, ha="right", va="top", bbox=box, zorder=4)
    ax.plot(x[-1], y[-1], "X", ms=7, mfc=INK, mec="white", mew=0.8, zorder=3)
    ax.annotate("last position", (x[-1], y[-1]), textcoords="offset points", xytext=(-7, 5),
                fontsize=7, color=INK, ha="right", va="bottom", bbox=box, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")


@styled
def track(movie: str = "9HV39E", track_id: int | None = None, version: str = "v4") -> Figure:
    """F3: one bond-example track: the path coloured by the decoded k, the step length, and the
    true k against the posterior mean and mode (the submitted answer)."""
    tr = bondkin.load_tracks("examples_bonds", movie)
    m = tr.merge(_posterior("examples_bonds", movie, version), on=["track_id", "frame"])
    info = bondkin.load_movies("examples_bonds").set_index("movie_id").loc[movie]
    dt, n_sites = float(info["dt_s"]), int(info["max_multivalency"])
    tid = pick_track(m) if track_id is None else int(track_id)
    t = m[m.track_id == tid].sort_values("frame")
    ts = (t.frame - t.frame.iloc[0]).to_numpy() * dt
    step = np.r_[np.nan, np.hypot(np.diff(t.x_um), np.diff(t.y_um))]
    fig = Figure(figsize=(10.2, 4.9))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.75], height_ratios=[1, 1.5], hspace=0.34,
                          wspace=0.22)
    a0 = fig.add_subplot(gs[:, 0])
    a1 = fig.add_subplot(gs[0, 1])
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    cmap, norm = _bond_colorbar(fig, a0, bond_scale_top(n_sites, t.k_mode.max()))
    _draw_path(a0, t.x_um.to_numpy(), t.y_um.to_numpy(), t.k_mode.to_numpy(), cmap, norm)
    a0.set_title("where it went", loc="left", fontsize=8.5)
    a1.plot(ts, step, color=GREY, lw=0.8)
    a1.set_ylabel("step length (µm)")
    a1.tick_params(labelbottom=False)
    a1.set_title("how far it moved in each frame", loc="left", fontsize=8.5)
    a2.step(ts, t.bonds, where="post", color=INK, lw=1.4, label="true k (example truth)")
    a2.plot(ts, t.k_mean, color=S1, lw=1.2, label="posterior mean k")
    a2.plot(ts, t.k_mode, ".", color=S2, ms=3, label="posterior mode (submitted)")
    a2.set_ylabel("bonds k")
    a2.set_xlabel("time since landing (s)")
    a2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7, ncol=3)
    hit = float((t.k_mode == t.bonds).mean())
    fig.suptitle(f"F3. One real track ({movie}, track {tid}, {len(t)} positions, dt = {dt:g} s):"
                 " motion → bonds", x=0.0, ha="left", fontweight="bold", fontsize=9.5, y=0.97)
    return finish(fig, f"Bond example (truth known; v5 bonds, in-sample for δ and τ_D). "
                  f"Share exact on this track {hit:.2f}; on the movie "
                  f"{float((m.k_mode == m.bonds).mean()):.3f} ({len(m)} positions). The decoder "
                  f"follows the level of the motion and smooths over short-lived states.")


# F4 -------------------------------------------------------------------------------------------
# one movie per class: reference with kdig > 0 (C09, C06), kdig = 0 (C12), 6× particles (C13),
# 6× LPS (C08), N = 18 (C01), 1/6 particles (C07), 6× particles and 1/6 LPS (C15)
CLOCK_MOVIES = [("examples_kinetics", "SAUJ7P"), ("examples_kinetics", "X6BIQ3"),
                ("examples_kinetics", "FZKVZK"), ("data", "8UY7RY"), ("data", "BA4UGK"),
                ("data", "JIJHW7"), ("data", "DMLCIP"), ("data", "PNW15U")]


def profile_file(set_name: str, movie: str, suffix: str, versions=("v4p18", "v2c")) -> Path:
    """A movie's depletion profile (``.json`` summary or ``.csv`` scan): the N = 18 re-run of the
    ten N = 18 test movies (v4p18) where it exists, else the converged run v2c (as in v5)."""
    for v in versions:
        p = bondkin.PROCESSED_DIR / "profiles" / v / set_name / f"{movie}.{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no depletion profile for {set_name}/{movie}")


def clock_curves(set_name: str, movie: str, n_points: int = 200, n_bins: int = 10) -> dict:
    """c(t) = 1 − κ·A(t) of one movie from its stored profile: the binding clock at its maximum
    with the 95 % profile interval, the landing clock, and the landing counts per time bin
    relative to the rate expected without depletion (Poisson error). Times in s."""
    from bondkin.depletion import bond_load, kappa_from_c_end, landing_times, read_profile
    from bondkin.prep import prepare_movie

    js = json.loads(profile_file(set_name, movie, "json").read_text())
    st = prepare_movie(set_name, movie)
    post = _posterior(set_name, movie, js["fit_version"])
    km = pd.DataFrame({"track_id": st.track_id, "frame": st.frame}).merge(
        post, on=["track_id", "frame"], how="left").k_mean.to_numpy()
    load = bond_load(st, km)
    t = np.linspace(0, st.n_frames * st.dt_s, n_points)
    A = load.A_at(t)
    pr = pd.read_csv(profile_file(set_name, movie, "csv"))
    rb = read_profile(pr.c_end, pr.ll_bind)                    # untempered, as in production
    c = lambda ce: 1 - kappa_from_c_end(ce, load) * A          # noqa: E731
    T_i, T_end = landing_times(st)
    h, e = np.histogram(T_i, bins=n_bins, range=(0, T_end))
    mid = 0.5 * (e[1:] + e[:-1])
    ref = h.mean() / np.mean(1 - kappa_from_c_end(js["land_c_hat"], load) * load.A_at(mid))
    return {"t_s": t, "bind": c(rb["c_hat"]), "bind_lo": c(rb["c_lo"]), "bind_hi": c(rb["c_hi"]),
            "bind_c": (rb["c_hat"], rb["c_lo"], rb["c_hi"]),
            "land": c(js["land_c_hat"]),
            "land_c": (js["land_c_hat"], js["land_c_lo"], js["land_c_hi"]),
            "bin_t_s": mid, "bin_rel": h / ref, "bin_err": np.sqrt(h) / ref,
            "n_tracks": st.n_tracks, "n_sites": js["n_sites"]}


@styled
def depletion_clocks(movies=CLOCK_MOVIES) -> Figure:
    """F4: the share of LPS left, c(t), from the binding clock (used) with its 95 % band, and
    from the landing clock (not used: it fails the kdig = 0 control), one movie per class."""
    cond = bondkin.load_conditions()
    info = _all_movies()
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    n, ncol = len(movies), 4
    nrow = (n + ncol - 1) // ncol
    fig, axes = new_figure(nrow, ncol, figsize=(3.3 * ncol, 2.95 * nrow), sharex=True,
                           sharey=True, squeeze=False)
    for ax, (s, mid) in zip(axes.flat, movies):
        cv = clock_curves(s, mid)
        ax.axhline(1, color=AXIS, lw=1)
        ax.fill_between(cv["t_s"], cv["bind_lo"], cv["bind_hi"], color=S1, alpha=0.15, lw=0)
        ax.errorbar(cv["bin_t_s"], cv["bin_rel"], yerr=cv["bin_err"], fmt="o", ms=3, color=S2,
                    alpha=0.55, lw=0.8, zorder=2)
        ax.plot(cv["t_s"], cv["land"], color=S2, lw=1.5, ls=(0, (5, 3)), zorder=3)
        ax.plot(cv["t_s"], cv["bind"], color=S1, lw=2.0, zorder=4)
        cid = info.loc[mid, "condition_id"]
        head = f"{mid} ({cid}): {setting_label(cond.loc[cid])}"
        sub = f"{cv['n_tracks']} tracks"
        if mid in truth.index:
            sub += f", true kdig = {truth.loc[mid, 'kdig']:.4f} 1/s"
        ax.set_title(f"{head}\n{sub}", fontsize=7.6, loc="left", fontweight="normal")
        b, lo, hi = cv["bind_c"]
        la = cv["land_c"]
        ax.text(0.03, 0.04, f"binding  c(T) = {b:.2f} [{lo:.2f}, {hi:.2f}]\n"
                f"landing  c(T) = {la[0]:.2f} [{la[1]:.2f}, {la[2]:.2f}]",
                transform=ax.transAxes, fontsize=6.6, color=INK2, va="bottom", linespacing=1.4)
        if mid in truth.index and truth.loc[mid, "kdig"] == 0:
            ax.text(0.97, 0.95, "control without cleavage:\nbinding clock flat, landing\n"
                    "clock reads false depletion", transform=ax.transAxes, fontsize=6.6,
                    color=INK, ha="right", va="top", linespacing=1.3,
                    bbox={"fc": "white", "ec": AXIS, "lw": 0.6, "boxstyle": "round,pad=0.3"})
    for ax in axes[-1]:
        ax.set_xlabel("time in the movie t (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of LPS left, c(t)")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes[0, 0].set_ylim(0.3, 1.3)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=S1, lw=2, label="binding clock (used for kdig)"),
               Patch(fc=S1, alpha=0.15, label="its 95 % profile interval"),
               Line2D([], [], color=S2, lw=1.5, ls=(0, (5, 3)),
                      label="landing clock (not used: fails the control)"),
               Line2D([], [], color=S2, marker="o", ms=3, lw=0.8, alpha=0.6,
                      label="landings per time bin / expected at c = 1")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.965), ncol=4,
               fontsize=7.5, handlelength=2.2, columnspacing=1.6)
    fig.suptitle("F4. Only cleavage uses up LPS: binding slows down as the surface is depleted",
                 x=0.0, ha="left", fontweight="bold", fontsize=9.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return finish(fig, "Model: c(t) = 1 − κ·A(t), A(t) = bond-seconds accumulated by all "
                  "particles of the movie; c(T) is its value at the movie end. The binding clock "
                  "is fitted inside the bond HMM (per-track rate multipliers and a mobility "
                  "drift included); the landing clock is the fall of the landing rate. One movie "
                  "per condition class; the three with a true kdig are kinetics examples.")


# F5 -------------------------------------------------------------------------------------------
def _per_twin(path: Path) -> pd.Series:
    text = path.read_text().split("\n", 1)[1]
    per, _ = parse_bonds_output(text)
    return per.set_index("movie_id")["share_exact"]


@styled
def ceiling() -> Figure:
    """F5: share exact on twins decoded with true and with fitted parameters, per setting,
    against the real bond examples (organisers' score.py outputs)."""
    rows = []
    for mid in ("8PXAOX", "9HV39E", "BWPU3Z"):
        for kind, lab in (("pred_true", "twin, true parameters (ceiling)"),
                          ("pred_fit", "twin, fitted")):
            s = _per_twin(TABLES / f"twin_examples_score_{kind}.txt")
            s = s[s.index.str.startswith(mid)]
            rows += [{"setting": f"{mid} example", "kind": lab, "v": v} for v in s]
    real = sorted((TABLES / "scores").glob("*_v5.txt"))[-1].read_text()
    block = real[real.index("score.py bonds"):].split("\n", 1)[1]
    per, _ = parse_bonds_output(block.lstrip("\n"))
    for mid, v in per.set_index("movie_id")["share_exact"].items():
        rows.append({"setting": f"{mid} example", "kind": "real movie (v5)", "v": float(v)})
    labels = {"C01": "N = 18 (C01)", "C03": "N = 18, P22 (C03)", "C05": "high noise (C05)",
              "C09": "reference (C09)", "C10": "dt = 0.2 s (C10)", "C11": "dt = 5 s (C11)",
              "C15": "6× particles, 1/6 LPS (C15)"}
    for suite in ("hard", "hard_more"):
        for kind, lab in (("pred_true", "twin, true parameters (ceiling)"),
                          ("pred_fit", "twin, fitted")):
            s = _per_twin(TABLES / f"twin_{suite}_score_{kind}.txt")
            for tid, v in s.items():
                rows.append({"setting": labels[tid[:3]], "kind": lab, "v": float(v)})
    df = pd.DataFrame(rows)
    order = (df[df.kind.str.startswith("twin, true")].groupby("setting").v.mean()
             .sort_values().index.tolist())
    fig, ax = new_figure(figsize=(6.8, 4.4))
    y = {s: i for i, s in enumerate(order)}
    style = {"twin, true parameters (ceiling)": (S1, "o", -0.14),
             "twin, fitted": (S3, "s", 0.0), "real movie (v5)": (S2, "D", 0.14)}
    for kind, (c, mk, off) in style.items():
        d = df[df.kind == kind]
        mu = d.groupby("setting").v.mean()
        ax.scatter(d.v, [y[s] + off for s in d.setting], s=10, color=c, alpha=0.35, lw=0)
        ax.scatter(mu.values, [y[s] + off for s in mu.index], s=36, color=c, marker=mk,
                   edgecolor="white", lw=1, label=kind, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{s}  (n = {int((df.setting == s).sum())})" for s in order], fontsize=7.5)
    ax.set_xlabel("share of positions with the exact bond count (organisers' score.py)")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("F5. Bond accuracy sits at the information limit in every setting", loc="left")
    return finish(fig, "Small points: single twins or movies; large: means. Twins: WP4 (10 per "
                  "example, 3 bond examples) and WP8 (3–8 per setting).")


# F6 -------------------------------------------------------------------------------------------
def _reliability_axis(a, mean_p, hit_rate, positions, label: str) -> None:
    a.plot([0, 1], [0, 1], "--", color=GREY, lw=1.2, label="perfect calibration")
    a.plot(mean_p, hit_rate, "-o", color=S1, ms=6, mec="white", mew=1, label=label)
    for p, h, n in zip(mean_p, hit_rate, positions):
        a.annotate(f"{n / 1e3:.0f}k" if n >= 1000 else f"{int(n)}", (p, h),
                   textcoords="offset points", xytext=(4, -10), fontsize=6.5, color=INK2)
    a.set_xlim(0.3, 1.0)
    a.set_ylim(0.3, 1.0)
    a.set_xlabel("posterior probability of the decoded k")
    a.set_ylabel("observed share correct")
    a.legend(loc="upper left", fontsize=7)


@styled
def calibration() -> Figure:
    """F6: reliability of the bond posterior (bond examples) and interval coverage on twins."""
    rel = pd.read_csv(TABLES / "validation_reliability.csv")
    cov_path = TABLES / "validation_coverage.csv"
    ncol = 2 if cov_path.exists() else 1
    fig, axes = new_figure(1, ncol, figsize=(5.6 * ncol, 3.9),
                           gridspec_kw={"wspace": 0.6} if ncol == 2 else None)
    axes = np.atleast_1d(axes)
    a = axes[0]
    _reliability_axis(a, rel.mean_p_mode, rel.hit_rate, rel.positions, "bond examples (v5)")
    a.set_title("F6a. Bond posterior is calibrated", loc="left")
    a.text(0.98, 0.03, "1.11 M positions, 3 movies\nlabels: positions per bin",
           transform=a.transAxes, ha="right", fontsize=6.8, color=INK2)
    if ncol == 2:
        cov = pd.read_csv(cov_path)
        b = axes[1]
        yy = np.arange(len(cov))
        b.barh(yy, cov.coverage, height=0.55, color=S1)
        b.axvspan(0.85, 0.95, color=S3, alpha=0.15, lw=0)
        b.axvline(0.90, color=GREY, lw=1, ls="--")
        b.set_yticks(yy)
        lab = {"depletion twins": "class prior", "atlas twins": "atlas"}
        b.set_yticklabels([f"{r.parameter}, {lab.get(r.data, r.data)} (n = {r.n})"
                           + (" *" if r.parameter in ("kdig", "koff") and r.data == "atlas twins"
                              else "") for r in cov.itertuples()], fontsize=7)
        b.set_xlim(0, 1)
        b.set_xlabel("share of twins with the truth inside the 90 % interval\n"
                     "(shaded: target 85–95 %)")
        b.set_title("F6b. Interval coverage on twins", loc="left")
    return finish(fig, "F6b: atlas twins were not used to set the twin spread that widens the "
                  "intervals; * movie alone with a flat prior on f (wide, over-covering); "
                  "D_anchor: lower bound (fit standard error omitted); class prior: WP7 twin "
                  "check.")


# F7 -------------------------------------------------------------------------------------------
@styled
def atlas() -> Figure:
    """F7: identifiability atlas (twins of SAUJ7P, one factor at a time): width of the 90 %
    interval of f = kdig/kloss from one movie, and the bond share exact."""
    r = pd.read_csv(TABLES / "atlas_rows.csv")
    ref = r[r.cell == "ref"]
    factors = [("particle concentration", "particle concentration (× reference)"),
               ("LPS concentration", "LPS concentration (× reference)"),
               ("frame interval (s)", "frame interval dt (s)"),
               ("movie length (h)", "movie length (h)")]
    fig, axes = new_figure(2, 4, figsize=(11, 5.2), sharey="row")
    for j, (fac, lab) in enumerate(factors):
        d = pd.concat([r[r.factor == fac], ref.assign(factor=fac)])
        g = d.groupby("level").agg(w=("f_width90", "mean"), s=("score", "mean"),
                                   n=("twin_id", "size")).sort_index()
        a, b = axes[0, j], axes[1, j]
        a.plot(g.index, g.w, "-o", color=S1, ms=6, mec="white", mew=1)
        a.scatter(d.level, d.f_width90, s=12, color=S1, alpha=0.45, lw=0)
        a.set_ylim(0, 1)
        b.plot(g.index, g.s, "-o", color=S3, ms=6, mec="white", mew=1)
        b.scatter(d.level, d.score, s=9, color=S3, alpha=0.4, lw=0)
        for ax in (a, b):
            ax.set_xscale("log")
            ax.set_xticks(g.index)
            ax.set_xticklabels([f"1/{1 / v:.0f}" if v < 0.19 else f"{v:g}" for v in g.index])
            ax.minorticks_off()
        b.set_xlabel(lab)
        a.set_title(f"{fac} (n = {int(g.n.sum())})", fontsize=8.5)
    axes[0, 0].set_ylabel("90 % interval width of\nf = kdig/kloss (one movie)")
    axes[1, 0].set_ylabel("bond share exact\n(organisers' score.py)")
    fig.suptitle("F7. Identifiability atlas: what one movie can tell, one factor at a time "
                 "(twins of SAUJ7P, movie alone, flat prior on f)", x=0.0, ha="left",
                 fontweight="bold", fontsize=9.5)
    fig.tight_layout()
    return finish(fig, "Lower width = cleavage and release better separated by one movie (1 = no "
                  "information: f anywhere in [0, 1]). Reference: true f = 0.55, 954 tracks, 1 h, "
                  "dt = 1 s. Large points: means of 2 twins (small points), reference shared by "
                  "all panels.")


# F8 -------------------------------------------------------------------------------------------
_SETS = [("data", S1, "o", -0.2, "data/ (75)"),
         ("test", S2, "s", 0.05, "test/ (75, class inferred)"),
         ("examples_kinetics", S3, "D", 0.25, "examples (6)"),
         ("examples_bonds", S3, "D", 0.25, None)]


@styled
def parameters() -> Figure:
    """F8: the submitted kon, koff, kdig and D_anchor per movie by class, with 90 % intervals."""
    k = pd.read_csv(TABLES / "kinetics_v5.csv")
    classes = sorted(k["class"].dropna().unique())
    pars = [("kon", "kon (1/s)"), ("koff", "koff (1/s)"), ("kdig", "kdig (1/s)"),
            ("D_anchor", "D_anchor (µm²/s)")]
    fig, axes = new_figure(4, 1, figsize=(10, 10), sharex=True)
    x0 = {c: i for i, c in enumerate(classes)}
    for ax, (p, lab) in zip(axes, pars):
        for s, c, mk, off, leg in _SETS:
            d = k[k.set == s].copy()
            if d.empty:
                continue
            rng = np.random.default_rng(20261217)
            xs = d["class"].map(x0) + off + rng.uniform(-0.07, 0.07, len(d))
            v = d[p].to_numpy(float)
            lo = d[f"{p}_lo90"].to_numpy(float)
            hi = d[f"{p}_hi90"].to_numpy(float)
            floor = 1e-4 if p != "D_anchor" else 1e-3
            zero = v <= 0
            vv = np.where(zero, floor, v)
            ax.vlines(xs[~zero], np.maximum(lo[~zero], floor), hi[~zero], color=c, lw=0.8,
                      alpha=0.5)
            ax.scatter(xs[~zero], vv[~zero], s=14, color=c, marker=mk, lw=0, label=leg)
            if zero.any():
                ax.scatter(xs[zero], vv[zero], s=22, facecolor="white", edgecolor=c,
                           marker="v", lw=1.2, label=f"{leg.split(' ')[0]}: answered 0"
                           if leg else None)
        ax.set_yscale("log")
        ax.set_ylabel(lab)
    axes[-1].set_xticks(range(len(classes)))
    axes[-1].set_xticklabels(classes)
    axes[-1].set_xlabel("condition class (test movies: most probable class, WP6)")
    axes[0].legend(loc="upper left", fontsize=7, ncol=3)
    n_zero = int((k.kdig <= 0).sum())
    axes[2].set_title(f"open triangles: kdig answered exactly 0 ({n_zero} movies), drawn at the "
                      "scorer floor 1e-4", loc="right", fontsize=7, fontweight="normal",
                      color=INK2)
    axes[0].set_title(f"F8. Submitted parameters (v5) per movie with 90 % intervals "
                      f"({len(k)} movies)", loc="left")
    return finish(fig)


# F9 -------------------------------------------------------------------------------------------
def score_log() -> pd.DataFrame:
    """The last scoring run of each version v0…v5 on the examples (``scores_log.md``)."""
    t = read_md_tables(TABLES / "scores_log.md")[0]
    t = t.rename(columns={"bonds share exact (all)": "bonds"})
    for c in ("bonds", "kon", "koff", "kdig", "D_anchor"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t[t.version.str.fullmatch(r"v\d")]
    return t.groupby("version", sort=False).tail(1).sort_values("version").reset_index(drop=True)


@styled
def scores() -> Figure:
    """F9: the organisers' scores on the example movies, version by version."""
    t = score_log()
    panels = [("bonds", "bonds: share exact", "higher is better", False),
              ("kon", "kon error", "lower is better", True),
              ("koff", "koff error", "lower is better", True),
              ("kdig", "kdig error", "lower is better", True),
              ("D_anchor", "D_anchor error", "lower is better", True)]
    fig, axes = new_figure(1, 5, figsize=(12.0, 2.9), gridspec_kw={"wspace": 0.6})
    x = np.arange(len(t))
    for ax, (col, name, sub, log) in zip(axes, panels):
        v = t[col].to_numpy(float)
        ax.plot(x, v, "-o", color=S1, ms=6, mec="white", mew=1.2)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(0.002, 1.0)
        else:
            ax.set_ylim(0.38, 0.62)
        for i, j in ((0, 1), (len(t) - 1, len(t) - 2)):   # label away from the line
            up = v[j] <= v[i]
            ax.annotate(f"{v[i]:.3f}", (x[i], v[i]), textcoords="offset points",
                        xytext=(0, 8 if up else -14), ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(t.version)
        ax.set_xlim(-0.5, len(t) - 0.5)
        ax.set_title(f"{name}\n", loc="left", fontsize=8.5)
        ax.text(0.0, 1.03, sub, transform=ax.transAxes, fontsize=7, color=INK2)
    axes[0].set_ylabel("share of positions with the exact k")
    axes[1].set_ylabel("mean |log10 error|")
    fig.suptitle("F9. Scores on the example movies, version by version (organisers' score.py, "
                 "unmodified)", x=0.0, ha="left", fontweight="bold", fontsize=9.5, y=1.08)
    return finish(fig, "Bonds: the three bond examples (1.11 M positions). Parameters: the three "
                  "kinetics examples; 0.1 in log10 is a factor 1.26. v1: exact HMM with the "
                  "particle mobility scale; v2: δ per movie; v3: LPS depletion clock; v4: N "
                  "inferred for test movies; v5: class hierarchy over kdig/kloss and "
                  "expected-loss answers. Partly in-sample: δ, τ_D and L_ref were measured on "
                  "example movies.")


# F10 ------------------------------------------------------------------------------------------
@styled
def ablation() -> Figure:
    """F10: what each part of the model buys: bond share exact (examples and twins) and the
    errors of the rates and D_anchor on twins, with one more part switched on per row."""
    ab = pd.read_csv(TABLES / "validation_ablation.csv")
    err = read_md_tables(TABLES / "validation_ablation.md")[1]
    err = err.rename(columns={err.columns[0]: "step"})
    v0 = float(score_log().set_index("version").loc["v0", "bonds"])
    steps = ["v0 baseline: windowed D on the ladder", *ab["step"]]
    y = np.arange(len(steps))[::-1]
    fig, (a, b) = new_figure(1, 2, figsize=(10.5, 3.3), sharey=True,
                             gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1]})
    ex = np.r_[v0, ab["examples: share exact (all)"].to_numpy(float)]
    tw = np.r_[np.nan, ab["twins: share exact (all)"].to_numpy(float)]
    a.plot(ex, y + 0.12, "o", color=S1, ms=7, mec="white", mew=1.2,
           label="bond examples (real, partly in-sample)")
    a.plot(tw, y - 0.12, "s", color=S3, ms=7, mec="white", mew=1.2,
           label="twins of the examples (truth known)")
    for xv, yv in zip(ex, y):
        a.annotate(f"{xv:.3f}", (xv, yv + 0.12), textcoords="offset points", xytext=(8, -2.5),
                   fontsize=7, color=INK)
    a.set_yticks(y)
    a.set_yticklabels(steps, fontsize=7.5)
    a.set_xlim(0.40, 0.60)
    a.set_ylim(-0.6, len(steps) - 0.4)
    a.set_xlabel("bond share exact (organisers' score.py)")
    a.legend(loc="lower left", fontsize=7)
    a.set_title("bonds", loc="left", fontsize=8.5)
    cols = [("kon mean abs error", "kon", S1, "o", 0.2), ("kloss mean abs error", "kloss", S2,
            "s", 0.0), ("D_anchor mean abs error", "D_anchor", S3, "D", -0.2)]
    for col, lab, c, mk, off in cols:
        b.plot(pd.to_numeric(err[col]).to_numpy(), y[1:] + off, mk, color=c, ms=7, mec="white",
               mew=1.2, label=lab)
    b.set_xscale("log")
    b.set_xlabel("mean |log10 error| on the twins (3 twins: indicative)")
    b.legend(loc="upper left", fontsize=7, ncol=3)
    b.set_title("rates and mobility", loc="left", fontsize=8.5)
    fig.suptitle("F10. Ablation: the particle's own mobility scale is the largest single gain",
                 x=0.0, ha="left", fontweight="bold", fontsize=9.5, y=1.02)
    return finish(fig, "Each row refits the three bond examples (1.11 M positions) and one twin "
                  "of each with one more part of the model switched on. The pair emission "
                  "(bridge-mean step variance) is in the engine from v1 and was not ablated.")


# F11 ------------------------------------------------------------------------------------------
@styled
def delta_per_movie() -> Figure:
    """F11: the ladder offset δ fitted freely per movie (HMM, no truth used), by condition."""
    d = pd.read_csv(TABLES / "delta_free.csv").sort_values(["particle", "condition_id", "delta"])
    fig, ax = new_figure(figsize=(9.5, 3.6))
    x, ticks, pos = [], [], 0.0
    for (part, cid), g in d.groupby(["particle", "condition_id"], sort=False):
        xs = pos + np.arange(len(g))
        x.extend(xs)
        ticks.append((xs.mean(), f"{cid}\n{part}, N = {int(g.n_sites.iloc[0])}"))
        pos = xs[-1] + 2.2
    d = d.assign(x=x)
    for part, c in (("9NA", S1), ("P22", S2)):
        g = d[d.particle == part]
        ax.errorbar(g.x, g.delta, yerr=g.se_delta, fmt="o", color=c, ms=5, mec="white", mew=0.8,
                    lw=0.9, label=f"{part} ({len(g)} movies)")
        ref = float(g.delta_type.iloc[0])
        ax.plot([g.x.min() - 0.8, g.x.max() + 0.8], [ref, ref], color=INK2, lw=1.5,
                ls=(0, (6, 4)))
        ax.annotate(f"δ from true k (WP2), {part}: {ref:.2f}", (g.x.min() - 0.6, ref),
                    textcoords="offset points", xytext=(0, 5), fontsize=7, color=INK2)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=7.5)
    ax.set_ylabel("ladder offset δ (dimensionless)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ax.set_title("F11. D(k) = D_anchor/(k + δ): δ differs between movies more than between "
                 "phages", loc="left")
    return finish(fig, f"{len(d)} movies (data/ and the six examples), bond HMM with δ free; "
                  "bars: ±1 standard error of the fit. On 30 twins with one true δ each, the "
                  "free δ is unbiased with a spread of 0.02 per movie, so the larger spread "
                  "between real movies is not fit noise: δ is fitted per movie in the "
                  "submission.")


# F12 ------------------------------------------------------------------------------------------
@styled
def events() -> Figure:
    """F12: precision, recall and F1 of single bond changes (±3 frames), real and twins."""
    t = read_md_tables(TABLES / "validation_events.md")[0]
    t = t[t.events == "all"]
    series = [("examples (real)", "v5, fitted", S1, "o", 0.22, "bond examples, real movies"),
              ("twins of the examples", "fitted", S3, "s", 0.0, "their twins, fitted parameters"),
              ("twins of the examples", "true parameters", S2, "D", -0.22,
               "their twins, true parameters")]
    metrics = [("precision", "precision\n(decoded changes that are real)"),
               ("recall", "recall\n(real changes that are decoded)"), ("f1", "F1")]
    fig, ax = new_figure(figsize=(7.4, 2.9))
    y = np.arange(len(metrics))[::-1]
    for data, dec, c, mk, off, lab in series:
        r = t[(t.data == data) & (t.decoder == dec)].iloc[0]
        v = [float(r[m]) for m, _ in metrics]
        ax.plot(v, y + off, mk, color=c, ms=7, mec="white", mew=1.2,
                label=f"{lab} ({int(r.movies)} movies, {int(r.n_true):,} true changes)")
        if data.startswith("examples"):
            for xv, yv in zip(v, y):
                ax.annotate(f"{xv:.2f}", (xv, yv + off), textcoords="offset points",
                            xytext=(9, -2.5), fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([m[1] for m in metrics], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(metrics) - 0.4)
    ax.set_xlabel("share (events matched one-to-one within ±3 frames, same track and sign)")
    ax.legend(loc="center right", fontsize=7)
    ax.set_title("F12. Four in five single bond changes cannot be seen one by one", loc="left")
    return finish(fig, "Events: unit changes of k between consecutive positions, from the "
                  "submitted per-position answer. Real movies and twins give the same numbers, "
                  "and the twins follow the model exactly: the low recall is a limit of the "
                  "information in the motion, not a defect of the decoder.")


# F13 ------------------------------------------------------------------------------------------
@styled
def n_selection() -> Figure:
    """F13: evidence for N = 18 against N = 6 per movie (Λ = log marginal likelihood ratio)."""
    d = pd.read_csv(TABLES / "n_selection.csv")
    rows = [("known N = 6", d[d.n_known == 6]), ("known N = 18", d[d.n_known == 18]),
            ("test movies (N not given)", d[d.n_known.isna()])]
    fig, ax = new_figure(figsize=(9.2, 3.0))
    rng = np.random.default_rng(20261217)
    done = set()
    for i, (lab, g) in enumerate(rows[::-1]):
        for n, c, mk in ((6, S1, "o"), (18, S2, "D")):
            h = g[g.n_sites == n]
            if h.empty:
                continue
            ax.scatter(h.margin_ll, i + rng.uniform(-0.2, 0.2, len(h)), s=26, color=c, marker=mk,
                       edgecolor="white", lw=0.7, alpha=0.9,
                       label=None if n in done else f"answered N = {n}")
            done.add(n)
    ax.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.set_xscale("symlog", linthresh=10)
    lim = 1.5 * float(d.margin_ll.abs().max())
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{lab} (n = {len(g)})" for lab, g in rows[::-1]], fontsize=8)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Λ = log evidence for N = 18 − log evidence for N = 6   (symmetric log scale)")
    ax.legend(loc="upper right", fontsize=7.5)
    known = d[d.n_known.notna()]
    right = int((known.n_sites == known.n_known).sum())
    equal = int((known.n_equal_odds == known.n_known).sum())
    n18 = int((d[d.n_known.isna()].n_sites == 18).sum())
    ax.set_title(f"F13. N read from the motion: {right}/{len(known)} known movies right, "
                 f"{n18} test movies answered N = 18", loc="left")
    return finish(fig, "Each movie is fitted at N = 6 and at N = 18; the answer combines Λ with "
                  "prior odds from a class model on features that do not depend on N "
                  f"(leave-one-out for the known movies; with equal odds {equal} of "
                  f"{len(known)}). Where particles rarely hold more than two bonds (C14, C15) "
                  "the motion does not fix N and the prior decides.")


# F14 ------------------------------------------------------------------------------------------
def _class_axis(ax, classes, short: bool = True) -> None:
    cond = bondkin.load_conditions()
    labels = []
    for c in classes:
        s = setting_label(cond.loc[c]).replace("reference settings", "reference")
        if short:
            s = s.replace("particles", "part.").replace(", ", "\n")
        labels.append(f"{c}\n{s}")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.grid(axis="x", visible=False)


@styled
def depletion_by_class() -> Figure:
    """F14: LPS left at the movie end, c(T), from the binding clock of every movie, by class."""
    k = pd.read_csv(TABLES / "kinetics_v5.csv")
    rows = []
    for r in k.itertuples():
        js = json.loads(profile_file(r.set, r.movie_id, "json").read_text())
        rows.append((js["bind_c_hat"], js["bind_c_lo"], js["bind_c_hi"]))
    k[["c", "lo", "hi"]] = rows
    classes = sorted(k["class"].dropna().unique())
    x0 = {c: i for i, c in enumerate(classes)}
    fig, ax = new_figure(figsize=(10.5, 3.9))
    ax.axhline(1, color=AXIS, lw=1)
    for s, c, mk, off, leg in _SETS:
        d = k[k.set == s]
        rng = np.random.default_rng(20261217)
        xs = d["class"].map(x0) + off + rng.uniform(-0.08, 0.08, len(d))
        ax.vlines(xs, d.lo, d.hi, color=c, lw=0.8, alpha=0.45)
        ax.scatter(xs, d.c, s=16, color=c, marker=mk, lw=0, label=leg, zorder=3)
    _class_axis(ax, classes)
    ax.set_ylabel("share of LPS left at the movie end, c(T)")
    ax.set_ylim(0.25, 1.06)
    ax.legend(loc="lower left", fontsize=7.5, ncol=3)
    ax.set_title(f"F14. How much LPS each movie used up ({len(k)} movies, binding clock with "
                 "95 % profile intervals)", loc="left")
    return finish(fig, "c(T) = 1 means no measurable depletion: the split of kloss into koff and "
                  "kdig then rests on the class prior (WP7). Depletion is strongest with six "
                  "times more particles (C02, C13) or six times more LPS to hold bonds (C08), "
                  "and c(T) stays at or near 1 in C12 and C14. Test movies are drawn at their "
                  "most probable class (WP6).")


# F15 ------------------------------------------------------------------------------------------
@styled
def cleaved_share() -> Figure:
    """F15: the answered share of cleavage f = kdig/(koff + kdig) per movie, by class, with the
    truth of the three kinetics examples and the class probability of no cleavage."""
    k = pd.read_csv(TABLES / "kinetics_v5.csv")
    k["f"] = k.kdig / (k.koff + k.kdig)
    cls = read_md_tables(TABLES / "hierarchy_v5.md")[0].set_index("class")
    p_zero = pd.to_numeric(cls["p_zero"])
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    classes = sorted(k["class"].dropna().unique())
    x0 = {c: i for i, c in enumerate(classes)}
    fig, ax = new_figure(figsize=(10.5, 3.9))
    for s, c, mk, off, leg in _SETS:
        d = k[k.set == s]
        rng = np.random.default_rng(20261217)
        xs = d["class"].map(x0) + off + rng.uniform(-0.08, 0.08, len(d))
        ax.scatter(xs, d.f, s=18, color=c, marker=mk, lw=0, label=leg, zorder=3, clip_on=False)
        for xv, r in zip(xs, d.itertuples()):
            if r.movie_id in truth.index:
                t = truth.loc[r.movie_id]
                ft = t.kdig / (t.koff + t.kdig)
                ax.plot([xv + 0.16, xv + 0.16], [r.f, ft], color=INK2, lw=0.8)
                ax.plot(xv + 0.16, ft, "x", color=INK, ms=6, mew=1.5, zorder=4, clip_on=False,
                        label="truth (3 kinetics examples)" if r.movie_id == truth.index[0]
                        else None)
    for c in classes:
        if p_zero.get(c, 0) >= 0.05:
            ax.annotate(f"P₀ = {p_zero[c]:.2f}", (x0[c], 0.9), ha="center", va="center",
                        fontsize=7.2, color=INK)
    _class_axis(ax, classes)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("answered share of cleavage,\nf = kdig / (koff + kdig)")
    ax.legend(loc="upper left", fontsize=7.5, ncol=4)
    n_zero = int((k.kdig <= 0).sum())
    ax.set_title(f"F15. Release or cleavage: f ≈ 0.5 where the enzyme works; {n_zero} movies "
                 "answered kdig = 0", loc="left")
    return finish(fig, "One movie alone rarely separates the two (F7, F14): the answer pools the "
                  "movies of a class (empirical Bayes, leave-one-out priors) and minimises the "
                  "scorer's expected loss, which prices a wrong zero at about 2 log10 units. "
                  "P₀: probability that the class does not cleave (shown where ≥ 0.05). "
                  "Crosses: truth of the three kinetics examples (X6BIQ3 lies outside its 90 % "
                  "interval).")


# One-movie plots (notebooks/01_demo.ipynb) ------------------------------------------------------
@styled
def movie_overview(st) -> Figure:
    """The tracks of one movie (``MovieSteps``): their paths in the field of view and when each
    particle is on the surface (landing to last position; right-censored ones marked)."""
    from matplotlib.collections import LineCollection
    fig, (a, b) = new_figure(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    segs = [np.c_[st.x_um[st.track_slice(j)], st.y_um[st.track_slice(j)]]
            for j in range(st.n_tracks)]
    a.add_collection(LineCollection(segs, colors=S1, linewidths=0.5, alpha=0.7))
    a.autoscale()
    a.set_aspect("equal", adjustable="datalim")
    a.set_xlabel("x (µm)")
    a.set_ylabel("y (µm)")
    a.set_title(f"paths of {st.n_tracks} tracks", loc="left", fontsize=8.5)
    order = np.argsort(st.first_frame, kind="stable")
    t0, t1 = st.first_frame[order] * st.dt_s, st.last_frame[order] * st.dt_s
    cen = st.censored[order]
    y = np.arange(st.n_tracks)
    for mask, c, lab in ((~cen, S1, "leaves before the movie ends"),
                         (cen, S2, "still on the surface at the movie end (right-censored)")):
        b.add_collection(LineCollection([[(u, i), (v, i)] for u, v, i in
                                         zip(t0[mask], t1[mask], y[mask])], colors=c,
                                        linewidths=0.9, label=f"{lab} ({int(mask.sum())})"))
    b.set_xlim(0, st.n_frames * st.dt_s)
    b.set_ylim(-1, st.n_tracks)
    b.set_xlabel("time in the movie (s)")
    b.set_ylabel("track, ordered by landing time")
    b.legend(loc="upper left", fontsize=7)
    b.set_title("when each particle is on the surface", loc="left", fontsize=8.5)
    fig.suptitle(f"{st.movie_id}: {st.n_positions:,} positions, dt = {st.dt_s:g} s, "
                 f"{st.n_frames * st.dt_s / 60:.0f} min", x=0.0, ha="left", fontweight="bold",
                 fontsize=9.5)
    return finish(fig)


@styled
def confusion(k_true: np.ndarray, k_mode: np.ndarray, n_sites: int) -> Figure:
    """Decoded against true bond count: P(decoded k | true k) and how common each true k is."""
    ct = pd.crosstab(pd.Series(k_true, name="t"), pd.Series(k_mode, name="d")).reindex(
        index=range(1, n_sites + 1), columns=range(1, n_sites + 1), fill_value=0)
    n = ct.sum(axis=1).to_numpy()
    M = ct.to_numpy() / np.maximum(n[:, None], 1)
    fig, (a, b) = new_figure(1, 2, figsize=(8.4, 3.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.08})
    a.imshow(M, cmap=CMAP_PROB, vmin=0, vmax=1, origin="lower",
                  extent=(0.5, n_sites + 0.5, 0.5, n_sites + 0.5), aspect="auto")
    for i in range(n_sites):
        for j in range(n_sites):
            if n[i] and M[i, j] >= 0.005:
                a.text(j + 1, i + 1, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="white" if M[i, j] > 0.45 else INK)
    a.set_xticks(range(1, n_sites + 1))
    a.set_yticks(range(1, n_sites + 1))
    a.set_xlabel("decoded k (posterior mode)")
    a.set_ylabel("true k")
    a.grid(False)
    b.barh(range(1, n_sites + 1), n / n.sum(), height=0.6, color=S1)
    for i, v in enumerate(n / n.sum()):
        b.text(v + 0.008, i + 1, f"{v:.0%}", va="center", fontsize=7.5, color=INK)
    b.set_xlabel("share of all positions")
    b.set_xlim(0, max(n / n.sum()) * 1.25)
    b.grid(axis="y", visible=False)
    b.set_title("how common each true k is", loc="left", fontsize=8.5)
    hit = float((k_true == k_mode).mean())
    near = float((np.abs(k_true - k_mode) <= 1).mean())
    a.set_title("P(decoded k | true k): rows sum to 1", loc="left", fontsize=8.5)
    fig.suptitle(f"exact {hit:.3f}, within one bond {near:.3f} ({k_true.size:,} positions)",
                 x=0.125, y=0.995, ha="left", fontsize=9.5, fontweight="bold", color=INK)
    return fig


@styled
def track_detail(t_s: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, gamma: np.ndarray,
                 k_true: np.ndarray | None = None, title: str = "") -> Figure:
    """One track: its path coloured by the decoded k, the step length, and the full posterior
    P(k | track) at every position (``gamma``: positions × N) with the true k where known."""
    n_sites = gamma.shape[1]
    k_mode = gamma.argmax(1) + 1
    k_mean = gamma @ np.arange(1, n_sites + 1)
    fig = Figure(figsize=(10.4, 5.0))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.75], height_ratios=[1, 1.6], hspace=0.3,
                          wspace=0.22)
    a0 = fig.add_subplot(gs[:, 0])
    a1 = fig.add_subplot(gs[0, 1])
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    k_top = bond_scale_top(n_sites, k_mode.max())
    cmap, norm = _bond_colorbar(fig, a0, k_top, "decoded bonds k" if k_top == n_sites else
                                f"decoded bonds k (N = {n_sites}; none decoded above {k_top})")
    _draw_path(a0, x_um, y_um, k_mode, cmap, norm)
    a0.set_title("path, coloured by the decoded k", loc="left", fontsize=8.5)
    step = np.r_[np.nan, np.hypot(np.diff(x_um), np.diff(y_um))]
    a1.plot(t_s, step, color=GREY, lw=0.8)
    a1.set_ylabel("step length (µm)")
    a1.tick_params(labelbottom=False)
    a1.set_title("step length: the only input", loc="left", fontsize=8.5)
    edges = np.r_[t_s[0] - 0.5 * (t_s[1] - t_s[0]), 0.5 * (t_s[1:] + t_s[:-1]),
                  t_s[-1] + 0.5 * (t_s[-1] - t_s[-2])]
    kmax = int(min(n_sites, max(k_mode.max(), k_true.max() if k_true is not None else 0) + 1))
    im = a2.pcolormesh(edges, np.arange(0.5, kmax + 1), gamma[:, :kmax].T, cmap=CMAP_PROB,
                       vmin=0, vmax=1, shading="flat", rasterized=True)
    if k_true is not None:
        a2.step(t_s, k_true, where="mid", color=INK, lw=1.4, label="true k")
    a2.plot(t_s, k_mean, color=S2, lw=1.4, label="posterior mean of k")
    a2.set_yticks(range(1, kmax + 1))
    a2.set_ylabel("bonds k")
    a2.set_xlabel("time since landing (s)")
    a2.grid(False)
    a2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7, ncol=2)
    cb = fig.colorbar(im, ax=[a1, a2], fraction=0.03, pad=0.02)
    cb.set_label("posterior probability P(k | track)", fontsize=7.5)
    cb.outline.set_visible(False)
    if title:
        fig.suptitle(title, x=0.0, ha="left", fontweight="bold", fontsize=9.5, y=0.97)
    return fig


@styled
def ladder_check(k: np.ndarray, D_um2_s: np.ndarray, n_steps: np.ndarray, D_anchor_um2_s: float,
                 delta: float, title: str = "") -> Figure:
    """Measured D(k) (steps grouped by the true k) against the fitted law D_anchor/(k + δ) and
    the naive D_anchor/k."""
    fig, ax = new_figure(figsize=(5.4, 3.8))
    kk = np.linspace(1, max(k) + 0.2, 100)
    ax.plot(kk, D_anchor_um2_s / kk, color=INK2, lw=1.5, ls=(0, (6, 4)),
            label="D_anchor / k (naive)")
    ax.plot(kk, D_anchor_um2_s / (kk + delta), color=S1, lw=2,
            label=f"D_anchor / (k + δ), δ = {delta:.2f} (fitted, no truth)")
    ax.plot(k, D_um2_s, "o", color=S2, ms=7, mec="white", mew=1.2,
            label="measured from steps with the true k")
    ax.axhline(D_anchor_um2_s, color=AXIS, lw=1)
    ax.annotate(f"D_anchor = {D_anchor_um2_s:.3f} µm²/s", (max(k), D_anchor_um2_s), ha="right",
                textcoords="offset points", xytext=(0, 4), fontsize=7, color=INK2)
    ax.set_ylim(0, D_anchor_um2_s * 1.1)
    ax.set_xticks(k)
    ax.set_xlabel("bonds k")
    ax.set_ylabel("diffusion coefficient D(k) (µm²/s)")
    ax.legend(loc="upper right", fontsize=7.5, bbox_to_anchor=(1.0, 0.9))
    ax.text(0.98, 0.52, f"{int(np.sum(n_steps)):,} steps", transform=ax.transAxes, ha="right",
            fontsize=7, color=INK2)
    if title:
        ax.set_title(title, loc="left")
    return fig


@styled
def reliability(mean_p: np.ndarray, hit_rate: np.ndarray, positions: np.ndarray,
                title: str = "") -> Figure:
    """Reliability diagram of the bond posterior for one movie (labels: positions per bin)."""
    fig, ax = new_figure(figsize=(4.6, 3.9))
    _reliability_axis(ax, mean_p, hit_rate, positions, "this movie")
    if title:
        ax.set_title(title, loc="left")
    return fig


# Animation -------------------------------------------------------------------------------------
@styled
def animate_track(path: Path, movie: str = "9HV39E", track_id: int | None = None,
                  version: str = "v4", every: int = 2, fps: int = 15, dpi: int = 90) -> Path:
    """Animated F3 (GIF): the particle moves along its path, each position coloured by the
    decoded k, while the true and decoded bond counts are drawn against time. The decoded k uses
    the whole track (smoothing), so the progressive reveal is a display, not an online filter."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    tr = bondkin.load_tracks("examples_bonds", movie)
    m = tr.merge(_posterior("examples_bonds", movie, version), on=["track_id", "frame"])
    info = bondkin.load_movies("examples_bonds").set_index("movie_id").loc[movie]
    dt, n_sites = float(info["dt_s"]), int(info["max_multivalency"])
    tid = pick_track(m) if track_id is None else int(track_id)
    t = m[m.track_id == tid].sort_values("frame")
    ts = (t.frame - t.frame.iloc[0]).to_numpy() * dt
    x, y = t.x_um.to_numpy(), t.y_um.to_numpy()
    k_mode, k_true = t.k_mode.to_numpy(), t.bonds.to_numpy()
    fig = Figure(figsize=(8.4, 3.9))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], wspace=0.24, left=0.07, right=0.98,
                          bottom=0.2, top=0.84)
    a0, a1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    k_top = bond_scale_top(n_sites, k_mode.max())
    cmap = ListedColormap(bond_colors(k_top))
    norm = BoundaryNorm(np.arange(0.5, k_top + 1), k_top)
    a0.plot(x, y, color=AXIS, lw=0.6, zorder=1)
    sc = a0.scatter(x[:1], y[:1], c=k_mode[:1], cmap=cmap, norm=norm, s=14,
                    edgecolors=[BOND_RING], linewidths=0.3, zorder=2)
    head, = a0.plot(x[:1], y[:1], "o", ms=10, mfc="none", mec=INK, mew=1.6, zorder=3)
    a0.set_aspect("equal", adjustable="datalim")
    a0.set_xlabel("x (µm)")
    a0.set_ylabel("y (µm)")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=a0, fraction=0.05,
                      pad=0.03, ticks=np.arange(1, k_top + 1))
    cb.set_label("decoded bonds k", fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.5)
    a1.step(ts, k_true, where="post", color=GRID, lw=1.4)
    true_line, = a1.step(ts[:1], k_true[:1], where="post", color=INK, lw=1.6, label="true k")
    mode_pts, = a1.plot(ts[:1], k_mode[:1], ".", color=S2, ms=4, label="decoded k (from motion)")
    cursor = a1.axvline(0, color=INK2, lw=1)
    a1.set_xlim(ts[0] - 5, ts[-1] + 5)
    a1.set_ylim(0.6, max(k_true.max(), k_mode.max()) + 0.5)
    a1.set_yticks(range(1, int(max(k_true.max(), k_mode.max())) + 1))
    a1.set_xlabel("time since landing (s)")
    a1.set_ylabel("bonds k")
    a1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7.5, ncol=2)
    fig.suptitle("A phage on the membrane: every bond slows it down, so its motion counts them",
                 x=0.02, ha="left", fontweight="bold", fontsize=9.5, y=0.97)
    readout = fig.text(0.98, 0.9, "", ha="right", fontsize=8, color=INK)
    fig.text(0.02, 0.02, f"{movie}, track {tid} ({len(t)} positions, dt = {dt:g} s; truth known). "
             + CITE, fontsize=6.5, color=INK2)
    frames = [*range(1, len(t), every), len(t) - 1] + [len(t) - 1] * (fps * 2)

    def draw(i: int):
        sc.set_offsets(np.c_[x[:i + 1], y[:i + 1]])
        sc.set_array(k_mode[:i + 1])
        head.set_data(x[i:i + 1], y[i:i + 1])
        true_line.set_data(ts[:i + 1], k_true[:i + 1])
        mode_pts.set_data(ts[:i + 1], k_mode[:i + 1])
        cursor.set_xdata([ts[i], ts[i]])
        readout.set_text(f"t = {ts[i]:.0f} s    decoded k = {k_mode[i]}    true k = {k_true[i]}")
        return sc, head, true_line, mode_pts, cursor, readout

    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=frames, blit=False).save(path, writer=PillowWriter(fps=fps),
                                                             dpi=dpi)
    return path


FIGURES = {
    "F1_pipeline": pipeline, "F2_ladder": ladder, "F3_track": track,
    "F4_depletion_clocks": depletion_clocks, "F5_ceiling": ceiling, "F6_calibration": calibration,
    "F7_atlas": atlas, "F8_parameters": parameters, "F9_scores": scores,
    "F10_ablation": ablation, "F11_delta": delta_per_movie, "F12_events": events,
    "F13_n_selection": n_selection, "F14_depletion_by_class": depletion_by_class,
    "F15_cleaved_share": cleaved_share}
