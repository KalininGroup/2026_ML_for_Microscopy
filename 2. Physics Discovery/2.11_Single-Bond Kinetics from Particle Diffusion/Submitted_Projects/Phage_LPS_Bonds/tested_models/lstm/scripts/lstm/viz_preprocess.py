"""Animation: raw tracking next to the preprocessed tracking (challenge 2.11).

Left: raw positions with a tail of the last `tail` frames, coloured by the true
bonds (examples_bonds; grey without labels); steps that skip frames (gaps) are
dashed orange. Right: the same tracks coloured by the preprocessed estimate
k^ = to_k(z), where z = ln(D_loc / D_ini) (preprocess.py) is mapped to the
bonds scale with the per-k levels of the other labelled movies (LOOV), so the
movie on screen never calibrates itself. Bottom: the followed track over time,
true bonds against v1 (D_s of features.py, same LOOV mapping) and v2.

Usage (from the repo root):
    uv run python -m scripts.lstm.viz_preprocess --movie 8PXAOX
    uv run python -m scripts.lstm.viz_preprocess --movie 9HV39E --preview
    uv run python -m scripts.lstm.viz_preprocess --split data --movie DV6T6B --fmt mp4
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from .data import TrackLoader
from .preprocess import (
    BOND_MOVIES,
    HALF,
    INI_S,
    fit_levels,
    load_movie,
    load_v1,
    movie_meta,
    to_k,
)

FIGS = Path(__file__).resolve().parents[2] / "figures" / "2.11"

# Dark chart surface and inks (dataviz reference palette, dark mode).
SURFACE = "#191919"
INK = "#efefef"
INK2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
GAP = "#e76624"  # orange: a step that skips frames
V2_COLOR = "#338ced"  # blue: the preprocessed estimate in the time series
# One-hue ordinal ramp for k = 1..6, dark to light (adjacent dL >= 0.08, light
# end at 2.5:1 on the surface; checked with the dataviz palette validator).
RAMP = ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
CMAP = LinearSegmentedColormap.from_list("bonds", RAMP).with_extremes(bad=INK2)
NORM = Normalize(1, 6)


def calibrated(
    loader: TrackLoader, movie: str, split: str, feats: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """k^ of v2 (and of v1 for a bond example) with levels of other movies."""
    own = split == "examples_bonds" and movie in BOND_MOVIES
    cal = [m for m in BOND_MOVIES if m != movie] if own else BOND_MOVIES
    cal_feats = [load_movie(loader, m, "examples_bonds")[0] for m in cal]
    lev2 = fit_levels(
        np.concatenate([f["z"].to_numpy() for f in cal_feats]),
        np.concatenate([f["bonds"].to_numpy() for f in cal_feats]),
    )
    k2 = to_k(feats["z"].to_numpy(), lev2)
    k1 = None
    if own:
        v1 = {m: load_v1(loader, m) for m in [*cal, movie]}
        lev1 = fit_levels(
            np.concatenate([np.log(v1[m]["D_s"].to_numpy()) for m in cal]),
            np.concatenate([v1[m]["bonds"].to_numpy() for m in cal]),
        )
        d_s = feats.select("track_id", "frame").join(
            v1[movie].select("track_id", "frame", "D_s"),
            on=["track_id", "frame"],
            how="left",
            maintain_order="left",
        )["D_s"]
        k1 = to_k(np.log(d_s.to_numpy()), lev1)
    return k2, k1, cal


def pick_track(feats: pl.DataFrame, min_len: int = 150, max_len: int = 900) -> int:
    """A track worth following: many bond levels (if labelled) and some gaps."""
    labelled = "bonds" in feats.columns
    aggs = [pl.len().alias("n"), (pl.col("s") > 1).sum().alias("gaps")]
    if labelled:
        aggs += [
            pl.col("bonds").n_unique().alias("levels"),
            (pl.col("bonds").diff().abs() > 0).sum().alias("changes"),
        ]
    g = feats.group_by("track_id").agg(aggs)
    cand = g.filter(pl.col("n").is_between(min_len, max_len))
    if cand.is_empty():
        cand = g
    score = pl.col("gaps").clip(upper_bound=10) + pl.col("n") / 100
    if labelled:
        score = score + 10 * pl.col("levels") + pl.col("changes").clip(upper_bound=30)
    best = cand.with_columns(score.alias("score")).sort("score", descending=True)
    return int(best["track_id"][0])


def view_box(
    x: np.ndarray, y: np.ndarray, field: float, min_side: float, pad: float = 4.0
) -> tuple[float, float, float]:
    """Square window (x0, y0, side) around a track, kept inside the field."""
    side = max(np.ptp(x), np.ptp(y)) + 2 * pad
    side = min(max(side, min_side), field)
    x0 = float(np.clip((x.min() + x.max() - side) / 2, 0, field - side))
    y0 = float(np.clip((y.min() + y.max() - side) / 2, 0, field - side))
    return x0, y0, float(side)


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def tails(ax, color: str | None = None) -> LineCollection:
    """Empty tail segments: coloured by the bonds scale, or dashed in `color`."""
    if color is None:
        lc = LineCollection(
            [], cmap=CMAP, norm=NORM, linewidths=1.8, capstyle="round", zorder=2
        )
    else:
        lc = LineCollection(
            [], colors=color, linewidths=1.8, linestyles=(0, (3, 2)), zorder=3
        )
    ax.add_collection(lc)
    return lc


def heads(ax, ring: bool = False):
    """Empty scatter: particle heads on the bonds scale, or the followed ring."""
    if ring:
        return ax.scatter(
            np.empty(0),
            np.empty(0),
            s=170,
            facecolors="none",
            edgecolors=INK,
            linewidths=1.6,
            zorder=5,
        )
    return ax.scatter(
        np.empty(0),
        np.empty(0),
        c=np.empty(0),
        cmap=CMAP,
        norm=NORM,
        s=50,
        edgecolors=SURFACE,
        linewidths=1.0,
        zorder=4,
    )


def draw(
    lc: LineCollection,
    seg: np.ndarray,
    alpha: np.ndarray,
    values: np.ndarray | None = None,
) -> None:
    """Update a tail collection; alpha fades with the age of each segment."""
    lc.set_segments(list(seg))
    if values is not None:
        lc.set_array(values)
    lc.set_alpha(alpha.tolist() if len(seg) else None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Raw vs preprocessed tracking")
    ap.add_argument("--movie", default="8PXAOX")
    ap.add_argument("--split", default="examples_bonds")
    ap.add_argument("--track", type=int, default=None, help="track to follow")
    ap.add_argument("--tail", type=int, default=30, help="tail length (frames)")
    ap.add_argument("--max-frames", type=int, default=200, help="frames of output")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=72)
    ap.add_argument("--min-side", type=float, default=30.0, help="zoom side (um)")
    ap.add_argument("--full", action="store_true", help="show the whole field")
    ap.add_argument("--fmt", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--preview", action="store_true", help="one PNG frame only")
    args = ap.parse_args()
    plt.switch_backend("Agg")

    loader = TrackLoader()
    feats, st = load_movie(loader, args.movie, args.split)
    meta = movie_meta(loader.root, args.movie, args.split)
    cond = meta.get("condition_id") or "?"
    dt = st.dt
    labelled = "bonds" in feats.columns
    k2, k1, cal = calibrated(loader, args.movie, args.split, feats)

    tid_follow = args.track if args.track is not None else pick_track(feats)
    tr = feats.with_columns(pl.Series("k2", k2)).filter(
        pl.col("track_id") == tid_follow
    )
    if tr.is_empty():
        raise SystemExit(f"track {tid_follow} is not in {args.movie}")
    tr_fr = tr["frame"].to_numpy()
    f0 = max(int(tr_fr[0]) - 10, 0)
    f1 = min(int(tr_fr[-1]) + 10, int(meta["n_frames"]) - 1)
    stride = max(1, math.ceil((f1 - f0 + 1) / args.max_frames))
    frames = np.arange(f0, f1 + 1, stride)

    xy_max = max(feats["x_um"].to_numpy().max(), feats["y_um"].to_numpy().max())
    field = max(100.0, float(np.ceil(xy_max)))
    if args.full:
        x0, y0, side = 0.0, 0.0, field
    else:
        x0, y0, side = view_box(
            tr["x_um"].to_numpy(), tr["y_um"].to_numpy(), field, args.min_side
        )

    # Rows that can appear on screen (frame range and window, with a margin).
    m = 10.0
    sub = (
        feats.with_row_index("orig")
        .with_columns(pl.Series("k2", k2))
        .filter(
            pl.col("frame").is_between(f0 - args.tail, f1)
            & pl.col("x_um").is_between(x0 - m, x0 + side + m)
            & pl.col("y_um").is_between(y0 - m, y0 + side + m)
        )
    )
    orig = sub["orig"].to_numpy().astype(np.int64)
    fr = sub["frame"].to_numpy().astype(np.int64)
    tid = sub["track_id"].to_numpy()
    x = sub["x_um"].to_numpy()
    y = sub["y_um"].to_numpy()
    s = sub["s"].to_numpy()
    v_left = (
        sub["bonds"].to_numpy().astype(np.float64)
        if labelled
        else np.full(len(sub), np.nan)
    )
    v_right = sub["k2"].to_numpy()

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12, 9.6), facecolor=SURFACE)
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[5, 0.14, 2.3],
        hspace=0.42,
        wspace=0.1,
        left=0.06,
        right=0.98,
        top=0.89,
        bottom=0.08,
    )
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, :].subgridspec(1, 3, width_ratios=[1, 2, 1])[0, 1])
    axT = fig.add_subplot(gs[2, :])
    for ax in (axL, axR, axT):
        style(ax)

    left_title = "color = enlaces reales" if labelled else "sin etiquetas"
    axL.set_title(
        f"Crudo: posiciones con estela de {args.tail} frames\n{left_title}",
        color=INK,
        fontsize=10,
    )
    axR.set_title(
        "Pre-procesado: color = k̂ desde z = ln(D_loc / D_ini)\n"
        "huecos por tiempo real, bordes sin sesgo, escala por película",
        color=INK,
        fontsize=10,
    )
    for ax in (axL, axR):
        ax.set_xlim(x0, x0 + side)
        ax.set_ylim(y0, y0 + side)
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)", fontsize=9)
        # The whole followed path, faint, to orient the eye.
        ax.plot(tr["x_um"], tr["y_um"], color=INK2, lw=0.8, alpha=0.3, zorder=1)
    axL.set_ylabel("y (µm)", fontsize=9)
    axR.tick_params(labelleft=False)

    # Tails coloured through the colormap (set_array) with a per-segment alpha.
    lc_left = tails(axL)
    lc_gap = tails(axL, color=GAP)
    lc_right = tails(axR)
    heads_left, heads_right = heads(axL), heads(axR)
    ring_left, ring_right = heads(axL, ring=True), heads(axR, ring=True)
    axL.legend(
        handles=[
            Line2D([], [], color=GAP, ls=(0, (3, 2)), lw=1.8, label="paso con hueco"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="none",
                mec=INK,
                ms=10,
                mew=1.6,
                label=f"traza seguida ({tid_follow})",
            ),
        ],
        loc="upper left",
        fontsize=8,
        facecolor=SURFACE,
        edgecolor=AXIS,
        labelcolor=INK2,
        framealpha=0.85,
    )

    cb = fig.colorbar(
        ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal"
    )
    cb.set_ticks(range(1, 7))
    cb.outline.set_edgecolor(AXIS)
    cax.tick_params(colors=INK2, labelsize=8)
    cb.set_label(
        "enlaces k   (izquierda: reales, derecha: k̂ estimado)", color=INK2, fontsize=9
    )

    # Time series of the followed track (one axis: bonds).
    t = tr["t_s"].to_numpy()
    handles = []
    if labelled:
        (h,) = axT.plot(
            t,
            tr["bonds"],
            drawstyle="steps-post",
            color=INK,
            lw=1.8,
            label="enlaces reales",
        )
        handles.append(h)
    if k1 is not None:
        k1_tr = k1[(feats["track_id"] == tid_follow).to_numpy()]
        (h,) = axT.plot(
            t,
            k1_tr,
            color=INK2,
            lw=1.4,
            ls=(0, (4, 3)),
            label="v1: D_s (features.py)",
        )
        handles.append(h)
    (h,) = axT.plot(t, tr["k2"], color=V2_COLOR, lw=1.8, label="v2: pre-procesado")
    handles.append(h)
    t_gap = t[tr["s"].to_numpy() > 1]
    axT.vlines(t_gap, 0.55, 0.85, color=GAP, lw=1.4)
    handles.append(Line2D([], [], color=GAP, lw=1.4, label="hueco"))
    cursor = axT.axvline(frames[0] * dt, color=INK2, lw=1.0)
    axT.set_xlim(f0 * dt, f1 * dt)
    axT.set_ylim(0.5, 6.5)
    axT.set_yticks(range(1, 7))
    axT.grid(axis="y", color=GRID, lw=0.6)
    axT.spines[["top", "right"]].set_visible(False)
    axT.set_xlabel("t (s)", fontsize=9)
    axT.set_ylabel("enlaces k", fontsize=9)
    axT.set_title(
        f"Traza {tid_follow}: enlaces a lo largo del tiempo",
        color=INK,
        fontsize=10,
        loc="left",
    )
    # Legend in the title row, so it never covers the data.
    axT.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=len(handles),
        fontsize=8,
        frameon=False,
        labelcolor=INK2,
        borderaxespad=0.2,
    )

    sup = fig.suptitle("", color=INK, fontsize=12)
    fig.text(
        0.06,
        0.015,
        f"D_ini = {st.D_ini:.3f} µm²/s (primeros {INI_S:g} s de cada traza)    "
        f"huecos: {st.gap_share:.1%} de los pasos    ventana: {2 * HALF} pasos    "
        f"k̂ calibrado con {', '.join(cal)} (nunca con la película mostrada)",
        color=INK2,
        fontsize=8,
    )

    def update(n: int) -> None:
        f = int(frames[n])
        idx = np.flatnonzero((fr >= f - args.tail) & (fr <= f))
        j0, j1 = idx[:-1], idx[1:]
        keep = (orig[j1] - orig[j0] == 1) & (tid[j0] == tid[j1])
        j0, j1 = j0[keep], j1[keep]
        seg = np.stack([np.c_[x[j0], y[j0]], np.c_[x[j1], y[j1]]], axis=1)
        alpha = 0.2 + 0.8 * (1 - (f - fr[j1]) / args.tail)
        gap = s[j0] > 1
        draw(lc_left, seg[~gap], alpha[~gap], v_left[j1][~gap])
        draw(lc_gap, seg[gap], alpha[gap])
        draw(lc_right, seg, alpha, v_right[j1])

        h = idx[fr[idx] == f]
        xy = np.c_[x[h], y[h]]
        heads_left.set_offsets(xy)
        heads_left.set_array(v_left[h])
        heads_right.set_offsets(xy)
        heads_right.set_array(v_right[h])
        mine = xy[tid[h] == tid_follow]
        ring_left.set_offsets(mine)
        ring_right.set_offsets(mine)
        cursor.set_xdata([f * dt, f * dt])
        sup.set_text(f"{args.movie} ({cond}, dt = {dt:g} s)      t = {f * dt:.0f} s")

    FIGS.mkdir(parents=True, exist_ok=True)
    stem = FIGS / f"preproc_{args.movie}"
    if args.preview:
        update(len(frames) // 2)
        out = stem.with_name(stem.name + "_preview.png")
        fig.savefig(out, dpi=100)
    else:
        anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
        out = stem.with_suffix(f".{args.fmt}")
        writer = (
            PillowWriter(fps=args.fps)
            if args.fmt == "gif"
            else FFMpegWriter(fps=args.fps, bitrate=2400)
        )
        anim.save(out, writer=writer, dpi=args.dpi)
    plt.close(fig)

    print(
        f"{args.movie}: track {tid_follow}, frames {f0}-{f1} every {stride} "
        f"({len(frames)} frames) -> {out}"
    )
    if labelled:
        truth = feats["bonds"].to_numpy()
        for name, kk in (("v1", k1), ("v2", k2)):
            if kk is not None:
                pred = np.rint(np.nan_to_num(kk, nan=1.0))
                print(f"  {name}: exact {np.mean(pred == truth):.3f} (whole movie)")


if __name__ == "__main__":
    main()
