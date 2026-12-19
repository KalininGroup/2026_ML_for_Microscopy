"""Figures for the day-effect investigation.

Deliberately plain: every panel shows the movie as the visible unit so that
within-day spread can be judged against the between-day difference by eye.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DAY_COLORS, WELL_COLORS, WELLS

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140,
                     "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def movie_strip(df, value, path, title, ylabel=None, logy=False,
                well_col="well_id", movie_col="movie_id", hue=None):
    """One point per movie, grouped by well, wells ordered D1 then D2."""
    fig, ax = plt.subplots(figsize=(9, 4.0))
    wells = [w for w in WELLS if w in set(df[well_col])]
    rng = np.random.default_rng(0)
    for i, w in enumerate(wells):
        sub = df[df[well_col] == w]
        y = pd.to_numeric(sub[value], errors="coerce").to_numpy(float)
        x = np.full(y.shape, i, float) + rng.uniform(-0.17, 0.17, y.size)
        if hue is not None and hue in sub.columns:
            for key, g in sub.groupby(hue):
                m = sub[hue].to_numpy() == key
                ax.scatter(x[m], y[m], s=34, alpha=.85, label=str(key),
                           edgecolor="white", linewidth=.6, zorder=3)
        else:
            ax.scatter(x, y, s=34, alpha=.85, color=WELL_COLORS.get(w, "#555"),
                       edgecolor="white", linewidth=.6, zorder=3)
        if np.isfinite(y).any():
            ax.hlines(np.nanmedian(y), i - 0.3, i + 0.3, color="black",
                      linewidth=1.8, zorder=4)
    ax.set_xticks(range(len(wells)))
    ax.set_xticklabels([w.replace("Calu3_", "") for w in wells])
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel or value)
    ax.set_title(title, fontsize=10)
    if hue is not None and hue in df.columns:
        h, l = ax.get_legend_handles_labels()
        seen = dict(zip(l, h))
        ax.legend(seen.values(), seen.keys(), fontsize=7, frameon=False)
    ax.axvline(len(wells) / 2 - 0.5, color="#999", linestyle=":", linewidth=1)
    return _save(fig, path)


def ecdf_by_day(df, value, path, title, xlabel=None, logx=False,
                day_col="day", clip_q=0.995):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    v_all = pd.to_numeric(df[value], errors="coerce")
    hi = np.nanquantile(v_all, clip_q) if np.isfinite(v_all).any() else np.nan
    for d, sub in df.groupby(day_col):
        v = pd.to_numeric(sub[value], errors="coerce").to_numpy(float)
        v = np.sort(v[np.isfinite(v)])
        if v.size == 0:
            continue
        ax.plot(v, np.arange(1, v.size + 1) / v.size, label=f"{d} (n={v.size:,})",
                color=DAY_COLORS.get(d, None), linewidth=1.8)
    if np.isfinite(hi):
        ax.set_xlim(right=hi)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or value)
    ax.set_ylabel("cumulative fraction")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def ecdf_by_group(df, value, group, path, title, xlabel=None, logx=False,
                  colors=None, clip_q=0.995):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    hi = np.nanquantile(pd.to_numeric(df[value], errors="coerce"), clip_q)
    for g, sub in df.groupby(group):
        v = pd.to_numeric(sub[value], errors="coerce").to_numpy(float)
        v = np.sort(v[np.isfinite(v)])
        if v.size == 0:
            continue
        ax.plot(v, np.arange(1, v.size + 1) / v.size,
                label=f"{g} (n={v.size:,})", linewidth=1.7,
                color=(colors or {}).get(g))
    if np.isfinite(hi):
        ax.set_xlim(right=hi)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or value)
    ax.set_ylabel("cumulative fraction")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def stacked_states(P, path, title, order=None):
    """Stacked composition bars; P has one row per group, columns summing to 1."""
    cols = list(order or P.columns)
    cols = [c for c in cols if c in P.columns]
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(P) + 2.5), 4.0))
    bottom = np.zeros(len(P))
    cmap = plt.get_cmap("viridis", max(len(cols), 2))
    for i, c in enumerate(cols):
        v = P[c].to_numpy(float)
        ax.bar(range(len(P)), v, bottom=bottom, label=str(c), color=cmap(i),
               edgecolor="white", linewidth=.4)
        bottom += v
    ax.set_xticks(range(len(P)))
    ax.set_xticklabels([str(i).replace("Calu3_", "") for i in P.index],
                       rotation=90, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=min(len(cols), 4),
              loc="upper center", bbox_to_anchor=(0.5, -0.28))
    return _save(fig, path)


def scatter_movies(df, x, y, path, title, xlabel=None, ylabel=None,
                   logx=False, logy=False, annotate=False, hue="day"):
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for g, sub in df.groupby(hue):
        ax.scatter(pd.to_numeric(sub[x], errors="coerce"),
                   pd.to_numeric(sub[y], errors="coerce"),
                   s=46, alpha=.85, label=str(g),
                   color=DAY_COLORS.get(g), edgecolor="white", linewidth=.6)
    if annotate:
        for _, r in df.iterrows():
            ax.annotate(str(r.movie_id).replace("Calu3_", ""),
                        (r[x], r[y]), fontsize=5.5, alpha=.75,
                        xytext=(2, 2), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def heatmap(M, path, title, cmap="magma", fmt="{:.3f}", vmin=None, vmax=None):
    A = M.to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(5, .55 * A.shape[1] + 3),
                                    max(3.2, .42 * A.shape[0] + 2)))
    im = ax.imshow(A, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(A.shape[1]))
    ax.set_xticklabels([str(c) for c in M.columns], rotation=45,
                       ha="right", fontsize=7)
    ax.set_yticks(range(A.shape[0]))
    ax.set_yticklabels([str(i).replace("Calu3_", "") for i in M.index], fontsize=7)
    fin = A[np.isfinite(A)]
    mid = (fin.min() + fin.max()) / 2 if fin.size else 0
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center",
                        fontsize=6, color="white" if A[i, j] < mid else "black")
    fig.colorbar(im, ax=ax, shrink=.85)
    ax.set_title(title, fontsize=10)
    return _save(fig, path)


def density_map(x, y, path, title, bins=90, extent=None):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    h = ax.hist2d(x, y, bins=bins, cmap="magma",
                  range=extent if extent else None)
    fig.colorbar(h[3], ax=ax, shrink=.85, label="detections")
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(title, fontsize=9)
    return _save(fig, path)


def grid_density(frames, path, title, ncol=5, bins=70, extent=None):
    """Small-multiple detection-density maps, one panel per movie."""
    n = len(frames)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.35 * nrow),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, (x, y)) in zip(axes.ravel(), frames.items()):
        ax.axis("on")
        ax.hist2d(x, y, bins=bins, cmap="magma",
                  range=extent if extent else None)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(str(name).replace("Calu3_", ""), fontsize=6.5)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


def bar_compare(df, index, columns, values, path, title, ylabel=None):
    Pv = df.pivot_table(index=index, columns=columns, values=values,
                        aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(6, .8 * len(Pv) + 2.5), 4.0))
    Pv.plot(kind="bar", ax=ax, width=.78, edgecolor="white", linewidth=.5,
            color=[DAY_COLORS.get(c) for c in Pv.columns]
            if set(Pv.columns) <= set(DAY_COLORS) else None)
    ax.set_ylabel(ylabel or values)
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    return _save(fig, path)
