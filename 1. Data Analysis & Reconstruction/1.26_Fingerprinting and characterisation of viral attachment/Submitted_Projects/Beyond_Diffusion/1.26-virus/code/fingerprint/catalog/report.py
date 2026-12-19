"""Task 7 - automatic visualisation and reporting.

The primary deliverable is a directly readable report: the catalogue is
already chosen when the reader opens it, and every figure shows all biological
conditions at once rather than one pairwise contrast at a time.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from .config import PHYSICAL, STATE_OCC, TEMPORAL

plt.rcParams.update({"figure.dpi": 130, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})

CONDITION_ORDER = ["Wuhan", "Omicron", "NL63_active", "NL63_inactive",
                   "Calu-3", "LLC"]
COND_COLOR = {"Wuhan": "#1f6f8b", "Omicron": "#b5651d",
              "NL63_active": "#4a7c3f", "NL63_inactive": "#8c6ea8",
              "Calu-3": "#1f6f8b", "LLC": "#b5651d"}


def _order(cols):
    known = [c for c in CONDITION_ORDER if c in cols]
    return known + [c for c in cols if c not in known]


def _annot(ax, V, fmt="{:.1f}"):
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        fontsize=6.5,
                        color="white" if abs(v) > np.nanmax(np.abs(V)) * .6
                        else "black")


#: derived summary columns that also begin with `prevalence_` and must never
#: be mistaken for a biological condition
NOT_A_CONDITION = {"population", "range_pp", "max", "min", "range",
                   "sd_across_conditions", "mean_across_conditions",
                   "population_unconditional"}


def condition_columns(cat: pd.DataFrame, value_prefix="prevalence_") -> list:
    return [c for c in cat.columns if c.startswith(value_prefix)
            and c[len(value_prefix):] not in NOT_A_CONDITION]


def master_heatmap(cat: pd.DataFrame, prefix: str, out: Path, title: str,
                   value_prefix: str = "prevalence_") -> Path | None:
    """Phenotype families (rows) x all biological conditions (columns)."""
    cols = condition_columns(cat, value_prefix)
    if not cols or cat.empty:
        return None
    names = [c[len(value_prefix):] for c in cols]
    keep = _order(names)
    cols = [f"{value_prefix}{n}" for n in keep]
    V = cat[cols].to_numpy(float) * 100
    rows = [f"{r.phenotype_family_id}  {r.descriptive_motion_label[:58]}"
            for r in cat.itertuples(index=False)]
    h = max(2.6, 0.30 * len(rows) + 1.6)
    # Absolute prevalence on the left; the same matrix rescaled within each
    # row on the right, because one very common phenotype would otherwise
    # flatten the colour scale and hide the pattern of every rare one.
    with np.errstate(invalid="ignore", divide="ignore"):
        rmax = np.nanmax(V, axis=1, keepdims=True)
        Vr = np.where(rmax > 0, V / rmax, np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(2.0 * len(keep) + 9.0, h),
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, (D, lab, fmt, cmap) in zip(axes, [
            (V, "prevalence (%), equal-well weighted", "{:.1f}", "viridis"),
            (Vr, "prevalence relative to the row maximum", "{:.2f}", "magma")]):
        im = ax.imshow(D, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(keep)))
        ax.set_xticklabels(keep, rotation=20, ha="right")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows if ax is axes[0] else [], fontsize=7)
        _annot(ax, D, fmt)
        fig.colorbar(im, ax=ax, label=lab, fraction=.035, pad=.012)
        ax.grid(False)
    axes[0].set_title(title, fontsize=9, loc="left")
    axes[1].set_title("same matrix, each family rescaled to its own maximum",
                      fontsize=8.5, loc="left")
    fig.tight_layout()
    p = out / f"{prefix}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def profile_heatmap(cat: pd.DataFrame, descriptors: list, prefix: str,
                    out: Path, title: str) -> Path | None:
    cols = [f"{d}__median" for d in descriptors if f"{d}__median" in cat.columns]
    if not cols or cat.empty:
        return None
    V = cat[cols].to_numpy(float)
    mu = np.nanmean(V, axis=0)
    sd = np.nanstd(V, axis=0)
    Z = np.divide(V - mu, np.where(sd > 0, sd, 1))
    rows = [f"{r.phenotype_family_id}  {r.descriptive_motion_label[:58]}"
            for r in cat.itertuples(index=False)]
    h = max(2.6, 0.30 * len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=(0.52 * len(cols) + 6.2, h))
    lim = np.nanmax(np.abs(Z)) or 1.0
    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r",
                   norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("__median", "") for c in cols],
                       rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7)
    ax.set_title(title + "  (z-scored across phenotype families)",
                 fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, label="z-score", fraction=.02, pad=.01)
    ax.grid(False)
    fig.tight_layout()
    p = out / f"{prefix}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def well_prevalence_panels(cat: pd.DataFrame, well: pd.DataFrame,
                           population: str, out: Path,
                           prefix: str = "well_prevalence") -> Path | None:
    """One panel per phenotype family: every well as a point, by condition."""
    if cat.empty or well.empty:
        return None
    w = well[well.population == population].copy()
    w["cluster"] = w.cluster.astype(str)
    key = ["family", "model_id", "analysis", "cluster"]
    sub = w.merge(cat[key + ["phenotype_family_id",
                             "descriptive_motion_label"]], on=key, how="inner")
    if sub.empty:
        return None
    ids = list(dict.fromkeys(cat.phenotype_family_id))
    ids = [i for i in ids if i in set(sub.phenotype_family_id)]
    ncol = 4
    nrow = int(np.ceil(len(ids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.5 * nrow),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for n, pid in enumerate(ids):
        ax = axes[n // ncol][n % ncol]
        ax.axis("on")
        g = sub[sub.phenotype_family_id == pid]
        groups = _order(sorted(g.group.unique()))
        for i, grp in enumerate(groups):
            v = g.loc[g.group == grp, "p_conditional"].dropna() * 100
            if v.empty:
                continue
            x = np.full(len(v), i) + np.linspace(-.12, .12, len(v))
            ax.scatter(x, v, s=22, color=COND_COLOR.get(grp, "#666"),
                       edgecolor="white", linewidth=.5, zorder=3)
            ax.hlines(v.mean(), i - .25, i + .25, color="#333", lw=1.4, zorder=4)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g_[:12] for g_ in groups], rotation=25,
                           ha="right", fontsize=6.5)
        lab = g.descriptive_motion_label.iloc[0]
        ax.set_title(f"{pid}  {lab[:34]}", fontsize=7, loc="left")
        ax.set_ylabel("prevalence (%)", fontsize=7)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Individual well prevalence of each representative phenotype "
                 f"({population}); the bar is the equal-well mean", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, .975])
    p = out / f"{prefix}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def technical_summary(cat: pd.DataFrame, out: Path) -> Path | None:
    if cat.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    d = cat
    ax = axes[0]
    ax.scatter(d.get("duration_s__median", pd.Series(dtype=float)),
               d.get("gap_fraction__median", pd.Series(dtype=float)),
               s=36, c=np.where(d.technical_quality_flag.fillna(False),
                                "#c0392b", "#1f6f8b"),
               edgecolor="white", linewidth=.6)
    ax.set_xscale("log")
    ax.set_xlabel("median trajectory duration (s)")
    ax.set_ylabel("median gap fraction")
    ax.set_title("technical quality of each family\n(red = flagged)",
                 fontsize=8, loc="left")

    ax = axes[1]
    ax.scatter(d.n_movies_present_total, d.n_trajectories, s=36,
               c="#1f6f8b", edgecolor="white", linewidth=.6)
    ax.set_yscale("log")
    ax.set_xlabel("movies in which the phenotype occurs")
    ax.set_ylabel("trajectories (log)")
    ax.set_title("observational support", fontsize=8, loc="left")

    ax = axes[2]
    v = d.prevalence_range_pp
    u = d.get("range_over_within_well_sd", pd.Series(np.nan, index=d.index))
    ax.scatter(v, u, s=36, c="#4a7c3f", edgecolor="white", linewidth=.6)
    ax.axhline(1, color="#888", ls="--", lw=1)
    ax.set_xlabel("prevalence range across conditions (pp)")
    ax.set_ylabel("range / within-condition well SD")
    ax.set_title("differentiation vs replicate variability\n"
                 "(below the dashed line: within well-to-well noise)",
                 fontsize=8, loc="left")
    for a in axes:
        a.grid(alpha=.25)
    fig.tight_layout()
    p = out / "technical_quality_summary.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------------------- trajectory gallery
def representative_members(labels: pd.Series, feats: pd.DataFrame,
                           cluster: str, cols: list, n: int = 4) -> list:
    """Members spanning the distance-to-centroid distribution, not only the
    most central one, so the gallery shows typical variety."""
    idx = labels.index[labels.astype(str) == str(cluster)]
    idx = idx.intersection(feats.index)
    if len(idx) == 0:
        return []
    V = feats.reindex(idx)[cols].to_numpy(float)
    ok = np.isfinite(V).all(axis=1)
    if ok.sum() < n:
        return list(idx[:n])
    V, ids = V[ok], idx[ok]
    mu, sd = V.mean(0), np.where(V.std(0) > 0, V.std(0), 1)
    Z = (V - mu) / sd
    d = np.linalg.norm(Z - Z.mean(0), axis=1)
    q = np.quantile(d, np.linspace(0.1, 0.75, n))
    picks = [int(np.argmin(np.abs(d - t))) for t in q]
    seen, out = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p)
            out.append(ids[p])
    return out


def trajectory_gallery(cat: pd.DataFrame, picks: dict, spots_dir: Path,
                       segments: pd.DataFrame, out: Path) -> Path | None:
    """x-y paths of representative members, coloured by DC-MSS state."""
    STATE_C = {"immobile": "#6b6b6b", "confined": "#1f6f8b",
               "free": "#4a7c3f", "directed": "#b5651d"}
    rows = [(pid, tid) for pid in cat.phenotype_family_id
            for tid in picks.get(pid, [])]
    if not rows:
        return None
    ncol = 6
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.0 * nrow),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    seg = segments.set_index("track_id") if len(segments) else None
    cache = {}
    for n, (pid, tid) in enumerate(rows):
        ax = axes[n // ncol][n % ncol]
        mid = "_".join(str(tid).split("_")[:-1])
        if mid not in cache:
            p = spots_dir / f"{mid}.parquet"
            cache[mid] = (pd.read_parquet(p, columns=["track_id", "x", "y"])
                          if p.exists() else None)
        S = cache[mid]
        if S is None:
            continue
        t = S[S.track_id == tid]
        if t.empty:
            continue
        ax.axis("on")
        x = t.x.to_numpy() - t.x.to_numpy()[0]
        y = t.y.to_numpy() - t.y.to_numpy()[0]
        drawn = False
        if seg is not None and tid in seg.index:
            sg = seg.loc[[tid]]
            for r in sg.itertuples(index=False):
                a, b = int(r.start_idx) - 1, int(r.end_idx)
                a, b = max(a, 0), min(b, len(x))
                if b - a >= 2:
                    ax.plot(x[a:b], y[a:b], lw=1.1,
                            color=STATE_C.get(str(r.class_final), "#999"))
                    drawn = True
        if not drawn:
            ax.plot(x, y, lw=1.1, color="#999")
        ax.scatter([0], [0], s=10, color="black", zorder=4)
        ax.set_aspect("equal")
        ax.set_title(f"{pid}", fontsize=6.5, loc="left")
        ax.tick_params(labelsize=5.5)
        ax.set_xlabel("x (um)", fontsize=5.5)
        ax.set_ylabel("y (um)", fontsize=5.5)
        ax.grid(alpha=.2)
    handles = [plt.Line2D([], [], color=c, lw=2, label=s)
               for s, c in STATE_C.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8)
    fig.suptitle("Representative trajectories, coloured by DC-MSS motion "
                 "state; each path starts at the origin", fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .97])
    p = out / "representative_trajectory_gallery.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
