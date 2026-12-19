"""Standard progressive figures, with consistent ordering across models.

Cluster labels are arbitrary and are NOT comparable between models; figures
therefore always identify the model in the title and never imply that cluster 0
of one model corresponds to cluster 0 of another.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .bio import NOISE

#: canonical display order
CONDITION_ORDER = [
    "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
    "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na",
    "Calu-3 | NL63 | NL63 | active",
    "Calu-3 | NL63 | NL63 | inactive",
    "LLC | SARS-CoV-2 | Wuhan (ancestral) | na",
    "LLC | NL63 | NL63 | active",
    "LLC | NL63 | NL63 | inactive",
]
SHORT = {
    "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na": "Calu3 Wuhan",
    "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na": "Calu3 Omicron",
    "Calu-3 | NL63 | NL63 | active": "Calu3 NL63 act",
    "Calu-3 | NL63 | NL63 | inactive": "Calu3 NL63 inact",
    "LLC | SARS-CoV-2 | Wuhan (ancestral) | na": "LLC Wuhan",
    "LLC | NL63 | NL63 | active": "LLC NL63 act",
    "LLC | NL63 | NL63 | inactive": "LLC NL63 inact",
}
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B",
           "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#1F77B4", "#AEC7E8",
           "#FFBB78", "#98DF8A", "#FF9896", "#C5B0D5", "#C49C94", "#F7B6D2",
           "#C7C7C7", "#DBDB8D", "#9EDAE5", "#393B79", "#637939", "#8C6D31",
           "#843C39"]
NOISE_COLOR = "#D9D9D9"


def cluster_order(cols):
    """Numeric clusters ascending, ``noise`` last.

    The same figures are reused for the DC-MSS baseline partitions, whose
    categories are names (``confined``, ``confined->confined``, ``C``) rather
    than integers, so a non-numeric category is ordered alphabetically after
    the numeric ones instead of raising.
    """
    rest = [c for c in cols if c != NOISE]
    def key(x):
        try:
            return (0, int(x), "")
        except (TypeError, ValueError):
            return (1, 0, str(x))
    return sorted(rest, key=key) + ([NOISE] if NOISE in cols else [])


def colors_for(cols):
    out = []
    i = 0
    for c in cols:
        if c == NOISE:
            out.append(NOISE_COLOR)
        else:
            out.append(PALETTE[i % len(PALETTE)])
            i += 1
    return out


def order_conditions(values):
    known = [c for c in CONDITION_ORDER if c in set(values)]
    rest = sorted(set(values) - set(known))
    return known + rest


def order_wells(design: pd.DataFrame, wells):
    d = design.reindex(wells)
    key = d.assign(w=[str(x) for x in d.index]).sort_values(
        ["cell_line", "replicate", "w"])
    return list(key.index)


def _stacked(ax, M, title, xlabel, rotate=90, fontsize=7):
    cols = cluster_order(list(M.columns))
    M = M[cols]
    cols_c = colors_for(cols)
    bottom = np.zeros(len(M))
    x = np.arange(len(M))
    for c, col in zip(cols, cols_c):
        v = M[c].fillna(0).to_numpy()
        ax.bar(x, v, bottom=bottom, color=col, width=.85,
               label=str(c), edgecolor="white", linewidth=.3)
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels(M.index, rotation=rotate, fontsize=fontsize, ha="right" if rotate else "center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("cluster proportion")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6, ncol=min(len(cols), 8), loc="upper center",
              bbox_to_anchor=(.5, -.35), frameon=False)


def metrics_vs_k(M: pd.DataFrame, rep: str, algo: str, path):
    """Mathematical metrics against k for one representation and algorithm."""
    M = M.sort_values("k")
    panels = [("silhouette", "sampled silhouette"),
              ("calinski_harabasz", "Calinski-Harabasz"),
              ("davies_bouldin", "Davies-Bouldin (lower better)"),
              ("bic", "BIC"), ("min_cluster_prevalence", "min cluster prevalence"),
              ("n_clusters", "effective clusters")]
    panels = [(c, t) for c, t in panels if c in M and M[c].notna().any()]
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.1 * nrow), squeeze=False)
    for ax, (c, t) in zip(axes.ravel(), panels):
        ax.plot(M["k"], M[c], "o-", color="#4C78A8")
        ax.set_xlabel("k" if algo != "hdbscan" else "configuration")
        ax.set_title(t, fontsize=9)
        ax.grid(alpha=.3)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{rep} - {algo} - metrics (n={int(M.n_points.iloc[0]):,})", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cluster_sizes(labels: pd.Series, title: str, path):
    s = labels.astype(object).where(labels != -1, NOISE).astype(str).value_counts()
    cols = cluster_order(list(s.index))
    s = s[cols]
    fig, ax = plt.subplots(figsize=(max(4, .55 * len(s)), 3.2))
    ax.bar(range(len(s)), s.to_numpy(), color=colors_for(cols))
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(cols, fontsize=7, rotation=0)
    ax.set_ylabel("trajectories")
    ax.set_xlabel("cluster")
    ax.set_title(title, fontsize=9)
    for i, v in enumerate(s.to_numpy()):
        ax.text(i, v, f"{100*v/s.sum():.1f}%", ha="center", va="bottom", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def prevalence_by_well(W: pd.DataFrame, design: pd.DataFrame, title: str, path):
    order = order_wells(design, list(W.index))
    M = W.reindex(order)
    labels = [f"{i}" for i in M.index]
    fig, ax = plt.subplots(figsize=(max(7, .42 * len(M)), 4.6))
    M.index = labels
    _stacked(ax, M, title, "well (grouped by cell line and session)")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def prevalence_by_condition(C: pd.DataFrame, title: str, path):
    order = order_conditions(list(C.index))
    M = C.reindex(order)
    M.index = [SHORT.get(i, i) for i in M.index]
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(M)), 4.6))
    _stacked(ax, M, title, "biological condition", rotate=30, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def d1_vs_d2(W: pd.DataFrame, design: pd.DataFrame, title: str, path):
    """Calu-3 D1 against D2, per condition, equal-well-weighted."""
    d = design.reindex(W.index)
    calu = d[d.cell_line.astype(str).str.startswith("Calu")]
    conds = sorted(calu.condition.unique()) if "condition" in calu else []
    if not conds:
        return
    cols = cluster_order(list(W.columns))
    fig, axes = plt.subplots(1, len(conds), figsize=(3.1 * len(conds), 4.0),
                             squeeze=False, sharey=True)
    for ax, cond in zip(axes[0], conds):
        g = calu[calu.condition == cond]
        vals, errs, labs = [], [], []
        for rep in ["D1", "D2"]:
            w = g[g.replicate == rep].index
            if not len(w):
                continue
            sub = W.loc[w, cols]
            vals.append(sub.mean(axis=0).to_numpy())
            errs.append(sub.std(axis=0, ddof=1).fillna(0).to_numpy()
                        if len(w) > 1 else np.zeros(len(cols)))
            labs.append(f"{rep} (n={len(w)} wells)")
        x = np.arange(len(cols))
        width = .38
        for i, (v, e, lb) in enumerate(zip(vals, errs, labs)):
            ax.bar(x + (i - .5) * width, v, width, yerr=e, capsize=2,
                   label=lb, color=["#4C78A8", "#F58518"][i],
                   error_kw=dict(lw=.8))
        ax.set_xticks(x)
        ax.set_xticklabels(cols, fontsize=7)
        ax.set_title(str(cond)[:34], fontsize=8)
        ax.set_xlabel("cluster")
        ax.legend(fontsize=6, frameon=False)
    axes[0][0].set_ylabel("mean prevalence (equal well weight)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def distance_summary(Pw: pd.DataFrame, title: str, path):
    order = ["A_within_condition_within_session",
             "B_within_condition_between_session",
             "C_between_condition_within_session",
             "D_between_condition_between_session"]
    groups = [Pw.loc[Pw.comparison == o, "distance"].dropna().to_numpy() for o in order]
    keep = [(o, g) for o, g in zip(order, groups) if len(g)]
    if not keep:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.boxplot([g for _o, g in keep], labels=[o[0] for o, _g in keep],
               showmeans=True, widths=.6)
    for i, (_o, g) in enumerate(keep, 1):
        ax.scatter(np.random.default_rng(0).normal(i, .05, len(g)), g,
                   s=7, alpha=.45, color="#4C78A8")
    ax.set_ylabel("Jensen-Shannon distance between well prevalence vectors")
    ax.set_ylim(0, None)
    ax.set_title(title, fontsize=9)
    ax.text(.01, -.22, "A within cond/within session   B within cond/between session"
                       "   C between cond/within session   D between cond/between session",
            transform=ax.transAxes, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def prevalence_heatmap(M: pd.DataFrame, title: str, path, ylabel="condition"):
    cols = cluster_order(list(M.columns))
    M = M[cols]
    fig, ax = plt.subplots(figsize=(max(5, .62 * len(cols)), max(3, .36 * len(M))))
    im = ax.imshow(M.to_numpy(float), cmap="viridis", aspect="auto", vmin=0)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7)
    ax.set_yticks(range(len(M))); ax.set_yticklabels(
        [SHORT.get(i, str(i))[:30] for i in M.index], fontsize=7)
    ax.set_xlabel("cluster"); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if v < M.to_numpy(float).max() * .6 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="prevalence")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def state_composition(labels: pd.Series, meta: pd.DataFrame, X: pd.DataFrame,
                      title: str, path):
    """Cluster-by-state-composition heatmap (mean time occupancy)."""
    lab = labels.astype(object).where(labels != -1, NOISE).astype(str)
    cols = [f"time_frac_{s}" for s in ["immobile", "confined", "free", "directed"]]
    cols = [c for c in cols if c in X.columns]
    if not cols:
        return
    M = X.loc[lab.index, cols].groupby(lab).mean()
    M = M.reindex(cluster_order(list(M.index)))
    fig, ax = plt.subplots(figsize=(4.6, max(2.6, .36 * len(M))))
    im = ax.imshow(M.to_numpy(float), cmap="magma", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("time_frac_", "") for c in cols], fontsize=8)
    ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=7)
    ax.set_ylabel("cluster"); ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if M.iloc[i, j] < .6 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="mean time occupancy")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def single_multi_composition(labels: pd.Series, meta: pd.DataFrame, title: str, path):
    lab = labels.astype(object).where(labels != -1, NOISE).astype(str)
    ms = meta.loc[lab.index, "is_multistate"]
    tab = pd.crosstab(lab, ms, normalize="index")
    tab = tab.reindex(cluster_order(list(tab.index)))
    fig, ax = plt.subplots(figsize=(max(4.5, .55 * len(tab)), 3.4))
    x = np.arange(len(tab))
    s = tab.get(0, pd.Series(0, index=tab.index)).to_numpy()
    m = tab.get(1, pd.Series(0, index=tab.index)).to_numpy()
    ax.bar(x, s, color="#9ECAE1", label="single-state")
    ax.bar(x, m, bottom=s, color="#E45756", label="multi-state")
    ax.set_xticks(x); ax.set_xticklabels(tab.index, fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("fraction of cluster")
    ax.set_xlabel("cluster"); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def physical_profile(labels: pd.Series, X: pd.DataFrame, title: str, path,
                     cols=("D_effective_100ms", "radius_gyration_um",
                           "alpha_nonnegative", "asymmetry_wagner",
                           "displacement_autocorr_normalized",
                           "trajectory_complexity_index")):
    lab = labels.astype(object).where(labels != -1, NOISE).astype(str)
    cols = [c for c in cols if c in X.columns]
    order = cluster_order(list(lab.unique()))
    fig, axes = plt.subplots(1, len(cols), figsize=(2.5 * len(cols), 3.4), squeeze=False)
    for ax, c in zip(axes[0], cols):
        data = [X.loc[lab[lab == o].index, c].dropna().to_numpy() for o in order]
        data = [d if len(d) else np.array([np.nan]) for d in data]
        ax.boxplot(data, labels=order, showfliers=False, widths=.65)
        ax.set_title(c, fontsize=7)
        ax.tick_params(labelsize=6)
        if c in ("D_effective_100ms", "radius_gyration_um"):
            ax.set_yscale("log")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(path, dpi=130)
    plt.close(fig)
