"""Consolidated, sortable model comparison table plus summary heatmaps.

Reads only saved results.  Nothing is refitted.

The repeatability comparisons are kept in **separate columns** throughout:
pooling within-session and between-session variability into one number would
hide exactly the day effect we want to see.

    mean_A_within_cond_within_session    within-condition repeatability
    mean_B_within_cond_between_session   between-session repeatability (D1 vs D2)
    mean_C_between_cond_within_session   biological separation, day-controlled
    mean_D_between_cond_between_session  biological separation, confounded by day
    R_within_session = C / A             the day-controlled separation ratio
    R_overall        = (C+D) / (A+B)     the pooled ratio - weaker evidence
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vfpfull import ckpt
from vfpfull.config import COMBINATIONS, OUT, P, ensure_out

ensure_out()
LOG = OUT / "logs" / "stage7_summary.txt"
LOG.write_text("", encoding="utf-8")
pr = ckpt.Progress("Consolidated model comparison", 5, LOG)


def safe_to_csv(df, path, **kw):
    """Write a CSV without destroying a file that is currently open.

    On Windows a spreadsheet application holds an exclusive lock, and the
    open copy may contain unsaved edits, so the target is never forced.
    The refreshed table is written next to it instead and the fallback path
    is reported.
    """
    path = Path(path)
    try:
        df.to_csv(path, **kw)
        return path
    except PermissionError:
        alt = path.with_name(path.stem + "_refreshed" + path.suffix)
        df.to_csv(alt, **kw)
        pr.note(f"!! {path.name} is locked by another application - "
                f"wrote {alt.name} instead (the locked file was not touched)")
        return alt

FIG = {
    "fig_sizes": ("figures/clustering", "_sizes.png"),
    "fig_by_well": ("figures/biological", "_by_well.png"),
    "fig_by_condition": ("figures/biological", "_by_condition.png"),
    "fig_heatmap": ("figures/biological", "_heatmap.png"),
    "fig_d1_d2": ("figures/repeatability", "_d1_d2.png"),
    "fig_distances": ("figures/repeatability", "_distances.png"),
    "fig_states": ("figures/interpretation", "_states.png"),
    "fig_single_multi": ("figures/interpretation", "_single_multi.png"),
    "fig_physical": ("figures/interpretation", "_physical.png"),
}
TAB = {
    "tab_prevalence": ("biological/prevalence", ".parquet"),
    "tab_well_vectors": ("biological/prevalence", "_well_vectors.csv"),
    "tab_d1_d2": ("biological/prevalence", "_d1_d2.csv"),
    "tab_labels": ("clustering/labels", ".parquet"),
}


def add_paths(df, analysis):
    for col, (d, suf) in {**FIG, **TAB}.items():
        dd = d
        if analysis == "multi_state":
            if col == "tab_labels":
                dd = "multistate/labels"
            elif col.startswith("tab_"):
                dd = "multistate/prevalence"
        df[col] = [str(Path(dd) / f"{k}{suf}") if (OUT / dd / f"{k}{suf}").exists()
                   else "" for k in df.model_id]
    return df


# ------------------------------------------------------------- global
G = pd.read_csv(OUT / "clustering" / "model_comparison_master.csv")
G["analysis"] = "global"
G = add_paths(G, "global")
pr.step("global master table", extra=f"{len(G)} models")

# --------------------------------------------------------- multi-state
mp = OUT / "multistate" / "multistate_model_comparison.csv"
if mp.exists():
    MS = pd.read_csv(mp)
    MS["analysis"] = "multi_state"
    # Stage 5 stored the separation ratios under a bio_ prefix; the global
    # master table stores them unprefixed. Align them so the repeatability
    # columns are populated for both analyses instead of landing in two
    # separate sets of columns.
    MS = MS.rename(columns={c: c[4:] for c in MS.columns
                            if c.startswith("bio_") and c[4:] not in MS.columns})
    # per-model repeatability written by f7b (A/B/C/D comparison means, D1 vs
    # D2 centroid distances, rare-cluster counts) - keyed on model_id
    rp = OUT / "multistate" / "repeatability_by_model.csv"
    if rp.exists():
        R = pd.read_csv(rp)
        R = R[["model_id"] + [c for c in R.columns
                              if c != "model_id" and c not in MS.columns]]
        MS = MS.merge(R, on="model_id", how="left")
        pr.note(f"merged multi-state repeatability for {R.shape[0]} models "
                f"({R.shape[1] - 1} added columns)")
    else:
        pr.note("multi-state repeatability_by_model.csv absent - "
                "run f7b_multistate_bio.py to populate A/B/C/D and D1-D2 columns")
    MS = add_paths(MS, "multi_state")
    pr.step("multi-state table", extra=f"{len(MS)} models")
else:
    MS = pd.DataFrame()
    pr.step("multi-state table", extra="absent")

ALL = pd.concat([G, MS], ignore_index=True, sort=False)

# ----------------------------------------------------- column ordering
FRONT = [
    "analysis", "model_id", "representation", "algorithm", "k", "n_clusters",
    "param_min_cluster_size", "param_min_samples", "param_mcs_fraction",
    "n_points", "n_assigned", "n_components", "pca_input",
    "silhouette", "silhouette_method", "silhouette_sample_n",
    "silhouette_reliable", "silhouette_population_weighted",
    "silhouette_equal_cluster_weighted", "max_se_cluster_mean",
    "calinski_harabasz", "davies_bouldin", "bic", "aic", "log_likelihood",
    "converged", "n_iter", "inertia", "n_empty_components",
    "max_covariance_condition", "mean_max_proba",
    "min_cluster_size", "max_cluster_size", "min_cluster_prevalence",
    "size_imbalance", "noise_fraction", "mean_persistence",
    "screening_status", "screening_reason",
    # repeatability - kept separate on purpose
    "mean_A_within_cond_within_session",
    "mean_B_within_cond_between_session",
    "mean_C_between_cond_within_session",
    "mean_D_between_cond_between_session",
    "within_condition_mean", "within_condition_within_session_mean",
    "within_condition_between_session_mean",
    "between_condition_mean", "between_condition_within_session_mean",
    "R_within_session", "R_overall", "within_condition_near_zero",
    "d1d2_mean_centroid_distance", "d1d2_max_centroid_distance",
    "between_well_sd_mean", "n_rare_clusters", "max_single_movie_share",
    # agreement with the DC-MSS summaries
    "ari_dominant_state", "ari_occupied_state_set", "ari_is_multistate",
    "ari_dominant_state_single", "ari_first_final_single",
    "ari_dominant_state_multi", "ari_first_final_multi",
    "ari_first_final", "ari_state_sequence", "ari_n_transitions_binned",
]
cols = [c for c in FRONT if c in ALL.columns]
rest = [c for c in ALL.columns if c not in cols and not c.startswith(("fig_", "tab_"))]
paths = [c for c in ALL.columns if c.startswith(("fig_", "tab_"))]
ALL = ALL[cols + sorted(rest) + paths]
ALL = ALL.sort_values(["analysis", "algorithm", "representation", "k"])
written = safe_to_csv(ALL, P("clustering", "ALL_MODELS_comparison.csv"), index=False)
pr.step("consolidated table", extra=f"{ALL.shape[0]} x {ALL.shape[1]}")
pr.note(f"consolidated table -> {written}")
pr.note(f"  {len(G)} global + {len(MS)} multi-state = {len(ALL)} configurations, "
        f"{ALL.shape[1]} columns")
missing_fig = int((ALL[[c for c in paths if c.startswith('fig_')]] == "").sum().sum())
pr.note(f"  missing figure links: {missing_fig}")


# ------------------------------------------------------------ heatmaps
def heat(ax, M, title, cmap, fmt="{:.3f}", vmin=None, vmax=None, center=None):
    A = M.to_numpy(float)
    kw = {}
    if center is not None:
        d = np.nanmax(np.abs(A - center))
        kw = dict(vmin=center - d, vmax=center + d)
    else:
        kw = dict(vmin=vmin, vmax=vmax)
    im = ax.imshow(A, cmap=cmap, aspect="auto", **kw)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, fontsize=7)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=7)
    ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = A[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.6,
                        color="black")
    return im


PANELS = [
    ("silhouette", "sampled silhouette (higher = tighter)", "viridis", "{:.2f}", None),
    ("davies_bouldin", "Davies-Bouldin (lower = better)", "viridis_r", "{:.2f}", None),
    ("mean_A_within_cond_within_session",
     "A: within-condition, within-session JS\n(experimental repeatability; lower = better)",
     "magma_r", "{:.3f}", None),
    ("mean_B_within_cond_between_session",
     "B: within-condition, BETWEEN-session JS\n(D1 vs D2 day effect; lower = better)",
     "magma_r", "{:.3f}", None),
    ("mean_C_between_cond_within_session",
     "C: between-condition, within-session JS\n(biological separation; higher = better)",
     "magma", "{:.3f}", None),
    ("R_within_session", "R = C / A  (day-controlled separation ratio)",
     "RdBu_r", "{:.2f}", 1.0),
    ("d1d2_mean_centroid_distance",
     "Calu-3 D1 vs D2 centroid JS distance\n(lower = more reproducible)",
     "magma_r", "{:.3f}", None),
    ("ari_occupied_state_set", "ARI with the DC-MSS occupied-state set",
     "viridis", "{:.2f}", None),
]

for analysis, src in [("global", G), ("multi_state", MS)]:
    if not len(src):
        continue
    for algo in ["kmeans", "gmm"]:
        sub = src[(src.algorithm == algo)]
        if not len(sub):
            continue
        reps = [c for c in (COMBINATIONS + ["T", "T+F2"])
                if c in set(sub.representation)]
        panels = [p for p in PANELS if p[0] in sub.columns
                  and sub[p[0]].notna().any()]
        if not panels:
            continue
        nc = 4
        nr = int(np.ceil(len(panels) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 2.5 + 2.6 * nr),
                                 squeeze=False)
        for ax, (col, title, cmap, fmt, center) in zip(axes.ravel(), panels):
            M = (sub.pivot_table(index="representation", columns="k", values=col)
                 .reindex(reps))
            M.columns = [f"k={int(c)}" for c in M.columns]
            im = heat(ax, M, title, cmap, fmt, center=center)
            fig.colorbar(im, ax=ax, shrink=.85)
        for ax in axes.ravel()[len(panels):]:
            ax.axis("off")
        fig.suptitle(f"{analysis} | {algo.upper()} | "
                     f"mathematical quality and biological repeatability "
                     f"across k=2-10 and the seven fingerprint representations",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, .94])
        out = P("figures", "clustering", f"SUMMARY_heatmap_{analysis}_{algo}.png")
        fig.savefig(out, dpi=135)
        plt.close(fig)
        pr.note(f"  summary heatmap -> {out.name}")

# HDBSCAN has no k axis; index by its configuration instead
sub = G[G.algorithm == "hdbscan"].copy()
if len(sub):
    sub["config"] = ("mcs" + sub.param_min_cluster_size.astype("Int64").astype(str)
                     + "\nms" + sub.param_min_samples.astype("Int64").astype(str))
    sub["cfg"] = (sub.param_mcs_fraction.map(lambda v: f"{v*100:g}%")
                  + " / ms" + sub.param_min_samples.astype("Int64").astype(str))
    panels = [p for p in PANELS if p[0] in sub.columns and sub[p[0]].notna().any()]
    panels = panels + [("noise_fraction", "unassigned (noise) fraction",
                        "magma_r", "{:.2f}", None),
                       ("n_clusters", "number of clusters found",
                        "viridis", "{:.0f}", None)]
    nc = 4
    nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 2.5 + 2.6 * nr), squeeze=False)
    reps = [c for c in COMBINATIONS if c in set(sub.representation)]
    for ax, (col, title, cmap, fmt, center) in zip(axes.ravel(), panels):
        M = sub.pivot_table(index="representation", columns="cfg", values=col).reindex(reps)
        im = heat(ax, M, title, cmap, fmt, center=center)
        fig.colorbar(im, ax=ax, shrink=.85)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle("global | HDBSCAN | mathematical quality and biological "
                 "repeatability across min_cluster_size / min_samples", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(P("figures", "clustering", "SUMMARY_heatmap_global_hdbscan.png"), dpi=135)
    plt.close(fig)
pr.step("summary heatmaps")

# ---------------------------------------------------------- quick views
view = [c for c in ["analysis", "model_id", "representation", "algorithm", "k",
                    "n_clusters", "silhouette", "min_cluster_prevalence",
                    "noise_fraction", "screening_status",
                    "mean_A_within_cond_within_session",
                    "mean_B_within_cond_between_session",
                    "mean_C_between_cond_within_session",
                    "R_within_session", "d1d2_mean_centroid_distance",
                    "ari_occupied_state_set"] if c in ALL.columns]
safe_to_csv(ALL[view], P("clustering", "ALL_MODELS_quickview.csv"), index=False)
pr.note("\nglobal k-means, every k - biological columns "
        "(no selection applied):\n"
        + ALL[(ALL.analysis == "global") & (ALL.algorithm == "kmeans")][view]
        .drop(columns=["analysis", "algorithm"]).round(3).to_string(index=False))
pr.step("quick views")
pr.finish(str(P("clustering", "ALL_MODELS_comparison.csv")))
