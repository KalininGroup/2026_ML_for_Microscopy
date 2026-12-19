"""Task 6/8 - progressive matched comparisons and intensity sensitivity.

Each comparison restricts the trajectory population in one further way and
then re-measures the D1 vs D2 disagreement. Two numbers are always reported
together:

  between_day      median Jensen-Shannon distance between movies of different days
  within_well      median JS distance between movies of the SAME well

A restriction only counts as having reduced the day effect if between_day
falls RELATIVE to within_well on the same restricted population. A drop in
between_day alone can simply mean a different, more homogeneous set of
trajectories was selected.

Existing fitted partitions are read from disk. Nothing is refitted, and no
movie or trajectory is removed from any project dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import io, plots, stats
from dayfx.config import (INSPECT_MODELS, OUT, P, PRIMARY_PAIR, STATES, WELLS,
                          ensure_out)
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task6_matched.txt"
LOG.write_text("", encoding="utf-8")

X, META, QCF, SUP = io.features()
BASE = META.join(X[["D_effective_100ms", "alpha_nonnegative",
                    "radius_gyration_um", "time_frac_free",
                    "time_frac_immobile", "occupancy_entropy"]])
BASE = BASE.join(QCF[["msd_logfit_r2"]])

IG = pd.read_csv(OUT / "tables" / "t3_detection_by_movie.csv")
BASE = BASE.join(IG.set_index("movie_id")[
    ["intensity_group", "snr_ch1_med", "contrast_ch1_med",
     "median_intensity_ch1_med"]], on="movie_id")
TRK = pd.read_parquet(OUT / "tables" / "t3_detection_by_track.parquet")
BASE = BASE.join(TRK[["snr", "contrast", "median_intensity"]], how="left")

LAB = {m: io.cluster_labels(m) for m in INSPECT_MODELS}
pr = Progress("Task 6/8 - matched comparisons", 14, LOG)
pr.note(f"retained trajectories in the four wells: {len(BASE):,}")
for m, s in LAB.items():
    pr.note(f"  partition {m}: {s.index.isin(BASE.index).sum():,} of these "
            f"trajectories carry a saved label "
            f"({s.loc[s.index.isin(BASE.index)].nunique()} clusters present)")


def movie_profiles(df, col, categories):
    """Movie-level prevalence profiles over `categories`."""
    rows = {}
    for mid, g in df.groupby("movie_id"):
        rows[mid] = stats.prevalence_vector(g[col], categories)
    Pm = pd.DataFrame(rows, index=[str(c) for c in categories]).T
    meta = df.groupby("movie_id")[["well_id", "day"]].first()
    return Pm.join(meta)


def pair_distances(Pm, categories, min_n_movies=2):
    """Pairwise JS distances between movie profiles, labelled by pair type."""
    cats = [str(c) for c in categories]
    ids = list(Pm.index)
    rows = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = Pm.loc[ids[i]], Pm.loc[ids[j]]
            rows.append({
                "movie_a": ids[i], "movie_b": ids[j],
                "comparison": stats.label_pair(a.day, b.day, a.well_id, b.well_id),
                "js": stats.js_distance(a[cats].to_numpy(float),
                                        b[cats].to_numpy(float))})
    return pd.DataFrame(rows)


def well_profiles(df, col, categories):
    rows = {}
    for wid, g in df.groupby("well_id"):
        rows[wid] = stats.prevalence_vector(g[col], categories)
    return pd.DataFrame(rows, index=[str(c) for c in categories]).T


def evaluate(df, name, note=""):
    """All disagreement measures for one restricted population."""
    out = []
    counts = (df.groupby(["day", "well_id"])
              .agg(n_movies=("movie_id", "nunique"), n_traj=("movie_id", "size")))
    base = {"comparison_id": name, "note": note,
            "n_wells": df.well_id.nunique(),
            "n_movies": df.movie_id.nunique(), "n_traj": len(df)}
    for (day, well), r in counts.iterrows():
        base[f"n_movies_{well}"] = int(r.n_movies)
        base[f"n_traj_{well}"] = int(r.n_traj)
    # A restricted population can collapse to one movie in a well, which makes
    # the within-well reference undefined or extremely noisy. Flag it instead
    # of quietly reporting the ratio.
    base["min_movies_per_well"] = int(counts.n_movies.min()) if len(counts) else 0
    base["n_wells_D1"] = int(sum(1 for (d, _w) in counts.index if d == "D1"))
    base["n_wells_D2"] = int(sum(1 for (d, _w) in counts.index if d == "D2"))
    base["reliable"] = bool(base["min_movies_per_well"] >= 3
                            and base["n_wells_D1"] >= 1 and base["n_wells_D2"] >= 1)

    # --- DC-MSS dominant state as a model-free reference
    refs = [("dcmss_dominant_state", "dominant_state",
             sorted(df.dominant_state.astype(str).unique()))]
    for m in INSPECT_MODELS:
        lab = LAB[m]
        sub = df.join(lab.rename("cluster"), how="inner")
        sub = sub[sub.cluster.notna()]
        if len(sub) and sub.movie_id.nunique() >= 4:
            refs.append((m, "cluster", sorted(sub.cluster.unique())))
    for ref_name, col, cats in refs:
        d = df if col != "cluster" else df.join(LAB[ref_name].rename("cluster"),
                                                how="inner").dropna(subset=["cluster"])
        if d.movie_id.nunique() < 4:
            continue
        Pm = movie_profiles(d, col, cats)
        PD = pair_distances(Pm, cats)
        g = PD.groupby("comparison").js.median()
        wprof = well_profiles(d, col, cats)
        d1w = [w for w in wprof.index if "_D1_" in w]
        d2w = [w for w in wprof.index if "_D2_" in w]
        well_js = np.nan
        if d1w and d2w:
            well_js = stats.js_distance(wprof.loc[d1w].mean().to_numpy(),
                                        wprof.loc[d2w].mean().to_numpy())
        row = dict(base)
        row.update({
            "reference": ref_name,
            "n_categories": len(cats),
            "js_between_day": float(g.get("between_day", np.nan)),
            "js_within_day_between_well": float(g.get("within_day_between_well", np.nan)),
            "js_within_well": float(g.get("within_well", np.nan)),
            "well_level_js_D1_vs_D2": float(well_js),
            "n_pairs_between_day": int((PD.comparison == "between_day").sum()),
            "n_pairs_within_well": int((PD.comparison == "within_well").sum()),
        })
        row["ratio_between_day_over_within_well"] = (
            row["js_between_day"] / row["js_within_well"]
            if row["js_within_well"] and np.isfinite(row["js_within_well"]) else np.nan)
        out.append(row)
    return out


def common_support(df, col, lo=0.05, hi=0.95):
    """Restrict both days to the overlap of their central ranges."""
    q = df.groupby("day")[col].quantile([lo, hi]).unstack()
    if len(q) < 2:
        return df, (np.nan, np.nan)
    a, b = float(q[lo].max()), float(q[hi].min())
    if not np.isfinite(a) or not np.isfinite(b) or a >= b:
        return df.iloc[0:0], (a, b)
    return df[(df[col] >= a) & (df[col] <= b)], (a, b)


results = []

# ------------------------------------------------- A - all Wuhan Calu-3
results += evaluate(BASE, "A_all_wuhan_calu3", "all four wells, all movies")
pr.step("A - all Wuhan Calu-3")

# ------------------------------------------------------------- B - W2 only
a, b = PRIMARY_PAIR
results += evaluate(BASE[BASE.well_id.isin([a, b])], "B_W2_only",
                    "W2 on both days, 10 t0 movies each")
pr.step("B - W2 only")

# ------------------------------------------------------- C - W1 + W2, t0
results += evaluate(BASE[BASE.acq_window == "t0"], "C_t0_only",
                    "W1 and W2, t0 acquisitions only")
pr.step("C - t0 only")

# ---------------------------------------- D - common frame interval (23.9 ms)
fi = BASE.frame_interval_ms.round(1)
common_fi = sorted(set(fi[BASE.day == "D1"]) & set(fi[BASE.day == "D2"]))
pr.note(f"\nframe intervals shared by both days: {common_fi} ms")
Dsub = BASE[fi.isin(common_fi)]
results += evaluate(Dsub, "D_common_frame_interval",
                    f"frame interval in {common_fi} ms on both days")
results += evaluate(Dsub[Dsub.well_id.isin([a, b])], "D2_W2_common_interval",
                    f"W2 only, frame interval in {common_fi} ms")
pr.step("D - common frame interval")

# ------------------------------------------------------ E - gap-free tracks
Esub = Dsub[Dsub.gap_fraction <= 0]
pr.note(f"\ngap-free trajectories within the common-interval population: "
        f"{len(Esub):,} of {len(Dsub):,} ({100*len(Esub)/max(len(Dsub),1):.1f}%)")
results += evaluate(Esub, "E_gapfree_common_interval",
                    "common frame interval and zero missing frames")
pr.step("E - gap-free")

# ---------------------------------------------- F - matched track duration
Fsub, rng = common_support(Dsub, "duration_s")
pr.note(f"\nduration common support: {rng[0]:.3f}-{rng[1]:.3f} s, "
        f"retaining {len(Fsub):,} of {len(Dsub):,}")
results += evaluate(Fsub, "F_matched_duration",
                    f"common interval, duration {rng[0]:.2f}-{rng[1]:.2f} s")
Fsub2, rng2 = common_support(Dsub, "n_spots")
results += evaluate(Fsub2, "F2_matched_n_spots",
                    f"common interval, n_spots {rng2[0]:.0f}-{rng2[1]:.0f}")
pr.step("F - matched duration")

# ------------------------------------------- G - matched intensity and SNR
Gbase = Dsub[Dsub.snr.notna()]
Gsub, grng = common_support(Gbase, "snr")
pr.note(f"\nper-trajectory SNR common support: {grng[0]:.3f}-{grng[1]:.3f}, "
        f"retaining {len(Gsub):,} of {len(Gbase):,}")
results += evaluate(Gsub, "G_matched_snr",
                    f"common interval, trajectory SNR {grng[0]:.2f}-{grng[1]:.2f}")
Gsub2, grng2 = common_support(Gbase, "contrast")
results += evaluate(Gsub2, "G2_matched_contrast",
                    f"common interval, contrast {grng2[0]:.3f}-{grng2[1]:.3f}")
pr.step("G - matched intensity and SNR")

# ------------------------------------------- intensity-group sensitivity
results += evaluate(BASE, "S1_all_movies", "sensitivity 1: every movie")
norm = BASE[BASE.intensity_group == "normal_intensity"]
results += evaluate(norm, "S2_normal_intensity_only",
                    "sensitivity 2: normal-intensity movies only")
low = BASE[BASE.intensity_group == "low_intensity"]
results += evaluate(low, "S3_low_intensity_only",
                    "sensitivity 3: low-intensity movies only")
pr.step("intensity sensitivity 1-3")

# sensitivity 4: movies matched on SNR and contrast, within the normal group
# (the low-intensity movies have had their background removed, so their SNR
#  and contrast are not on the same scale - matching is done within a group)
S4, s4r = common_support(norm[norm.snr.notna()], "snr")
S4, s4c = common_support(S4, "contrast")
pr.note(f"\nsensitivity 4 common support: SNR {s4r[0]:.3f}-{s4r[1]:.3f}, "
        f"contrast {s4c[0]:.4f}-{s4c[1]:.4f}, retaining {len(S4):,}")
results += evaluate(S4, "S4_matched_snr_contrast",
                    "sensitivity 4: normal-intensity movies, matched SNR and contrast")
pr.step("intensity sensitivity 4")

# combined: common frame interval AND normal intensity
CB = Dsub[Dsub.intensity_group == "normal_intensity"]
results += evaluate(CB, "S5_common_interval_normal_intensity",
                    "common frame interval AND normal-intensity movies")
CBW2 = CB[CB.well_id.isin([a, b])]
results += evaluate(CBW2, "S6_W2_common_interval_normal_intensity",
                    "W2 only, common frame interval, normal-intensity movies")
pr.step("combined restrictions")

# --------------------------------------------------------------- results
R = pd.DataFrame(results)
R.to_csv(P("tables", "t6_matched_comparisons.csv"), index=False)

show = ["comparison_id", "reference", "n_wells", "n_movies", "n_traj",
        "min_movies_per_well", "reliable",
        "js_within_well", "js_within_day_between_well", "js_between_day",
        "ratio_between_day_over_within_well", "well_level_js_D1_vs_D2"]
for ref in R.reference.unique():
    sub = R[R.reference == ref]
    pr.note(f"\n=== disagreement measured on: {ref}\n"
            + sub[show].drop(columns="reference").round(4).to_string(index=False))
pr.step("results table")

# per-well retained counts for every comparison
cnt_cols = [c for c in R.columns if c.startswith(("n_movies_", "n_traj_"))]
CNT = R[R.reference == R.reference.iloc[0]][["comparison_id"] + cnt_cols]
CNT.to_csv(P("tables", "t6_retained_counts.csv"), index=False)
pr.note("\nretained wells, movies and trajectories per comparison:\n"
        + CNT.fillna(0).astype({c: int for c in cnt_cols}).to_string(index=False))
pr.step("retained counts")

# -------------------------------------------- descriptor-level versions
rows = []
for name, df in [("A_all_wuhan_calu3", BASE), ("B_W2_only", BASE[BASE.well_id.isin([a, b])]),
                 ("D_common_frame_interval", Dsub),
                 ("E_gapfree_common_interval", Esub),
                 ("F_matched_duration", Fsub), ("G_matched_snr", Gsub),
                 ("S2_normal_intensity_only", norm),
                 ("S3_low_intensity_only", low),
                 ("S5_common_interval_normal_intensity", CB)]:
    for c in ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
              "time_frac_free", "time_frac_immobile", "msd_logfit_r2"]:
        if c not in df.columns or df.empty:
            continue
        rows.append({"comparison_id": name, "descriptor": c, "n": len(df),
                     **stats.compare(df.loc[df.day == "D1", c],
                                     df.loc[df.day == "D2", c])})
DR = pd.DataFrame(rows)
DR.to_csv(P("tables", "t6_descriptor_by_comparison.csv"), index=False)
pr.note("\nphysical descriptors under each restriction (D1 vs D2):\n"
        + DR[["comparison_id", "descriptor", "D1_n", "D1_q50", "D2_n",
              "D2_q50", "ratio_median", "cliffs_delta"]]
        .round(4).to_string(index=False))
pr.step("descriptor comparisons")

# ------------------------------------------------------------- figures
for ref in R.reference.unique():
    sub = R[R.reference == ref].set_index("comparison_id")
    cols = ["js_within_well", "js_within_day_between_well", "js_between_day"]
    fig_df = sub[cols]
    plots.heatmap(fig_df, P("figures", "matched",
                            f"f6_js_{ref.replace('+', '')}.png"),
                  f"Movie-level JS distance by pair type: {ref}",
                  cmap="viridis", fmt="{:.3f}")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    idx = np.arange(len(sub))
    ax.bar(idx - .2, sub.js_within_well, .4, label="within well", color="#6fa8dc")
    ax.bar(idx + .2, sub.js_between_day, .4, label="between day", color="#c8651a")
    for i, v in enumerate(sub.ratio_between_day_over_within_well):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (i, max(sub.js_within_well.iloc[i],
                                            sub.js_between_day.iloc[i])),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(idx)
    ax.set_xticklabels(sub.index, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("median JS distance")
    ax.set_title(f"Between-day versus within-well disagreement: {ref}\n"
                 "(number above each pair is the ratio)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(P("figures", "matched", f"f6_bars_{ref.replace('+', '')}.png"),
                bbox_inches="tight")
    plt.close(fig)
pr.step("figures")
pr.finish()
