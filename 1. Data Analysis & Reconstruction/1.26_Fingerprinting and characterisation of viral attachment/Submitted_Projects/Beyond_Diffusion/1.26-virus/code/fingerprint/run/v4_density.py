"""Task 4 - detected-particle density versus the Wuhan day effect.

Detected-particle density is the number of TrackMate detections per frame per
ROI area (from existing per-movie summaries; no spot file is rescanned).  It
is NOT a virus concentration: it depends on labelling, detection threshold,
focus and on how many particles are bound, moving, or out of focus.  Nothing
here shows that density causes the D1/D2 difference; the analysis only asks
whether the descriptors co-vary with density and whether the D1/D2 difference
persists in a density-overlap subset.

Replicate unit = well.  Movies within a well are not independent, so
correlations are descriptive; the sign is also checked within each well.
LLC-MK2 has no density summary, so it is not analysed here.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from catalog import fingerprints as FP
from final import common as C
from vfpfull.ckpt import Progress

TAB = C.OUT / "tables"
FIG = C.OUT / "figures"
LOG = C.OUT / "logs" / "v4_density.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Final 4 - detected-particle density", 4, LOG)
DAY = Path(r"C:\PROJECT_ROOT\cleaned_data\day_effect_investigation_wuhan_v1\tables")

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["multistate"] = DF.multistate.astype(float)
DF["log10_Deff"] = np.log10(DF.D_effective_100ms.where(DF.D_effective_100ms > 0))

# ------------------------------------------------ density from existing tables
t10 = pd.read_csv(DAY / "t10_movie_level_metrics.csv")
t2 = pd.read_csv(DAY / "t2_detection_density.csv")
a = t10[["movie_id", "detections_per_frame", "detections_per_frame_per_1000um2",
         "tracks_per_1000_detections", "roi_area_um2"]].rename(
    columns={"detections_per_frame_per_1000um2": "density_per_1000um2"})
# t2 divides by frames-with-detection; t10 divides by ALL movie frames.  Use the
# whole-movie definition for both (frame count = last_frame_with_track, the
# same convention t10 uses), keeping the ROI area implied by t2 itself.
t1 = pd.read_csv(DAY / "t1_movie_acquisition.csv")[["movie_id", "last_frame_with_track"]]
b = t2.merge(t1, on="movie_id", how="left")
roi = b.spots_per_frame_mean / b.density_per_1000um2_mean * 1000.0
b["detections_per_frame"] = b.n_spots / b.last_frame_with_track
b["density_per_1000um2"] = b.detections_per_frame / roi * 1000.0
b["tracks_per_1000_detections"] = b.n_tracks / b.n_spots * 1000
b = b[["movie_id", "detections_per_frame", "density_per_1000um2",
       "tracks_per_1000_detections"]]
chk = a.merge(b, on="movie_id", suffixes=("_t10", "_t2"))
pr.note(f"movies in both density tables: {len(chk)}; max |relative difference| in "
        f"density {np.abs(chk.density_per_1000um2_t10 / chk.density_per_1000um2_t2 - 1).max():.4f}; "
        f"tracks/1000 detections {np.abs(chk.tracks_per_1000_detections_t10 / chk.tracks_per_1000_detections_t2 - 1).max():.4f}")
den = pd.concat([a.drop(columns="roi_area_um2"),
                 b[~b.movie_id.isin(a.movie_id)]], ignore_index=True)

# ---------------------------------------------------------- frozen labels
CAT = pd.read_csv(TAB / "t0_catalogue_corrected.csv", low_memory=False)
CAT["cluster"] = CAT.cluster.astype(str)
INV = FP.model_inventory()
LAB = {}
for pf in ("PF11", "PF10", "PF07"):
    r = CAT[CAT.phenotype_family_id == pf].iloc[0]
    path = INV[(INV.family == r.family) & (INV.model_id == r.model_id)].labels_path.iloc[0]
    LAB[pf] = (FP.load_labels(path).reindex(DF.index), r.cluster, r.analysis)
DF["PF11"] = (LAB["PF11"][0] == LAB["PF11"][1]).astype(float)
DF["PF07"] = np.where(LAB["PF07"][0].notna(), (LAB["PF07"][0] == LAB["PF07"][1]).astype(float), np.nan)
lab10 = LAB["PF10"][0]
DF["PF10_in_ms"] = np.where(lab10.notna(), (lab10 == LAB["PF10"][1]).astype(float), np.nan)

# ----------------------------------------------------- per-movie descriptors
g = DF.groupby("movie_id")
mv = pd.DataFrame({
    "group": g.group.first(), "well_id": g.well_id.first(), "day": g.replicate.first(),
    "cell_line": g.cell_line.first(), "setting": g.setting.first(),
    "acq_window": g.acq_window.first(), "n_traj": g.size(),
    "median_duration_s": g.duration_s.median(),
    "mean_gap_fraction": g.gap_fraction.mean(),
    "multistate_fraction": g.multistate.mean(),
    "median_log10_Deff": g.log10_Deff.median(),
    "mean_free_occupancy": g.time_frac_free.mean(),
    "mean_immobile_occupancy": g.time_frac_immobile.mean(),
    "PF11_prevalence": g.PF11.mean(),
    "PF07_prevalence": g.PF07.mean(),
    "n_multistate": g.multistate.sum(),
    "PF10_cond": g.PF10_in_ms.mean()})
mv.loc[mv.n_multistate < 5, "PF10_cond"] = np.nan   # too few multi-state tracks
mv.loc[mv.setting != "S24", "PF07_prevalence"] = np.nan
mv = mv.join(den.set_index("movie_id"), how="inner")
mv = mv.reset_index()
mv["day_setting_window"] = mv.day + "/" + mv.setting + "/" + mv.acq_window
mv.to_csv(TAB / "t4_movie_density_and_descriptors.csv", index=False)
pr.note(f"movies with density and eligible trajectories: {len(mv)} "
        f"({mv.well_id.nunique()} wells)")

# ---------------------------------------------- density by well / window
wsum = (mv.groupby(["day_setting_window", "group", "well_id"])
        .agg(n_movies=("movie_id", "size"), n_traj=("n_traj", "sum"),
             density_median=("density_per_1000um2", "median"),
             density_q25=("density_per_1000um2", lambda x: x.quantile(.25)),
             density_q75=("density_per_1000um2", lambda x: x.quantile(.75)),
             density_min=("density_per_1000um2", "min"),
             density_max=("density_per_1000um2", "max"),
             detections_per_frame_median=("detections_per_frame", "median"),
             tracks_per_1000_det_median=("tracks_per_1000_detections", "median"),
             median_duration_s=("median_duration_s", "median"),
             multistate_fraction=("multistate_fraction", "median"),
             PF11_prevalence=("PF11_prevalence", "median"))
        .reset_index())
wsum.to_csv(TAB / "t4_density_by_well.csv", index=False)
pr.note("\nDETECTED-PARTICLE DENSITY (detections per frame per 1000 um2) BY WELL\n"
        + wsum.round(3).to_string(index=False))
pr.step("density by well")

# --------------------------------------------------------- correlations
S24T0 = mv[(mv.setting == "S24") & (mv.acq_window == "t0")]
WU = S24T0[S24T0.group == "Wuhan"]
SUBSETS = {
    "Wuhan S24 t0 (D1 W2 + D2 W1,W2; day confounded)": WU,
    "Wuhan S24 t0, D2 only (W1,W2)": WU[WU.day == "D2"],
    "NL63 inactive S24 t0 (D1 W3,W4 + D2 W3,W4)": S24T0[S24T0.group == "NL63_inactive"],
    "all S24 t0 movies, all conditions (condition confounded)": S24T0,
}
OUTCOMES = ["median_duration_s", "tracks_per_1000_detections", "mean_gap_fraction",
            "multistate_fraction", "median_log10_Deff", "mean_free_occupancy",
            "mean_immobile_occupancy", "PF11_prevalence", "PF10_cond", "PF07_prevalence"]
rows = []
for sk, sub in SUBSETS.items():
    for o in OUTCOMES:
        d = sub[["density_per_1000um2", o, "well_id"]].dropna()
        if len(d) < 8 or d[o].nunique() < 3:
            continue
        rho = stats.spearmanr(d.density_per_1000um2, d[o]).correlation
        # within-well rank correlation (removes well-level offsets)
        wr = []
        for w, dw in d.groupby("well_id"):
            if len(dw) >= 5 and dw[o].nunique() >= 3:
                wr.append(stats.spearmanr(dw.density_per_1000um2, dw[o]).correlation)
        rows.append({"subset": sk, "outcome": o, "n_movies": len(d),
                     "n_wells": d.well_id.nunique(), "spearman_rho": rho,
                     "within_well_rhos": ";".join(f"{x:.2f}" for x in wr),
                     "n_wells_same_sign_as_pooled": int(sum(np.sign(x) == np.sign(rho) for x in wr)),
                     "n_wells_evaluable": len(wr)})
R = pd.DataFrame(rows)
R.to_csv(TAB / "t4_density_rank_correlations.csv", index=False)
pr.note("\nRANK CORRELATIONS (Spearman rho of movie density vs descriptor; descriptive)\n"
        + R.pivot_table(index="outcome", columns="subset", values="spearman_rho").round(2).to_string())
pr.step("correlations")

# --------------------------------------------- similar-density comparison
d1 = WU[WU.day == "D1"]
d2 = WU[WU.day == "D2"]
lo = max(d1.density_per_1000um2.min(), d2.density_per_1000um2.min())
hi = min(d1.density_per_1000um2.max(), d2.density_per_1000um2.max())
pr.note(f"\nWuhan S24 t0 density: D1 W2 range {d1.density_per_1000um2.min():.3f}-"
        f"{d1.density_per_1000um2.max():.3f} (median {d1.density_per_1000um2.median():.3f}, "
        f"{len(d1)} movies); D2 range {d2.density_per_1000um2.min():.3f}-"
        f"{d2.density_per_1000um2.max():.3f} (median {d2.density_per_1000um2.median():.3f}, "
        f"{len(d2)} movies); overlap [{lo:.3f}, {hi:.3f}]")
cmp_rows = []
for label, lo_, hi_ in [("all movies", -np.inf, np.inf), ("density-overlap range", lo, hi)]:
    s1 = d1[(d1.density_per_1000um2 >= lo_) & (d1.density_per_1000um2 <= hi_)]
    s2 = d2[(d2.density_per_1000um2 >= lo_) & (d2.density_per_1000um2 <= hi_)]
    for o in ["multistate_fraction", "median_duration_s", "median_log10_Deff",
              "mean_free_occupancy", "mean_immobile_occupancy", "PF11_prevalence",
              "PF10_cond", "PF07_prevalence", "mean_gap_fraction", "tracks_per_1000_detections"]:
        v1 = s1[o].dropna(); v2 = s2[o].dropna()
        # trajectory-weighted pooled value per well, then compare D2 wells with D1
        cmp_rows.append({"subset": label, "outcome": o,
                         "D1_n_movies": len(v1), "D2_n_movies": len(v2),
                         "D1_median": v1.median() if len(v1) else np.nan,
                         "D2_median": v2.median() if len(v2) else np.nan,
                         "D2_minus_D1_median": (v2.median() - v1.median()) if len(v1) and len(v2) else np.nan,
                         "D1_range": f"{v1.min():.3f}-{v1.max():.3f}" if len(v1) else "",
                         "D2_range": f"{v2.min():.3f}-{v2.max():.3f}" if len(v2) else "",
                         "D2_well_medians": ";".join(
                             f"{w}:{x:.3f}" for w, x in s2.groupby("well_id")[o].median().items())})
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv(TAB / "t4_density_matched_D1_vs_D2.csv", index=False)
pr.note("\nD1 W2 vs D2 (W1, W2) WUHAN, S24 t0: movie-level medians\n"
        + CMP.round(3).to_string(index=False))
# trajectory-level, density-overlap: pooled multi-state fraction per day
ov = WU[(WU.density_per_1000um2 >= lo) & (WU.density_per_1000um2 <= hi)]
tr = DF[DF.movie_id.isin(ov.movie_id)]
pr.note("\ndensity-overlap Wuhan S24 t0 trajectories: "
        + "; ".join(f"{k}: n_movies={ov[ov.day==k].shape[0]}, n_traj={int((tr.replicate==k).sum())}, "
                    f"multi-state={tr[tr.replicate==k].multistate.mean()*100:.1f}%, "
                    f"median duration={tr[tr.replicate==k].duration_s.median():.2f}s"
                    for k in ("D1", "D2")))
pr.step("density matched")

# ----------------------------------------------------------------- figure
fig, axs = plt.subplots(2, 2, figsize=(13, 10))
colors = {"Wuhan": "#1b6ca8", "Omicron": "#b5651d", "NL63_active": "#2a9d8f",
          "NL63_inactive": "#9a9a9a"}
ax = axs[0, 0]
order = (S24T0.groupby(["group", "day", "well_id"]).density_per_1000um2.median()
         .reset_index().sort_values(["group", "day", "well_id"]))
for i, r in enumerate(order.itertuples()):
    s = S24T0[S24T0.well_id == r.well_id]
    ax.scatter(np.full(len(s), i) + np.random.default_rng(1).uniform(-.12, .12, len(s)),
               s.density_per_1000um2, s=22, color=colors[r.group], alpha=.8)
    ax.hlines(r.density_per_1000um2, i - .3, i + .3, color="k", lw=1.5)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"{r.group}\n{r.well_id.split('_', 1)[1]}" for r in order.itertuples()],
                   fontsize=7, rotation=45, ha="right")
ax.set_yscale("log")
ax.set_ylabel("detections / frame / 1000 µm² (movie)")
ax.set_title("A. Detected-particle density, S24 t0 wells (bar = median)", loc="left", fontsize=10)
for ax, col, lbl, panel in ((axs[0, 1], "median_duration_s", "median observation duration (s)", "B"),
                            (axs[1, 0], "multistate_fraction", "multi-state fraction of trajectories", "C")):
    for (grp, day), s in WU.groupby(["group", "day"]):
        ax.scatter(s.density_per_1000um2, s[col], s=40,
                   marker="o" if day == "D1" else "^", color=colors["Wuhan"],
                   facecolor=colors["Wuhan"] if day == "D2" else "none", label=f"Wuhan {day}")
    ni = S24T0[S24T0.group == "NL63_inactive"]
    ax.scatter(ni.density_per_1000um2, ni[col], s=22, color=colors["NL63_inactive"],
               alpha=.7, label="NL63 inactive (D1+D2)")
    ax.set_xscale("log")
    ax.set_xlabel("detections / frame / 1000 µm²")
    ax.set_ylabel(lbl)
    ax.set_title(f"{panel}. {lbl} vs density, S24 t0 movies", loc="left", fontsize=10)
    ax.legend(fontsize=7)
ax = axs[1, 1]
piv = R.pivot_table(index="outcome", columns="subset", values="spearman_rho")
piv = piv.reindex([o for o in OUTCOMES if o in piv.index])
short = {k: k.split(" (")[0] for k in piv.columns}
im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([short[c] for c in piv.columns], fontsize=7, rotation=30, ha="right")
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels(piv.index, fontsize=8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.iloc[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.04)
ax.set_title("D. Spearman rho: density vs descriptor (movie level)", loc="left", fontsize=10)
fig.suptitle("Detected-particle density is not virus concentration; correlations are descriptive "
             "(movies within a well are not independent)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig3_detected_density.png", dpi=140)
plt.close(fig)
pr.step("figure")
pr.finish(str(TAB))
