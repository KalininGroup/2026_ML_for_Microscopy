"""Stages 4 and 6 - mathematical screening, DC-MSS baseline, biological
evaluation and experimental repeatability.

Stage 4 assigns an explicit screening status to every completed partition
(nothing is deleted, and a high silhouette never selects a model on its own).

Stage 6 is the scientific core: cluster prevalence at the correct replicate
unit, within- versus between-condition variability, Calu-3 D1 against D2,
the biological contrasts the design actually supports, rare and
condition-enriched clusters, continuous-descriptor comparisons, and a
DC-MSS-only baseline against which the fingerprints must justify themselves.

All results here are exploratory and descriptive.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from vfpfull import bio, ckpt, figs
from vfpfull.clust import stratified_silhouette
from vfpfull.config import OUT, P, SEED, SIL_PER_CLUSTER_MAX, STATES, ensure_out

ensure_out()
LOG = OUT / "logs" / "stage6_biology.txt"
LOG.write_text("", encoding="utf-8")

F = OUT / "features"
X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
               pd.read_parquet(F / "F2_primary.parquet"),
               pd.read_parquet(F / "F3_primary.parquet")], axis=1)
SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
QC = pd.read_parquet(F / "feature_QC.parquet")
META = pd.read_parquet(F / "trajectory_metadata.parquet")
MASTER = pd.read_csv(OUT / "clustering" / "model_comparison_master.csv")
design = bio.well_design(META)

pr = ckpt.Progress("Stage 4+6/6 - Screening and biological evaluation", 9, LOG)
pr.note(f"{len(MASTER)} completed global partitions on file")


# =====================================================================
# Stage 4 - screening summary
# =====================================================================
S4 = (MASTER.groupby(["algorithm", "screening_status"]).size()
      .rename("n").reset_index())
S4.to_csv(P("clustering", "screening_summary.csv"), index=False)
pr.note("screening status by algorithm:\n"
        + S4.pivot(index="algorithm", columns="screening_status",
                   values="n").fillna(0).astype(int).to_string())
pr.step("screening summary")

# -------- more precise silhouette for promising and borderline models ----
sel = MASTER[MASTER.screening_status.isin(
    ["strong_candidate", "retain_for_interpretation", "borderline"])].copy()
# cap the work: best 3 per (representation, algorithm) by sampled silhouette,
# plus every model whose sampled estimate was flagged unreliable
top = (sel.sort_values("silhouette", ascending=False)
       .groupby(["representation", "algorithm"]).head(3))
unrel = sel[sel.silhouette_reliable == False]           # noqa: E712
sel = pd.concat([top, unrel]).drop_duplicates("model_id")
pr.note(f"stratified full-reference silhouette for {len(sel)} selected/borderline models")

SILP = OUT / "clustering" / "stratified_silhouette.csv"
CACHED = pd.read_csv(SILP) if SILP.exists() else pd.DataFrame()
done = set(CACHED.model_id) if len(CACHED) else set()
if done:
    pr.note(f"reusing {len(done)} cached stratified-silhouette results "
            f"(this stage is resumable; nothing is refitted)")

rows, per_cluster = [], []
scores_cache = {}
for r in sel[~sel.model_id.isin(done)].to_dict("records"):
    key, rep = r["model_id"], r["representation"]
    tag = rep.replace("+", "")
    if tag not in scores_cache:
        p = OUT / "pca" / f"scores_{tag}.parquet"
        if not p.exists():
            continue
        scores_cache[tag] = pd.read_parquet(p)
    Sm = scores_cache[tag]
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    t0 = time.time()
    summ, PC = stratified_silhouette(Sm.loc[lab.index], lab,
                                     SIL_PER_CLUSTER_MAX, SEED)
    summ.update(model_id=key, representation=rep, algorithm=r["algorithm"],
                sampled_silhouette=r["silhouette"], seconds=time.time() - t0)
    rows.append(summ)
    if len(PC):
        PC.insert(0, "model_id", key)
        per_cluster.append(PC)
SIL = pd.concat([CACHED, pd.DataFrame(rows)], ignore_index=True) if len(CACHED) \
    else pd.DataFrame(rows)
SIL = SIL.drop_duplicates("model_id")
SIL.to_csv(P("clustering", "stratified_silhouette.csv"), index=False)
PCP = P("clustering", "stratified_silhouette_per_cluster.csv")
if per_cluster:
    new_pc = pd.concat(per_cluster, ignore_index=True)
    if PCP.exists():
        new_pc = pd.concat([pd.read_csv(PCP), new_pc], ignore_index=True) \
            .drop_duplicates(["model_id", "cluster"])
    new_pc.to_csv(PCP, index=False)
if len(SIL):
    d = SIL.silhouette_population_weighted - SIL.sampled_silhouette
    pr.note(f"sampled vs population-weighted stratified silhouette: "
            f"median difference {d.median():+.4f}, max |difference| {d.abs().max():.4f}")
    pr.note("\ntop 10 by population-weighted silhouette:\n"
            + SIL.nlargest(10, "silhouette_population_weighted")[
                ["model_id", "sampled_silhouette",
                 "silhouette_population_weighted",
                 "silhouette_equal_cluster_weighted",
                 "n_clusters_fully_evaluated", "max_se_cluster_mean"]]
            .round(4).to_string(index=False))
pr.step("stratified silhouette")


# =====================================================================
# Stage 6.8 - DC-MSS baseline (no clustering at all)
# =====================================================================
def dcmss_representations():
    """Simple segment-level summaries used directly as 'partitions'."""
    out = {}
    out["dominant_state"] = META.dominant_state.astype(str)
    out["single_vs_multi"] = META.is_multistate.map({0: "single", 1: "multi"}).astype(str)
    out["occupied_state_set"] = META.occupied_state_set.astype(str)
    out["first_final_state"] = SUP.first_final_state.astype(str)
    out["state_sequence"] = SUP.state_sequence.astype(str)
    return out


base_rows, base_prev = [], []
for name, lab in dcmss_representations().items():
    lab = lab.rename("cluster")
    W = bio.well_vectors(lab, META)
    Pw = bio.pairwise_well_distances(W, design)
    sep = bio.separation_ratio(Pw)
    d12 = bio.d1_d2_repeatability(W, design)
    base_rows.append(dict(baseline=name, n_categories=int(lab.nunique()),
                          **sep,
                          d1d2_mean_centroid_distance=float(
                              d12.centroid_distance_D1_D2.mean()) if len(d12) else np.nan,
                          between_well_sd_mean=float(W.std(axis=0, ddof=1).mean())))
    prev = bio.prevalence_all(lab, META)
    prev.insert(0, "baseline", name)
    base_prev.append(prev)
    W.to_csv(P("baseline", f"well_vectors_{name}.csv"))
    Pw.to_csv(P("baseline", f"well_distances_{name}.csv"), index=False)
    if len(d12):
        d12.to_csv(P("baseline", f"d1_d2_{name}.csv"), index=False)
    ttl = f"DC-MSS baseline: {name} (n={len(lab):,})"
    try:
        figs.prevalence_by_well(W, design, ttl,
                                P("figures", "biological", f"baseline_{name}_by_well.png"))
        C = pd.crosstab(META.cell_condition, lab, normalize="index")
        figs.prevalence_by_condition(C, ttl, P("figures", "biological",
                                               f"baseline_{name}_by_condition.png"))
        figs.d1_vs_d2(W, design, ttl,
                      P("figures", "repeatability", f"baseline_{name}_d1_d2.png"))
    except Exception as exc:
        pr.note(f"baseline figure failed ({name}): {type(exc).__name__}: {exc}")

BASE = pd.DataFrame(base_rows)
BASE.to_csv(P("baseline", "dcmss_baseline_repeatability.csv"), index=False)
pd.concat(base_prev, ignore_index=True).to_csv(
    P("baseline", "dcmss_baseline_prevalence.csv"), index=False)

# mean occupancy and transition rates by condition, well-level
occ_cols = [f"time_frac_{s}" for s in STATES]
rate_cols = [c for c in SUP.columns if c.startswith("transition_") and c.endswith("_per_s")]
wl = (pd.concat([X[occ_cols], SUP[["switching_rate_per_s"] if
                                  "switching_rate_per_s" in SUP else []],
                 SUP[rate_cols]], axis=1)
      .join(META[["well_id", "cell_condition", "session", "replicate", "cell_line"]]))
wmeans = wl.groupby("well_id").mean(numeric_only=True)
wmeans.to_csv(P("baseline", "well_level_state_summaries.csv"))
cond_of = META.drop_duplicates("well_id").set_index("well_id")["cell_condition"]
(wmeans.join(cond_of).groupby("cell_condition").agg(["mean", "std", "count"])
 ).to_csv(P("baseline", "condition_level_state_summaries.csv"))
pr.note("\nDC-MSS baseline repeatability:\n"
        + BASE[["baseline", "n_categories", "within_condition_mean",
                "between_condition_mean", "R_overall", "R_within_session",
                "d1d2_mean_centroid_distance"]].round(4).to_string(index=False))
pr.step("DC-MSS baseline")


# =====================================================================
# Stage 6 - per-model biological evaluation
# =====================================================================
def eval_model(key, rep, algo, lab, meta_sub, population="global"):
    W = bio.well_vectors(lab, meta_sub)
    Pw = bio.pairwise_well_distances(W, design.reindex(W.index))
    sep = bio.separation_ratio(Pw)
    summ = bio.repeatability_summary(Pw)
    d12 = bio.d1_d2_repeatability(W, design.reindex(W.index))
    cond = bio.condition_summary(W, design.reindex(W.index))
    enr = bio.cluster_enrichment(lab, meta_sub)
    return W, Pw, sep, summ, d12, cond, enr


EVAL = MASTER[MASTER.screening_status != "invalid_or_failed"].copy()
pr.note(f"\nbiological evaluation for all {len(EVAL)} valid partitions")
rep_rows, d12_all, enr_all, cond_all, dist_all = [], [], [], [], []
for i, r in enumerate(EVAL.to_dict("records"), 1):
    key, rep, algo = r["model_id"], r["representation"], r["algorithm"]
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    ms = META.loc[lab.index]
    W, Pw, sep, summ, d12, cond, enr = eval_model(key, rep, algo, lab, ms)
    for df, store in ((d12, d12_all), (enr, enr_all), (cond, cond_all)):
        if len(df):
            df = df.copy()
            df.insert(0, "model_id", key)
            store.append(df)
    s = summ.set_index("comparison")["mean"].to_dict()
    rep_rows.append(dict(
        model_id=key, representation=rep, algorithm=algo,
        n_clusters=r["n_clusters"], silhouette=r["silhouette"],
        screening_status=r["screening_status"], **sep,
        mean_A_within_cond_within_session=s.get("A_within_condition_within_session", np.nan),
        mean_B_within_cond_between_session=s.get("B_within_condition_between_session", np.nan),
        mean_C_between_cond_within_session=s.get("C_between_condition_within_session", np.nan),
        mean_D_between_cond_between_session=s.get("D_between_condition_between_session", np.nan),
        d1d2_mean_centroid_distance=float(d12.centroid_distance_D1_D2.mean()) if len(d12) else np.nan,
        d1d2_max_centroid_distance=float(d12.centroid_distance_D1_D2.max()) if len(d12) else np.nan,
        between_well_sd_mean=float(W.std(axis=0, ddof=1).mean()),
        min_cluster_prevalence=r.get("min_cluster_prevalence", np.nan),
        n_rare_clusters=int((enr.drop_duplicates("cluster").global_n / len(lab) < .01).sum()),
        max_single_movie_share=float(enr.max_single_movie_share.max())))
    d = Pw.copy()
    d.insert(0, "model_id", key)
    dist_all.append(d[["model_id", "comparison", "distance"]])
    if i % 20 == 0:
        pr.note(f"  biological evaluation {i}/{len(EVAL)}")

REP = pd.DataFrame(rep_rows)
REP.to_csv(P("biological", "repeatability_by_model.csv"), index=False)
for name, store in (("d1_d2_by_model", d12_all), ("cluster_enrichment", enr_all),
                    ("condition_prevalence_equal_well", cond_all),
                    ("well_distances", dist_all)):
    if store:
        pd.concat(store, ignore_index=True).to_csv(
            P("biological", f"{name}.csv"), index=False)
pr.step("per-model biological evaluation")

pr.note("\nmodels with the strongest separation-to-repeatability ratio "
        "(descriptive, not a significance test):\n"
        + REP.nlargest(12, "R_within_session")[
            ["model_id", "n_clusters", "silhouette", "within_condition_mean",
             "between_condition_within_session_mean", "R_within_session",
             "d1d2_mean_centroid_distance"]].round(3).to_string(index=False))
pr.note("\nmodels with the WORST Calu-3 D1/D2 agreement:\n"
        + REP.nlargest(10, "d1d2_mean_centroid_distance")[
            ["model_id", "n_clusters", "silhouette",
             "d1d2_mean_centroid_distance", "R_within_session"]]
        .round(3).to_string(index=False))


# =====================================================================
# Stage 6.5 - biological contrasts the design supports
# =====================================================================
dd = design.copy()
contrasts = []
calu = dd[dd.cell_line.astype(str).str.startswith("Calu")]
for sess, g in calu.groupby("session"):
    conds = sorted(g.condition.unique())
    for a in range(len(conds)):
        for b in range(a + 1, len(conds)):
            contrasts.append(dict(kind="virus_within_Calu3", session=sess,
                                  group_a=conds[a], group_b=conds[b],
                                  n_wells_a=int((g.condition == conds[a]).sum()),
                                  n_wells_b=int((g.condition == conds[b]).sum())))
llc = dd[dd.cell_line.astype(str) == "LLC"]
for sess, g in llc.groupby("session"):
    conds = sorted(g.condition.unique())
    for a in range(len(conds)):
        for b in range(a + 1, len(conds)):
            contrasts.append(dict(kind="virus_within_LLC", session=sess,
                                  group_a=conds[a], group_b=conds[b],
                                  n_wells_a=int((g.condition == conds[a]).sum()),
                                  n_wells_b=int((g.condition == conds[b]).sum())))
for cond in sorted(set(dd.condition)):
    g = dd[dd.condition == cond]
    cells = sorted(g.cell_line.unique())
    if len(cells) > 1:
        contrasts.append(dict(kind="cell_line_same_virus", session="CONFOUNDED",
                              group_a=f"{cells[0]} | {cond}",
                              group_b=f"{cells[1]} | {cond}",
                              n_wells_a=int((g.cell_line == cells[0]).sum()),
                              n_wells_b=int((g.cell_line == cells[1]).sum())))
CT = pd.DataFrame(contrasts)
CT.to_csv(P("biological", "available_contrasts.csv"), index=False)
pr.note(f"\n{len(CT)} contrasts supported by the design "
        f"({CT.kind.value_counts().to_dict()})")

# per-contrast cluster prevalence differences, equal well weight
rows = []
for r in EVAL.to_dict("records"):
    key = r["model_id"]
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    W = bio.well_vectors(lab, META.loc[lab.index])
    d = design.reindex(W.index)
    for c in contrasts:
        if c["kind"].startswith("virus"):
            cell = "Calu-3" if "Calu3" in c["kind"] else "LLC"
            A = d[(d.session == c["session"]) & (d.condition == c["group_a"])].index
            B = d[(d.session == c["session"]) & (d.condition == c["group_b"])].index
        else:
            ca, cond_a = c["group_a"].split(" | ", 1)
            cb, _ = c["group_b"].split(" | ", 1)
            A = d[(d.cell_line == ca) & (d.condition == cond_a)].index
            B = d[(d.cell_line == cb) & (d.condition == cond_a)].index
        if len(A) == 0 or len(B) == 0:
            continue
        for cl in W.columns:
            a, b = W.loc[A, cl].dropna(), W.loc[B, cl].dropna()
            if not len(a) or not len(b):
                continue
            # direction consistent across wells?
            consistent = bool(a.max() < b.min() or b.max() < a.min())
            rows.append(dict(model_id=key, kind=c["kind"], session=c["session"],
                             group_a=c["group_a"], group_b=c["group_b"],
                             cluster=cl, n_wells_a=len(a), n_wells_b=len(b),
                             mean_a=float(a.mean()), mean_b=float(b.mean()),
                             difference=float(b.mean() - a.mean()),
                             sd_a=float(a.std(ddof=1)) if len(a) > 1 else np.nan,
                             sd_b=float(b.std(ddof=1)) if len(b) > 1 else np.nan,
                             js_distance=bio.js_distance(
                                 W.loc[A].mean().to_numpy(), W.loc[B].mean().to_numpy()),
                             direction_consistent_across_wells=consistent))
CD = pd.DataFrame(rows)
CD.to_csv(P("biological", "contrast_prevalence_differences.csv"), index=False)
if len(CD):
    strong = CD[(CD.direction_consistent_across_wells) & (CD.difference.abs() > 0.10)]
    strong.to_csv(P("biological", "contrasts_consistent_and_large.csv"), index=False)
    pr.note(f"\n{len(strong)} (model, contrast, cluster) combinations show a "
            f"prevalence difference > 0.10 with non-overlapping well ranges")
    if len(strong):
        pr.note(strong.nlargest(15, "difference", keep="all")[
            ["model_id", "kind", "group_a", "group_b", "cluster",
             "mean_a", "mean_b", "difference", "n_wells_a", "n_wells_b"]]
            .round(3).to_string(index=False))
pr.step("biological contrasts")


# =====================================================================
# Stage 6.7 - continuous-feature analysis (independent of clustering)
# =====================================================================
CONT = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
        "asymmetry_wagner", "displacement_autocorr_normalized",
        "trajectory_complexity_index"] + [f"time_frac_{s}" for s in STATES] + \
       ["switching_rate_per_s", "longest_run_fraction",
        "half_mobility_change_normalized"]
CONT = [c for c in CONT if c in X.columns]
CX = X[CONT].join(META[["well_id", "cell_condition", "condition", "cell_line",
                        "session", "replicate", "is_multistate"]])
wl = CX.groupby("well_id")[CONT].median()
wl.to_csv(P("interpretation", "continuous_well_medians.csv"))
wl_mean = CX.groupby("well_id")[CONT].mean()
wl_mean.to_csv(P("interpretation", "continuous_well_means.csv"))

rows = []
w_cond = design.reindex(wl.index)["cell_condition"]
for c in CONT:
    for cond, g in wl[c].groupby(w_cond):
        rows.append(dict(descriptor=c, condition=cond, n_wells=len(g),
                         mean_of_well_medians=float(g.mean()),
                         sd_between_wells=float(g.std(ddof=1)) if len(g) > 1 else np.nan,
                         min=float(g.min()), max=float(g.max())))
pd.DataFrame(rows).to_csv(P("interpretation", "continuous_by_condition.csv"),
                          index=False)

# well-level effect sizes: between-condition vs between-well-within-condition
rows = []
for c in CONT:
    v = wl[c].dropna()
    cond = w_cond.reindex(v.index)
    groups = [v[cond == k].to_numpy() for k in cond.unique() if (cond == k).sum() > 1]
    between = float(np.var([v[cond == k].mean() for k in cond.unique()], ddof=1))
    within = float(np.mean([np.var(g, ddof=1) for g in groups])) if groups else np.nan
    try:
        H = kruskal(*[v[cond == k].to_numpy() for k in cond.unique()
                      if (cond == k).sum() > 0])
        eps2 = (H.statistic - len(cond.unique()) + 1) / (len(v) - len(cond.unique()))
    except Exception:
        H, eps2 = None, np.nan
    rows.append(dict(descriptor=c, n_wells=len(v),
                     between_condition_variance=between,
                     within_condition_variance=within,
                     variance_ratio=between / within if within and within > 0 else np.nan,
                     kruskal_epsilon_squared_well_level=float(eps2),
                     note="well-level; 23 wells, treat as exploratory"))
CV = pd.DataFrame(rows)
CV.to_csv(P("interpretation", "continuous_effect_sizes.csv"), index=False)
pr.note("\ncontinuous descriptors ranked by between-/within-condition "
        "variance ratio at the WELL level:\n"
        + CV.nlargest(len(CV), "variance_ratio")[
            ["descriptor", "n_wells", "variance_ratio",
             "kruskal_epsilon_squared_well_level"]].round(3).to_string(index=False))

# D1 vs D2 on continuous descriptors
rows = []
cd = design.reindex(wl.index)
cal = cd[cd.cell_line.astype(str).str.startswith("Calu")]
for c in CONT:
    for cond, g in cal.groupby("condition"):
        a = wl.loc[g[g.replicate == "D1"].index, c].dropna()
        b = wl.loc[g[g.replicate == "D2"].index, c].dropna()
        if not len(a) or not len(b):
            continue
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        rows.append(dict(descriptor=c, condition=cond,
                         D1_mean=float(a.mean()), D2_mean=float(b.mean()),
                         difference=float(b.mean() - a.mean()),
                         relative_difference=float((b.mean() - a.mean()) /
                                                   a.mean()) if a.mean() else np.nan,
                         n_wells_D1=len(a), n_wells_D2=len(b),
                         standardised_difference=float((b.mean() - a.mean()) / pooled)
                         if pooled and np.isfinite(pooled) and pooled > 0 else np.nan))
D12C = pd.DataFrame(rows)
D12C.to_csv(P("interpretation", "continuous_d1_vs_d2.csv"), index=False)
pr.note("\nlargest Calu-3 D1/D2 discrepancies in continuous descriptors:\n"
        + D12C.reindex(D12C.relative_difference.abs().sort_values(
            ascending=False).index).head(12)[
            ["descriptor", "condition", "D1_mean", "D2_mean",
             "relative_difference"]].round(4).to_string(index=False))
pr.step("continuous-feature analysis")


# =====================================================================
# Stage 6 / 13 - descriptive technical characterisation
# =====================================================================
TECH = {
    "acquisition_parameter": ["frame_interval_s"],
    "tracking_quality": ["gap_fraction", "n_gap_events", "max_consec_missing",
                         "bad_window_fraction", "max_local_gap_density"],
    "observation_history": ["duration_s", "n_spots", "n_lag1_pairs",
                            "n_valid_triplets"],
    "motion_derived_diagnostic": ["msd_logfit_r2"],
    "localisation_quality": [c for c in QC.columns if c.startswith("spot_")],
}
flat = [(c, k) for k, v in TECH.items() for c in v if c in QC.columns]
rows = []
for key in EVAL.model_id:
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    a = lab[lab != -1]
    if a.nunique() < 2:
        continue
    for c, kind in flat:
        v = QC.loc[a.index, c]
        ok = v.notna() & np.isfinite(v)
        if ok.sum() < 100:
            continue
        groups = [v[ok][a[ok] == g].to_numpy() for g in a[ok].unique()]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2 or np.unique(np.concatenate(groups)).size < 2:
            # a constant covariate (e.g. a fixed detection radius) carries no
            # information about cluster membership; recorded as exactly zero
            rows.append(dict(model_id=key, variable=c, category=kind,
                             epsilon_squared=0.0, n=int(ok.sum()),
                             note="covariate constant across the population"))
            continue
        try:
            H = kruskal(*groups)
        except ValueError:
            rows.append(dict(model_id=key, variable=c, category=kind,
                             epsilon_squared=np.nan, n=int(ok.sum()),
                             note="Kruskal undefined"))
            continue
        k_ = len(groups)
        rows.append(dict(model_id=key, variable=c, category=kind,
                         epsilon_squared=float((H.statistic - k_ + 1) /
                                               (ok.sum() - k_)),
                         n=int(ok.sum()), note=""))
TC = pd.DataFrame(rows)
TC.to_csv(P("interpretation", "technical_associations.csv"), index=False)
if len(TC):
    summ = (TC.groupby(["category", "variable"]).epsilon_squared
            .agg(["median", "max", "count"]).sort_values("median", ascending=False))
    summ.to_csv(P("interpretation", "technical_associations_summary.csv"))
    pr.note("\ntechnical association (Kruskal epsilon-squared) across valid models:\n"
            + summ.round(4).to_string())

# do technical variables differ between Calu-3 D1 and D2?
rows = []
for c, kind in flat:
    v = QC[c]
    for cond, g in design[design.cell_line.astype(str).str.startswith("Calu")].groupby("condition"):
        for rep_ in ["D1", "D2"]:
            wells = g[g.replicate == rep_].index
            idx = META.index[META.well_id.isin(wells)]
            vv = v.reindex(idx).dropna()
            if len(vv):
                rows.append(dict(variable=c, category=kind, condition=cond,
                                 replicate=rep_, n=len(vv),
                                 median=float(vv.median()), mean=float(vv.mean())))
TD = pd.DataFrame(rows)
if len(TD):
    piv = TD.pivot_table(index=["category", "variable", "condition"],
                         columns="replicate", values="median")
    piv["relative_difference_D2_vs_D1"] = (piv.get("D2") - piv.get("D1")) / piv.get("D1")
    piv.to_csv(P("interpretation", "technical_d1_vs_d2.csv"))
    big = piv.reindex(piv.relative_difference_D2_vs_D1.abs()
                      .sort_values(ascending=False).index).head(12)
    pr.note("\ntechnical variables differing most between Calu-3 D1 and D2:\n"
            + big.round(4).to_string())
pr.step("technical characterisation")


# =====================================================================
# Stage 12 - physical cluster characterisation for every valid model
# =====================================================================
PROFILE_COLS = CONT + ["n_transitions", "n_distinct_states", "C100"]
rows = []
for key in EVAL.model_id:
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    cat = lab.astype(object).where(lab != -1, bio.NOISE).astype(str)
    src = pd.concat([X, SUP[[c for c in SUP.columns if c not in X.columns]],
                     QC[[c for c in QC.columns if c not in X.columns
                         and c not in SUP.columns]]], axis=1).loc[lab.index]
    use = [c for c in PROFILE_COLS + ["duration_s", "n_spots", "msd_logfit_r2",
                                      "gap_fraction"] if c in src.columns]
    g = src[use].groupby(cat)
    prof = pd.concat([g.median().add_suffix("__median"),
                      g.mean().add_suffix("__mean"),
                      g.std(ddof=1).add_suffix("__sd"),
                      g.quantile(.25).add_suffix("__q25"),
                      g.quantile(.75).add_suffix("__q75"),
                      g.count().add_suffix("__n")], axis=1)
    prof.insert(0, "model_id", key)
    prof = prof.reset_index().rename(columns={"index": "cluster"})
    # state and temporal characterisation
    occ = X.loc[lab.index, [f"time_frac_{s}" for s in STATES]].groupby(cat).mean()
    extra = pd.DataFrame({
        "pct_multistate": 100 * META.loc[lab.index, "is_multistate"].groupby(cat).mean(),
        "modal_dominant_state": META.loc[lab.index, "dominant_state"].groupby(cat)
            .agg(lambda s: s.mode().iat[0] if len(s.mode()) else ""),
        "modal_occupied_state_set": META.loc[lab.index, "occupied_state_set"]
            .groupby(cat).agg(lambda s: s.mode().iat[0] if len(s.mode()) else ""),
        "modal_state_sequence": SUP.loc[lab.index, "state_sequence"].groupby(cat)
            .agg(lambda s: s.mode().iat[0] if len(s.mode()) else ""),
        "mean_n_transitions": SUP.loc[lab.index, "n_transitions"].groupby(cat).mean(),
    }).join(occ.add_prefix("mean_"))
    prof = prof.merge(extra.reset_index().rename(columns={"index": "cluster"}),
                      on="cluster", how="left")
    rows.append(prof)
if rows:
    PROF = pd.concat(rows, ignore_index=True)
    PROF.to_csv(P("interpretation", "cluster_physical_profiles.csv"), index=False)
    pr.note(f"physical profiles written for {PROF.model_id.nunique()} models, "
            f"{len(PROF)} clusters")
pr.step("physical cluster profiles")


# =====================================================================
# rare and condition-enriched clusters
# =====================================================================
if enr_all:
    E = pd.concat(enr_all, ignore_index=True)
    u = E.drop_duplicates(["model_id", "cluster"]).copy()
    tot = MASTER.set_index("model_id").n_points
    u["global_prevalence_of_model"] = u.global_n / u.model_id.map(tot)
    rare = u[(u.global_prevalence_of_model < 0.01) & (u.cluster != bio.NOISE)]
    rare = rare.sort_values("global_prevalence_of_model")
    rare.to_csv(P("biological", "rare_clusters.csv"), index=False)
    pr.note(f"\n{len(rare)} rare clusters (<1% of their model's population); "
            f"{int((rare.max_single_movie_share > 0.5).sum())} are carried "
            f">50% by a single movie and are flagged")
    strong_enr = E[(E.enrichment_ratio > 2) & (E.n_wells_with_cluster >= 2) &
                   (E.n_in_condition >= 30)]
    strong_enr.to_csv(P("biological", "condition_enriched_clusters.csv"), index=False)
    pr.note(f"{len(strong_enr)} (model, cluster, condition) combinations are "
            f"enriched >2x with >=2 contributing wells and >=30 trajectories")
pr.step("rare and enriched clusters")

# ---------------------------------------------------- master table update
M2 = MASTER.merge(REP.drop(columns=[c for c in REP.columns
                                    if c in MASTER.columns and c != "model_id"]),
                  on="model_id", how="left")
if len(SIL):
    M2 = M2.merge(SIL[["model_id", "silhouette_population_weighted",
                       "silhouette_equal_cluster_weighted",
                       "n_clusters_fully_evaluated", "max_se_cluster_mean"]],
                  on="model_id", how="left")
if len(TC):
    w = (TC.pivot_table(index="model_id", columns="variable",
                        values="epsilon_squared")
         .add_prefix("eps2_").reset_index())
    M2 = M2.merge(w, on="model_id", how="left")
# agreement with the DC-MSS summaries, separately for single- and multi-state
from sklearn.metrics import adjusted_rand_score as ari
rows = []
for key in EVAL.model_id:
    lp = OUT / "clustering" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    ms = META.loc[lab.index]
    rec = dict(model_id=key)
    for name, v in [("dominant_state", ms.dominant_state),
                    ("occupied_state_set", ms.occupied_state_set),
                    ("is_multistate", ms.is_multistate)]:
        rec[f"ari_{name}"] = float(ari(v.astype(str), lab.astype(str)))
    for strat, sel_ in [("single", ms.is_multistate == 0),
                        ("multi", ms.is_multistate == 1)]:
        idx = ms.index[sel_]
        if len(idx) > 50 and lab.loc[idx].nunique() > 1:
            rec[f"ari_dominant_state_{strat}"] = float(
                ari(ms.loc[idx, "dominant_state"].astype(str),
                    lab.loc[idx].astype(str)))
            rec[f"ari_first_final_{strat}"] = float(
                ari(SUP.loc[idx, "first_final_state"].astype(str),
                    lab.loc[idx].astype(str)))
    rows.append(rec)
AG = pd.DataFrame(rows)
AG.to_csv(P("biological", "agreement_with_dcmss.csv"), index=False)
M2 = M2.merge(AG, on="model_id", how="left")
M2.to_csv(P("clustering", "model_comparison_master.csv"), index=False)
pr.note(f"\nmaster comparison table updated: {M2.shape[0]} models x "
        f"{M2.shape[1]} fields -> {P('clustering','model_comparison_master.csv')}")
pr.step("master table")
pr.finish(str(OUT))
