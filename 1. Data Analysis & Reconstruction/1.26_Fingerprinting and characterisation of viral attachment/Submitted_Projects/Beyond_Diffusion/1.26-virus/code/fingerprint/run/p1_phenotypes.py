"""Branch B - cluster-specific biological phenotype discovery.

Reusable driver. It takes a clustering output directory, builds the population
description from that directory's own metadata, and evaluates every saved
partition in it. Nothing is refitted; no descriptor, preprocessing or PCA is
recomputed; no movie is removed from any dataset.

    python run/p1_phenotypes.py --dataset full
    python run/p1_phenotypes.py --dataset s24
    python run/p1_phenotypes.py --dataset s24 --resume

Outputs go to <clustering output dir>/phenotype_discovery/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phen import config as PC
from phen import contrasts as PX
from phen import core, profiles, rank
from vfpfull.ckpt import Progress

DATASETS = {
    "full": (PC.CLEANED / "feature_clustering_full_primary_v1", "full_dataset"),
    "s24": (PC.CLEANED / "feature_clustering_S24_primary_v1", "S24_Calu3"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=sorted(DATASETS),
                help="which TRAINING population's models to evaluate")
ap.add_argument("--eval-population", default=None, choices=sorted(DATASETS),
                help="restrict the EVALUATION population to this population's "
                     "trajectories; required for comparing model families "
                     "fitted on different populations on equal terms")
ap.add_argument("--resume", action="store_true",
                help="reuse per-model checkpoints already on disk")
args = ap.parse_args()

OUT_DIR, NAME = DATASETS[args.dataset]
EVAL = args.eval_population
PH = OUT_DIR / ("phenotype_discovery" if not EVAL or EVAL == args.dataset
                else f"phenotype_discovery_eval_{EVAL}")
for d in ("tables", "logs", "_checkpoints"):
    (PH / d).mkdir(parents=True, exist_ok=True)
CK = PH / "_checkpoints"
LOG = PH / "logs" / "phenotype_discovery.txt"
if not args.resume:
    LOG.write_text("", encoding="utf-8")


def T(name):
    return PH / "tables" / name


# ===================================================================== setup
ds = core.build_dataset(OUT_DIR, NAME)
SRC = profiles.load_feature_sources(OUT_DIR)
EVAL_NOTE = ""
if EVAL and EVAL != args.dataset:
    # Same fitted models, evaluated only on the other population's
    # trajectories. This is what makes two model families fitted on different
    # populations comparable: the evaluation population is then identical and
    # any difference is attributable to the training population, not to the
    # trajectories the metrics were measured on.
    other_dir, other_name = DATASETS[EVAL]
    keep = pd.read_parquet(other_dir / "features"
                           / "trajectory_metadata.parquet").index
    idx = ds.meta.index.intersection(keep)
    ds = core.Dataset(name=f"{NAME}_evaluated_on_{other_name}",
                      out_dir=OUT_DIR,
                      meta=ds.meta.loc[idx],
                      movies=ds.movies.loc[
                          sorted(set(ds.meta.loc[idx, "movie_id"]))],
                      master=ds.master)
    ds.movies["n_traj_population"] = ds.meta.groupby("movie_id").size()
    ds.movies["n_multistate_population"] = (
        ds.meta.assign(_m=ds.meta.is_multistate.astype(bool))
        .groupby("movie_id")._m.sum())
    EVAL_NOTE = (f"EVALUATION POPULATION RESTRICTED to the {other_name} "
                 f"trajectories ({len(idx):,} of the training population's "
                 f"{len(keep):,}). The models themselves are unchanged and "
                 f"were fitted on the full {NAME} population.")

MODELS = ds.master
pr = Progress(f"Branch B - phenotype discovery [{ds.name}]", len(MODELS) + 6, LOG)
if EVAL_NOTE:
    pr.note(EVAL_NOTE)
pr.note(f"population  : {ds.n_traj:,} trajectories, {len(ds.movies)} movies, "
        f"{ds.movies.well_id.nunique()} wells, "
        f"{ds.movies.session.nunique()} sessions")
pr.note(f"models      : {len(MODELS)} saved partitions "
        f"({(MODELS.analysis == 'global').sum()} global, "
        f"{(MODELS.analysis == 'multi_state').sum()} multi-state)")
pr.note(f"outputs     : {PH}")

CONDS = sorted(ds.movies.cell_condition.astype(str).unique())
ACTIVE = [(n, a, b, f) for n, a, b, f in PC.CONTRASTS if a in CONDS and b in CONDS]
SKIPPED = [(n, a, b) for n, a, b, _ in PC.CONTRASTS if a not in CONDS or b not in CONDS]
pr.note(f"\nconditions present: {len(CONDS)}\n  " + "\n  ".join(CONDS))
pr.note(f"\ncontrasts evaluated: {len(ACTIVE)} of {len(PC.CONTRASTS)}")
if SKIPPED:
    pr.note("structurally UNAVAILABLE in this population (reported as missing, "
            "never as zero):\n  "
            + "\n  ".join(f"{n}: needs {a} and {b}" for n, a, b in SKIPPED))

# regime plans, computed once (they depend only on the movie metadata)
PLANS = {n: PX.regimes_for(ds.movies, a, b) for n, a, b, _ in ACTIVE}
DAYS = {n: PX.day_pairs(ds.movies, a, b) for n, a, b, _ in ACTIVE}
FAMILY = {n: f for n, _a, _b, f in ACTIVE}
ACQ_SETS = PX.acquisition_sensitivity_sets(ds.movies)
pr.note("\nacquisition-sensitivity reference (within-D1 Wuhan, S33 vs S24; "
        "exploratory - confounded with imaging order and acquisition window):")
for s in ACQ_SETS:
    pr.note(f"  {s['scope']}: {len(s['ids_a'])} x {s['setting_a']} movies vs "
            f"{len(s['ids_b'])} x {s['setting_b']} movies")

plan_rows = []
for n, plans in PLANS.items():
    for p in plans:
        plan_rows.append({"contrast": n, "family": FAMILY[n], "regime": p["regime"],
                          "n_movies_A": len(p["ids_a"]), "n_movies_B": len(p["ids_b"]),
                          "settings_A": p["settings_a"], "settings_B": p["settings_b"],
                          "strata_used": p["strata_used"], "note": p["regime_note"]})
PLANTAB = pd.DataFrame(plan_rows)
PLANTAB.to_csv(T("comparison_plan.csv"), index=False)
pr.note("\ncomparison plan (movies per side):\n"
        + PLANTAB.pivot_table(index="contrast", columns="regime",
                              values="n_movies_A", aggfunc="first",
                              fill_value=0).to_string())
pr.step("setup")


# ============================================================== per model
def evaluate(row) -> dict:
    mc = core.load_model(row, ds)
    res = {}
    res["support"] = core.support_table(mc, ds)
    prev = [core.prevalence_table(mc, ds, by) for by in PC.GROUPINGS]
    prev = [p for p in prev if len(p)]
    res["prevalence"] = pd.concat(prev, ignore_index=True) if prev else pd.DataFrame()

    cons, repro = [], []
    for name, plans in PLANS.items():
        for p in plans:
            t = core.contrast_table(
                mc, ds, p["ids_a"], p["ids_b"], name,
                extra={"regime": p["regime"], "family": FAMILY[name],
                       "strata_used": p["strata_used"],
                       "regime_note": p["regime_note"]})
            cons.append(t)
        # day reproducibility in BOTH variants: acquisition matched (may not
        # exist) and unrestricted (exists, but a consistent direction is then
        # not evidence of acquisition robustness)
        for variant, dp in DAYS[name].items():
            t1 = core.contrast_table(mc, ds, dp["D1"]["ids_a"], dp["D1"]["ids_b"],
                                     name, extra={"regime": f"D1_{variant}"})
            t2 = core.contrast_table(mc, ds, dp["D2"]["ids_a"], dp["D2"]["ids_b"],
                                     name, extra={"regime": f"D2_{variant}"})
            r = core.day_reproducibility(t1, t2, name, mc.model_id, mc.analysis,
                                         PC.MIN_CONTRAST_VECTOR_NORM)
            if len(r):
                r["day_regime"] = variant
                repro.append(r)
    res["contrasts"] = pd.concat(cons, ignore_index=True) if cons else pd.DataFrame()
    res["repro"] = pd.concat(repro, ignore_index=True) if repro else pd.DataFrame()

    aq = []
    for s in ACQ_SETS:
        t = core.contrast_table(mc, ds, s["ids_a"], s["ids_b"],
                                "acquisition_S33_vs_S24",
                                extra={"regime": "within_D1_same_well",
                                       "scope": s["scope"],
                                       "family": "acquisition_sensitivity",
                                       "strata_used": "",
                                       "regime_note": s["confounding"]})
        aq.append(t)
    res["acq"] = pd.concat(aq, ignore_index=True) if aq else pd.DataFrame()

    lab = pd.read_parquet(row.labels_path)["cluster"]
    lab = lab.reindex(lab.index.intersection(ds.meta.index))
    res["profile"] = profiles.cluster_profile(row.model_id, row.analysis, lab, SRC)
    return res


BLOCKS = ["support", "prevalence", "contrasts", "repro", "acq", "profile"]
store = {b: [] for b in BLOCKS}
t0 = time.time()
for row in MODELS.itertuples(index=False):
    ckf = CK / f"{row.model_id}.parquet"
    done = {}
    if args.resume and ckf.exists():
        for b in BLOCKS:
            p = CK / f"{row.model_id}__{b}.parquet"
            if p.exists():
                done[b] = pd.read_parquet(p)
    if len(done) == len(BLOCKS):
        for b in BLOCKS:
            store[b].append(done[b])
        pr.step(row.model_id, extra="cached")
        continue
    try:
        res = evaluate(row)
    except Exception as exc:
        pr.step(row.model_id, failed=True, extra=f"FAILED {type(exc).__name__}: {exc}")
        continue
    for b in BLOCKS:
        d = res[b]
        if len(d):
            d.to_parquet(CK / f"{row.model_id}__{b}.parquet")
            store[b].append(d)
    pd.DataFrame([{"model_id": row.model_id, "done": True}]).to_parquet(ckf)
    pr.step(row.model_id,
            extra=f"{len(res['support'])} clusters, "
                  f"{len(res['contrasts'])} contrast rows")

SUP = pd.concat(store["support"], ignore_index=True)
PREV = pd.concat(store["prevalence"], ignore_index=True)
CON = pd.concat(store["contrasts"], ignore_index=True)
REP = pd.concat(store["repro"], ignore_index=True) if store["repro"] else pd.DataFrame()
ACQ = pd.concat(store["acq"], ignore_index=True)
PROF = pd.concat(store["profile"], ignore_index=True)
pr.note(f"\naggregated: {len(SUP):,} clusters, {len(PREV):,} prevalence rows, "
        f"{len(CON):,} contrast rows, {len(REP):,} reproducibility rows, "
        f"{len(PROF):,} profile rows   [{(time.time()-t0)/60:.1f} min]")

# ------------------------------------------------------------------ writing
SUP.to_csv(T("cluster_support.csv"), index=False)
PROF.to_csv(T("cluster_profiles.csv"), index=False)
heavy = PREV.grouping.isin(PC.HEAVY_GROUPINGS)
PREV[heavy].to_parquet(T("cluster_prevalence_by_movie.parquet"))
PREV[~heavy].to_csv(T("cluster_prevalence.csv"), index=False)
CON.to_csv(T("cluster_biological_contrasts.csv"), index=False)
if len(REP):
    REP.to_csv(T("cluster_day_reproducibility.csv"), index=False)
ACQ.to_csv(T("cluster_acquisition_sensitivity.csv"), index=False)
pr.step("core tables written")

# ------------------------------------------------- rankings and categories
R = rank.prepare_ranking_inputs(CON, REP, ACQ, SUP)
# category 7 comes from the temporal profile, not from prevalence
tp = PROF.set_index(["model_id", "cluster"]).temporal_interaction_phenotype
k = pd.MultiIndex.from_frame(R[["model_id", "cluster"]])
R["temporal_interaction_phenotype"] = tp.reindex(k).fillna(False).to_numpy()
tq = PROF.set_index(["model_id", "cluster"]).technical_quality_flag
R["technical_quality_flag"] = tq.reindex(k).fillna(False).to_numpy()
R.to_csv(T("cluster_contrasts_with_objectives.csv"), index=False)

CAT = rank.categorise(R)
CAT["cat7_temporal_interaction"] = (
    CAT.passes_base_support & CAT.temporal_interaction_phenotype
    & (CAT.abs_diff_well_pp >= 3.0))
cats = rank.category_columns(CAT)
CAT["n_categories"] = CAT[cats].sum(axis=1)
CAT["categories"] = CAT[cats].apply(
    lambda r: "+".join(c for c in cats if r[c]), axis=1)
CAT.to_csv(T("candidate_categories.csv"), index=False)
pr.note("\ncandidates per category (regime = common_setting, support-filtered):\n"
        + CAT[cats].sum().to_string())
pr.step("categories")

KR = rank.build_rankings(R)
if len(KR):
    KR.to_csv(T("ranked_candidates.csv"), index=False)
    for name, g in KR.groupby("ranking"):
        g.to_csv(T(f"ranked_{name}.csv"), index=False)
    pr.note("\nPareto front 1 sizes per ranking and contrast:\n"
            + KR[KR.pareto_front == 1].pivot_table(
                index="contrast", columns="ranking", values="cluster",
                aggfunc="count", fill_value=0).to_string())
pr.step("rankings")

# -------------------------------------------------------- summary reporting
avail = CON.groupby(["contrast", "regime"]).agg(
    n_models=("model_id", "nunique"),
    n_available=("comparison_available", "sum"),
    n_support_ok=("group_support_ok", "sum"),
    n_fully_confounded=("fully_confounded_with_setting", "sum"),
    movies_A=("n_movies_A", "median"), movies_B=("n_movies_B", "median"),
    wells_A=("n_wells_A", "median"), wells_B=("n_wells_B", "median")).reset_index()
avail.to_csv(T("comparison_support_summary.csv"), index=False)

top = CAT[CAT.passes_base_support].nlargest(25, "abs_diff_well_pp")
cols = ["model_id", "analysis", "contrast", "cluster", "p_A_well_mean",
        "p_B_well_mean", "diff_well_pp", "frac_well_pairs_same_direction",
        "min_abs_delta_pp", "direction_agrees", "n_A", "n_B",
        "technical_quality_flag", "categories"]
pr.note("\nlargest equal-well-weighted absolute enrichments "
        "(common_setting regime, support-filtered):\n"
        + top[[c for c in cols if c in top.columns]].round(4).to_string(index=False))

if len(REP):
    rr = REP[REP.direction_agrees & REP.support_ok_D1 & REP.support_ok_D2]
    pr.note(f"\nclusters with a reproducible signed contrast on both days: "
            f"{len(rr):,} of {len(REP):,} evaluated "
            f"({rr.model_id.nunique()} models, {rr.contrast.nunique()} contrasts)")
    pr.note("\nby contrast:\n" + rr.groupby("contrast").agg(
        n_clusters=("cluster", "size"), n_models=("model_id", "nunique"),
        median_min_abs_delta_pp=("min_abs_delta_pp", "median"),
        max_min_abs_delta_pp=("min_abs_delta_pp", "max"),
        acq_matched=("acquisition_matched_both_days", "sum")).round(3).to_string())
pr.step("summaries")
pr.finish(str(PH / "tables"))
