"""Stage 1-2: multi-condition fingerprints and differentiation metrics.

One pass over every saved model of both families.  For each model the label
file is read once; for each evaluation population a single
crosstab(movie x cluster) is formed and every weighting, both multi-state
prevalence types, the condition fingerprint, the consistency measures and the
leave-one-movie-out sensitivity are derived from it.

Nothing is refitted.  No existing output is modified.

Usage:
    python run/c1_fingerprints.py [--resume] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from catalog import fingerprints as FP
from catalog import metrics as MT
from catalog.config import OUT, POPULATIONS, PRIMARY
from vfpfull.ckpt import Progress

ap = argparse.ArgumentParser()
ap.add_argument("--resume", action="store_true")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

TAB = OUT / "tables"
CK = OUT / "_checkpoints"
for d in (TAB, CK, OUT / "logs", OUT / "figures", OUT / "reports"):
    d.mkdir(parents=True, exist_ok=True)
LOG = OUT / "logs" / "c1_fingerprints.txt"
if not args.resume:
    LOG.write_text("", encoding="utf-8")

#: movie-level prevalence is persisted for these populations; for the others
#: the well-level table, the counts and the denominators are retained and the
#: movie level can be regenerated on demand from the saved labels.
KEEP_MOVIE = [PRIMARY, "P5_LLC_D1_S20_t0"]

INV = FP.model_inventory()
if args.limit:
    INV = INV.head(args.limit)
META = {fam: FP.load_meta(fam) for fam in INV.family.unique()}

pr = Progress("Catalogue 1/5 - multi-condition fingerprints", len(INV) + 3, LOG)
pr.note(f"models: {len(INV)}  ({INV.groupby(['family','analysis']).size().to_dict()})")

# report the design of every population once
rows = []
for pk in POPULATIONS:
    for fam, meta in META.items():
        d = FP.population_design(meta, pk)
        if d.empty:
            rows.append({"population": pk, "family": fam, "available": False})
            continue
        g = d.groupby("group").agg(movies=("movie_id", "nunique"),
                                   wells=("well_id", "nunique"),
                                   trajectories=("n_parent", "sum"),
                                   multistate=("n_multistate", "sum"))
        for grp, r in g.iterrows():
            rows.append({"population": pk, "family": fam, "available": True,
                         "group": grp, "movies": int(r.movies),
                         "wells": int(r.wells),
                         "trajectories": int(r.trajectories),
                         "multistate_trajectories": int(r.multistate),
                         "matched": POPULATIONS[pk]["matched"],
                         "label": POPULATIONS[pk]["label"],
                         "note": POPULATIONS[pk]["note"]})
DES = pd.DataFrame(rows)
DES.to_csv(TAB / "population_design.csv", index=False)
pr.note("\nEVALUATION POPULATIONS (family = S24 shown; FULL is identical in "
        "composition except that S24-fitted models cannot cover non-S24 "
        "populations)\n"
        + DES[(DES.family == "FULL") & DES.available.fillna(False)]
        .pivot_table(index=["population", "label", "matched"], columns="group",
                     values="movies", aggfunc="sum", fill_value=0).to_string())
pr.step("population design")


def ck_path(fam, mid, block):
    return CK / f"{fam}__{mid}__{block}.parquet"


def run_model(row) -> dict:
    fam, mid, analysis = row.family, row.model_id, row.analysis
    labels = FP.load_labels(row.labels_path)
    meta = META[fam]
    fps, wells, movies, elig = [], [], [], []
    for pk in POPULATIONS:
        n_shared, n_pop = FP.shared_trajectories(labels, meta, pk)
        elig.append({"family": fam, "model_id": mid, "analysis": analysis,
                     "population": pk, "n_shared_trajectories": n_shared,
                     "n_population_trajectories": n_pop,
                     "coverage": n_shared / n_pop if n_pop else np.nan})
        if n_shared == 0:
            continue
        f, w, m = FP.fingerprint_model(labels, meta, pk, analysis)
        if f.empty:
            continue
        for df in (f, w, m):
            df["family"] = fam
            df["model_id"] = mid
            df["analysis"] = analysis
            df["population"] = pk
        fps.append(f)
        wells.append(w)
        # the movie table is needed for consistency and leave-one-movie-out in
        # every population, but is only persisted for KEEP_MOVIE
        movies.append(m)
    if not fps:
        return {"fp": pd.DataFrame(), "well": pd.DataFrame(),
                "movie": pd.DataFrame(), "met": pd.DataFrame(),
                "ovr": pd.DataFrame(), "elig": pd.DataFrame(elig)}

    F = pd.concat(fps, ignore_index=True)
    W = pd.concat(wells, ignore_index=True)
    M = pd.concat(movies, ignore_index=True)

    met = MT.multi_condition_metrics(F)
    met = MT.consistency_and_loo(W, M, met)
    met = MT.support_flags(met)
    for c in ("representation", "algorithm", "k"):
        met[c] = getattr(row, c)
    ovr = MT.one_vs_rest_table(F)
    keep_m = M[M.population.isin(KEEP_MOVIE)] if len(M) else M
    return {"fp": F, "well": W, "movie": keep_m, "met": met, "ovr": ovr,
            "elig": pd.DataFrame(elig)}


BLOCKS = ["fp", "well", "movie", "met", "ovr", "elig"]
t0 = time.time()
for i, row in enumerate(INV.itertuples(index=False), start=1):
    done = all(ck_path(row.family, row.model_id, b).exists() for b in BLOCKS)
    if args.resume and done:
        pr.step(f"{row.family}/{row.model_id}", extra="cached")
        continue
    try:
        res = run_model(row)
    except Exception as exc:                                  # noqa: BLE001
        pr.step(f"{row.family}/{row.model_id}", failed=True, extra=str(exc)[:140])
        continue
    for b in BLOCKS:
        df = res[b]
        if df is None or df.empty:
            pd.DataFrame({"_empty": [True]}).to_parquet(
                ck_path(row.family, row.model_id, b))
        else:
            df.reset_index(drop=True).to_parquet(
                ck_path(row.family, row.model_id, b))
    n_cl = res["met"].cluster.nunique() if len(res["met"]) else 0
    pr.step(f"{row.family}/{row.model_id}",
            extra=f"{n_cl} clusters, {len(res['met'])} cluster-population rows")
pr.note(f"\nper-model pass complete in {(time.time()-t0)/60:.1f} min")


def collect(block) -> pd.DataFrame:
    out = []
    for row in INV.itertuples(index=False):
        p = ck_path(row.family, row.model_id, block)
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        if "_empty" in d.columns:
            continue
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


FPA = collect("fp")
WEL = collect("well")
MOV = collect("movie")
MET = collect("met")
OVR = collect("ovr")
ELI = collect("elig")

FPA.to_parquet(TAB / "condition_fingerprints.parquet")
WEL.to_parquet(TAB / "cluster_prevalence_by_well.parquet")
MOV.to_parquet(TAB / "cluster_prevalence_by_movie_primary.parquet")
OVR.to_parquet(TAB / "one_versus_rest_by_condition.parquet")
ELI.to_csv(TAB / "model_population_eligibility.csv", index=False)
MET.to_parquet(TAB / "cluster_multicondition_metrics.parquet")
MET[MET.population == PRIMARY].to_csv(
    TAB / "cluster_multicondition_metrics_primary.csv", index=False)

pr.note(f"\nfingerprint rows      {len(FPA):,}"
        f"\nwell prevalence rows  {len(WEL):,}"
        f"\nmovie rows (primary)  {len(MOV):,}"
        f"\none-vs-rest rows      {len(OVR):,}"
        f"\ncluster-population    {len(MET):,}"
        f"\nclusters in primary   {len(MET[MET.population == PRIMARY]):,}")
pr.step("collect")

# ---------------------------------------------- pattern reproducibility (T2)
rep = []
for a, b, matched in (
        (PRIMARY, "P4a_Calu3_D2_S24", True),
        (PRIMARY, "P3_Calu3_D2_all_settings", False),
        ("P2_Calu3_D1_S24_t0", "P4a_Calu3_D2_S24", True)):
    r = MT.pattern_reproducibility(MET, FPA, a, b, matched)
    if len(r):
        rep.append(r)
REP = pd.concat(rep, ignore_index=True) if rep else pd.DataFrame()
REP.to_csv(TAB / "pattern_reproducibility.csv", index=False)
if len(REP):
    pr.note("\nPATTERN REPRODUCIBILITY ACROSS DAYS (restricted to the "
            "conditions the two populations share)\n"
            + REP.groupby(["population_a", "population_b", "acquisition_matched",
                           "shared_conditions"]).agg(
                n=("cluster", "size"),
                median_cosine=("centered_pattern_cosine", "median"),
                frac_top_condition_agrees=("top_condition_agrees", "mean"),
                median_max_delta_pp=("max_abs_condition_delta_pp", "median")
            ).round(4).to_string())
pr.step("pattern reproducibility")

pr.note("\nNOTE. Observed zero prevalence is recorded as an observed zero and "
        "is never read as biological absence. Undefined variability is "
        "flagged, never replaced by zero.")
pr.finish(str(TAB))
