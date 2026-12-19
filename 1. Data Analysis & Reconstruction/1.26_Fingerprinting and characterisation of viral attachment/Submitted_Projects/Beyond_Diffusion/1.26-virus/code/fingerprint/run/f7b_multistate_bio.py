"""Completes the biological/repeatability outputs for the multi-state grid.

Stage 5 saved, for every multi-state partition, the cluster assignments, the
conditional and unconditional prevalence tables and the separation ratios, but
it did not write the per-model well-level prevalence vectors, the pairwise
well-distance breakdown by comparison type (A/B/C/D) or the Calu-3 D1 vs D2
tables. Those are exactly the outputs the global grid stores, and they are what
the repeatability discussion is based on, so the multi-state models were not
explorable on the same footing.

This script reads the ALREADY SAVED multi-state cluster assignments and
recomputes only the biological summaries. No model is refitted, no
preprocessing or PCA is repeated, and no new clustering configuration is
introduced. Outputs are written next to the Stage 5 results.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull import bio, ckpt
from vfpfull.config import OUT, P, ensure_out

ensure_out()
LOG = OUT / "logs" / "stage7b_multistate_bio.txt"
LOG.write_text("", encoding="utf-8")

F = OUT / "features"
META = pd.read_parquet(F / "trajectory_metadata.parquet")
MM = META.loc[META.index[META.is_multistate == 1]]
design = bio.well_design(MM)

MASTER = pd.read_csv(OUT / "multistate" / "multistate_model_comparison.csv")
EVAL = MASTER[MASTER.get("screening_status", "") != "invalid_or_failed"].copy()

pr = ckpt.Progress("Stage 7b - multi-state biological outputs", len(EVAL), LOG)
pr.note(f"multi-state population: {len(MM):,} trajectories, "
        f"{MM.well_id.nunique()} wells, {MM.session.nunique()} sessions")
pr.note(f"{len(EVAL)} of {len(MASTER)} multi-state partitions to summarise "
        "(cluster assignments are read from disk; nothing is refitted)")

rep_rows, d12_all, dist_all, cond_all, enr_all = [], [], [], [], []
skipped = []

for r in EVAL.to_dict("records"):
    key = r["model_id"]
    lp = OUT / "multistate" / "labels" / f"{key}.parquet"
    if not lp.exists():
        skipped.append(key)
        pr.step(key, extra="no saved labels - skipped")
        continue

    lab = pd.read_parquet(lp)["cluster"]
    ms = MM.loc[lab.index]
    dg = design.reindex(sorted(set(ms.well_id.astype(str))))

    W = bio.well_vectors(lab, ms)
    dgW = design.reindex(W.index)
    Pw = bio.pairwise_well_distances(W, dgW)
    sep = bio.separation_ratio(Pw)
    summ = bio.repeatability_summary(Pw)
    d12 = bio.d1_d2_repeatability(W, dgW)
    cond = bio.condition_summary(W, dgW)
    enr = bio.cluster_enrichment(lab, ms)

    # per-model tables, same file naming as the global grid so the explorer
    # notebook and the consolidated table can find them
    W.to_csv(P("multistate", "prevalence", f"{key}_well_vectors.csv"))
    d12w = d12.copy()
    if len(d12w):
        d12w.insert(0, "model_id", key)
    d12w.to_csv(P("multistate", "prevalence", f"{key}_d1_d2.csv"), index=False)

    for df, store in ((d12, d12_all), (enr, enr_all), (cond, cond_all)):
        if len(df):
            df = df.copy()
            df.insert(0, "model_id", key)
            store.append(df)
    d = Pw.copy()
    d.insert(0, "model_id", key)
    dist_all.append(d[["model_id", "comparison", "distance"]])

    s = summ.set_index("comparison")["mean"].to_dict()
    rep_rows.append(dict(
        model_id=key, representation=r.get("representation"),
        algorithm=r.get("algorithm"), k=r.get("k"),
        n_clusters=r.get("n_clusters"), silhouette=r.get("silhouette"),
        screening_status=r.get("screening_status"), **sep,
        mean_A_within_cond_within_session=s.get("A_within_condition_within_session", np.nan),
        mean_B_within_cond_between_session=s.get("B_within_condition_between_session", np.nan),
        mean_C_between_cond_within_session=s.get("C_between_condition_within_session", np.nan),
        mean_D_between_cond_between_session=s.get("D_between_condition_between_session", np.nan),
        d1d2_mean_centroid_distance=float(d12.centroid_distance_D1_D2.mean()) if len(d12) else np.nan,
        d1d2_max_centroid_distance=float(d12.centroid_distance_D1_D2.max()) if len(d12) else np.nan,
        between_well_sd_mean=float(W.std(axis=0, ddof=1).mean()),
        n_rare_clusters=int((enr.drop_duplicates("cluster").global_n / len(lab) < .01).sum()),
        max_single_movie_share=float(enr.max_single_movie_share.max())))

    pr.step(key, extra=(f"{r.get('n_clusters')} clusters, "
                        f"R={sep['R_overall']:.2f}, "
                        f"A={s.get('A_within_condition_within_session', float('nan')):.3f}, "
                        f"B={s.get('B_within_condition_between_session', float('nan')):.3f}"))

REP = pd.DataFrame(rep_rows)
REP.to_csv(P("multistate", "repeatability_by_model.csv"), index=False)
for name, store in (("d1_d2_by_model", d12_all),
                    ("cluster_enrichment", enr_all),
                    ("condition_prevalence_equal_well", cond_all),
                    ("well_distances", dist_all)):
    if store:
        pd.concat(store, ignore_index=True).to_csv(
            P("multistate", f"{name}.csv"), index=False)

if skipped:
    pr.note(f"\n{len(skipped)} partitions had no saved labels: {skipped[:10]}")

cols = ["model_id", "n_clusters", "silhouette",
        "mean_A_within_cond_within_session",
        "mean_B_within_cond_between_session",
        "mean_C_between_cond_within_session",
        "R_within_session", "R_overall", "d1d2_mean_centroid_distance"]
cols = [c for c in cols if c in REP.columns]
if len(REP):
    pr.note("\nmulti-state models, highest within-session separation ratio "
            "(descriptive only, not a significance test):\n"
            + REP.nlargest(12, "R_within_session")[cols].round(3).to_string(index=False))
    pr.note("\nB (within condition, between session) vs A (within condition, "
            "within session), multi-state grid:\n"
            f"  median A = {REP.mean_A_within_cond_within_session.median():.3f}\n"
            f"  median B = {REP.mean_B_within_cond_between_session.median():.3f}\n"
            f"  median B/A = "
            f"{(REP.mean_B_within_cond_between_session / REP.mean_A_within_cond_within_session).median():.2f}")

pr.finish()
print(f"\nwrote {OUT / 'multistate' / 'repeatability_by_model.csv'}")
print(f"wrote per-model _well_vectors.csv and _d1_d2.csv for {len(REP)} models "
      f"to {OUT / 'multistate' / 'prevalence'}")
