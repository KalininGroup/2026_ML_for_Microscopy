"""Stage 5 - separate clustering of the multi-state population.

A multi-state trajectory occupies at least two distinct ``class_final`` states
after adjacent segments with identical labels have been merged.

Preprocessing and PCA90 are refitted **inside** the multi-state population;
the global PCA is not reused.  Constant columns within the subgroup are
removed and recorded.

Grid (fixed)
    k-means  7 representations x k=2..10                        =  63
    GMM full 7 representations x k=2..10                        =  63
    HDBSCAN  {F3, F2+F3, F1+F2+F3} x 3 mcs x 2 ms               =  18
    targeted temporal {T, T+F2} x k-means k=2..10               =  18
    total                                                       = 162
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull import bio, ckpt, figs
from vfpfull.clust import (fit_gmm, fit_hdbscan, fit_kmeans, internal_metrics,
                           screening_status, silhouette_sample_index)
from vfpfull.config import (COMBINATIONS, HDBSCAN_MCS_FRACTIONS,
                            HDBSCAN_MIN_SAMPLES, K_RANGE, OUT, P, SEED,
                            SIL_SAMPLE_N, STATES, VARIANCE_TARGET, ensure_out)
from vfpfull.prep import Preprocessor, effective_rank, fit_pca

CK = OUT / "_checkpoints" / "multistate"
HDB_REPS = ["F3", "F2+F3", "F1+F2+F3"]
TEMP_REPS = ["T", "T+F2"]
GRID_TOTAL = 63 + 63 + 18 + 18

ensure_out()
LOG = OUT / "logs" / "stage5_multistate.txt"
LOG.write_text("", encoding="utf-8")

F = OUT / "features"
X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
               pd.read_parquet(F / "F2_primary.parquet"),
               pd.read_parquet(F / "F3_primary.parquet")], axis=1)
SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
META = pd.read_parquet(F / "trajectory_metadata.parquet")
XA = pd.concat([X, SUP[[c for c in SUP.columns if c not in X.columns]]], axis=1)

MS = META.index[META.is_multistate == 1]
MM = META.loc[MS]
design = bio.well_design(MM)

pr = ckpt.Progress("Stage 5/6 - Multi-state clustering", GRID_TOTAL, LOG)
pr.note(f"multi-state population: {len(MS):,} of {len(META):,} trajectories "
        f"({100*len(MS)/len(META):.2f}%)")

# ------------------------------------------------------ population report
rows = []
for by in ["cell_condition", "condition", "cell_line", "virus", "virus_state",
           "session", "well_id", "movie_id", "frame_interval_ms"]:
    if by not in META.columns:
        continue
    tot = META.groupby(META[by].astype(str)).size()
    ms = MM.groupby(MM[by].astype(str)).size().reindex(tot.index).fillna(0)
    for g in tot.index:
        rows.append(dict(grouping=by, group=g, n_total=int(tot[g]),
                         n_multistate=int(ms[g]),
                         pct_multistate=100 * ms[g] / tot[g]))
POP = pd.DataFrame(rows)
POP.to_csv(P("multistate", "multistate_population.csv"), index=False)
pr.note("multi-state prevalence by condition (this is itself a biological result):\n"
        + POP[POP.grouping == "cell_condition"]
        [["group", "n_total", "n_multistate", "pct_multistate"]]
        .round(2).to_string(index=False))

desc = pd.DataFrame({
    "occupied_state_set": MM.occupied_state_set.value_counts(),
    }).rename_axis("value").reset_index()
desc.to_csv(P("multistate", "occupied_state_sets.csv"), index=False)
sup_ms = SUP.loc[MS]
pd.DataFrame({
    "n_distinct_states": sup_ms.n_distinct_states.value_counts().sort_index(),
    "n_transitions": sup_ms.n_transitions.value_counts().sort_index(),
}).rename_axis("value").to_csv(P("multistate", "multistate_structure.csv"))
sup_ms[["n_distinct_states", "n_transitions", "n_state_runs"]].describe().to_csv(
    P("multistate", "multistate_structure_summary.csv"))
META.loc[MS, ["duration_s", "n_spots"]].describe().to_csv(
    P("multistate", "multistate_duration.csv"))

# ---------------------------------------------------------------- stage
avail_rows, const_rows, pca_rows, all_rows = [], [], [], []


def prepare(rep):
    pp = Preprocessor(rep, reduce=True, block_weighting=True)
    idx = pp.eligible_index(XA.loc[MS])
    if len(idx) < 50:
        return None
    D = pp.fit_transform(XA.loc[MS])
    const = [c for c in D.columns if float(D[c].std(ddof=0)) < 1e-12]
    for c in const:
        const_rows.append(dict(representation=rep, column=c,
                               reason="constant within the multi-state subgroup"))
    D = D.drop(columns=const)
    model, S, VT, ncomp = fit_pca(D, VARIANCE_TARGET, SEED)
    ev = model.explained_variance_ratio_
    pca_rows.append(dict(representation=rep, n_eligible=len(idx),
                         pct_of_multistate=100 * len(idx) / len(MS),
                         n_columns=D.shape[1], n_constant_removed=len(const),
                         n_components_90=ncomp, pc1_pct=100 * float(ev[0]),
                         effective_rank=effective_rank(model.explained_variance_),
                         dropped_by_redundancy=";".join(pp.removed) or "none"))
    avail_rows.append(dict(representation=rep, n_eligible=len(idx),
                           n_multistate=len(MS),
                           pct_eligible=100 * len(idx) / len(MS)))
    tag = rep.replace("+", "")
    S.to_parquet(P("multistate", f"scores_{tag}.parquet"))
    VT.to_csv(P("multistate", f"variance_{tag}.csv"), index=False)
    pd.DataFrame(model.components_[:ncomp].T, index=D.columns,
                 columns=S.columns).to_csv(P("multistate", f"loadings_{tag}.csv"))
    pp.report().to_csv(P("multistate", f"encoding_{tag}.csv"), index=False)
    return S


def run(rep, S, algo, cfg):
    key = f"ms__{rep}__{algo}__" + (
        f"k{cfg['k']}" if algo in ("kmeans", "gmm")
        else f"mcs{cfg['min_cluster_size']}_ms{cfg['min_samples']}")
    key = key.replace("+", "")
    mp = ckpt.job_path(CK, key)
    lp = OUT / "multistate" / "labels" / f"{key}.parquet"
    if mp.exists() and lp.exists():
        m = pd.read_parquet(mp).iloc[0].to_dict()
        all_rows.append(m)
        pr.step(key, extra="cached")
        return
    t0 = time.time()
    sample = silhouette_sample_index(S.index, SIL_SAMPLE_N, SEED)
    try:
        if algo == "kmeans":
            part = fit_kmeans(S, cfg["k"], SEED)
        elif algo == "gmm":
            part = fit_gmm(S, cfg["k"], SEED)
        else:
            part = fit_hdbscan(S, cfg["min_cluster_size"], cfg["min_samples"])
        m = internal_metrics(S, part, sample, SEED)
    except Exception as exc:
        pr.step(key, failed=True, extra=f"FAILED {type(exc).__name__}: {exc}")
        pd.DataFrame([dict(model_id=key, representation=rep, algorithm=algo,
                           population="multi_state", n_clusters=0,
                           error=f"{type(exc).__name__}: {exc}")]).to_parquet(mp)
        return
    status, reason = screening_status(m)
    m.update(model_id=key, representation=rep, algorithm=algo,
             population="multi_state", n_components=S.shape[1], pca_input="pca90",
             seconds=time.time() - t0, screening_status=status,
             screening_reason=reason, k=cfg.get("k", m["n_clusters"]),
             **{f"param_{k}": v for k, v in cfg.items()})
    lab = part.labels
    lab.to_frame().to_parquet(lp)

    mm = MM.loc[lab.index]
    prev = bio.prevalence_all(lab, mm)
    prev.insert(0, "model_id", key)
    prev.to_parquet(P("multistate", "prevalence", f"{key}.parquet"))
    W = bio.well_vectors(lab, mm)
    Pw = bio.pairwise_well_distances(W, design.reindex(W.index))
    sep = bio.separation_ratio(Pw)
    m.update({f"bio_{k}": v for k, v in sep.items()})
    # prevalence relative to ALL eligible trajectories of the condition,
    # not only the multi-state ones
    denom_all = META.groupby(META.cell_condition.astype(str)).size()
    cnt = (mm.assign(_c=lab.astype(str).values)
           .groupby(["cell_condition", "_c"]).size().rename("n").reset_index())
    cnt["denominator_all_eligible"] = cnt.cell_condition.map(denom_all)
    cnt["prevalence_of_all_eligible"] = cnt.n / cnt.denominator_all_eligible
    cnt.insert(0, "model_id", key)
    cnt.to_csv(P("multistate", "prevalence",
                 f"{key}_unconditional.csv"), index=False)

    # temporal added value: does the partition separate orderings?
    av = temporal_added_value(lab, mm)
    m.update(av)
    pd.DataFrame([m]).to_parquet(mp)
    all_rows.append(m)
    pr.step(key, extra=(f"{m['n_clusters']} clusters, "
                        f"sil {m.get('silhouette', np.nan):.3f}, {status}, "
                        f"ARI(seq)={av['ari_first_final']:.3f}"))


def temporal_added_value(lab, mm):
    """Agreement of the partition with state-set, ordering and transition
    structure.  Agreement with an *encoded* first/final state is not an
    independent discovery and is labelled as such."""
    from sklearn.metrics import adjusted_rand_score as ari
    s = SUP.loc[lab.index]
    out = {}
    for name, v in [("occupied_state_set", mm.occupied_state_set),
                    ("first_final", s.first_final_state),
                    ("state_sequence", s.state_sequence),
                    ("dominant_state", mm.dominant_state),
                    ("n_transitions_binned",
                     pd.cut(s.n_transitions, [0, 1, 2, 3, 5, 1e9],
                            labels=False, include_lowest=True))]:
        out[f"ari_{name if name != 'first_final' else 'first_final'}"] = float(
            ari(v.astype(str), lab.astype(str)))
    return out


# ----------------------------------------------------------- Batch A: k-means
pr.note(f"\n=== Batch A: k-means, {len(COMBINATIONS)} representations x "
        f"{len(K_RANGE)} values of k ===")
SCORES = {}
for rep in COMBINATIONS:
    S = prepare(rep)
    if S is None:
        pr.note(f"SKIP {rep}: fewer than 50 eligible multi-state trajectories")
        continue
    SCORES[rep] = S
    pr.note(f"--- {rep}: n={len(S):,}, PCA90={S.shape[1]} components")
    for k in K_RANGE:
        run(rep, S, "kmeans", dict(k=k))

# --------------------------------------------------------------- Batch B: GMM
pr.note(f"\n=== Batch B: full-covariance GMM ===")
for rep, S in SCORES.items():
    pr.note(f"--- {rep}")
    for k in K_RANGE:
        run(rep, S, "gmm", dict(k=k))

# ----------------------------------------------------------- Batch C: HDBSCAN
pr.note(f"\n=== Batch C: HDBSCAN on {HDB_REPS} ===")
for rep in HDB_REPS:
    S = SCORES.get(rep)
    if S is None:
        continue
    pr.note(f"--- {rep}")
    for frac in HDBSCAN_MCS_FRACTIONS:
        mcs = max(5, int(round(frac * len(S))))
        for ms in HDBSCAN_MIN_SAMPLES:
            run(rep, S, "hdbscan", dict(min_cluster_size=mcs, min_samples=ms,
                                        mcs_fraction=frac))

# ------------------------------------------- Batch D: targeted temporal rep
pr.note(f"\n=== Batch D: targeted supplementary temporal representation ===")
for rep in TEMP_REPS:
    S = prepare(rep)
    if S is None:
        pr.note(f"SKIP {rep}")
        continue
    SCORES[rep] = S
    pr.note(f"--- {rep}: n={len(S):,}, PCA90={S.shape[1]} components")
    for k in K_RANGE:
        run(rep, S, "kmeans", dict(k=k))

# ------------------------------------------------------------------ outputs
pd.DataFrame(pca_rows).to_csv(P("multistate", "pca_summary.csv"), index=False)
pd.DataFrame(const_rows).to_csv(P("multistate", "constant_columns_removed.csv"),
                                index=False)
pd.DataFrame(avail_rows).to_csv(P("multistate", "representation_availability.csv"),
                                index=False)
A = pd.DataFrame(all_rows).drop_duplicates("model_id")
A.to_csv(P("multistate", "multistate_model_comparison.csv"), index=False)

pr.note("\nPCA90 within the multi-state population:\n"
        + pd.DataFrame(pca_rows).round(3).to_string(index=False))
cols = [c for c in ["model_id", "n_clusters", "silhouette",
                    "ari_occupied_state_set", "ari_first_final",
                    "ari_state_sequence", "bio_R_overall", "screening_status"]
        if c in A]
pr.note("\ntop 15 multi-state models by sampled silhouette:\n"
        + A.nlargest(15, "silhouette")[cols].round(3).to_string(index=False))

# figures for the most promising few
for r in A.nlargest(6, "silhouette").to_dict("records"):
    key = r["model_id"]
    lp = OUT / "multistate" / "labels" / f"{key}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    mm = MM.loc[lab.index]
    ttl = (f"MULTI-STATE | {r['representation']} | {r['algorithm']} | "
           f"k={r['n_clusters']} | n={len(lab):,} | sil={r.get('silhouette', np.nan):.3f}")
    try:
        W = bio.well_vectors(lab, mm)
        figs.prevalence_by_well(W, design.reindex(W.index), ttl,
                                P("figures", "biological", f"{key}_by_well.png"))
        C = pd.crosstab(mm.loc[lab.index, "cell_condition"],
                        lab.astype(str), normalize="index")
        figs.prevalence_by_condition(C, ttl, P("figures", "biological",
                                               f"{key}_by_condition.png"))
        figs.d1_vs_d2(W, design.reindex(W.index), ttl,
                      P("figures", "repeatability", f"{key}_d1_d2.png"))
        figs.state_composition(lab, mm, X, ttl,
                               P("figures", "interpretation", f"{key}_states.png"))
        figs.physical_profile(lab, X, ttl,
                              P("figures", "interpretation", f"{key}_physical.png"))
    except Exception as exc:
        pr.note(f"figures failed for {key}: {type(exc).__name__}: {exc}")

pr.finish(str(OUT / "multistate"))
