"""Stages 3-5: candidate selection, phenotype families, model shortlist and
the automatic phenotype catalogue.

Usage:
    python run/c3_catalogue.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from catalog import families as FAM
from catalog import fingerprints as FP
from catalog import models as MOD
from catalog import phenotypes as PHE
from catalog import profiles as PRO
from catalog import select as SEL
from catalog.config import (FAMILIES, JACCARD_DEFAULT, JACCARD_GRID, OUT,
                            POPULATIONS, PRIMARY, TARGET_FAMILIES)
from vfpfull.ckpt import Progress

TAB = OUT / "tables"
LOG = OUT / "logs" / "c3_catalogue.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Catalogue 3/5 - selection, families, model shortlist", 8, LOG)
t0 = time.time()

MET = pd.read_parquet(TAB / "cluster_multicondition_metrics.parquet")
PROF = pd.read_parquet(TAB / "cluster_motion_profiles_primary.parquet")
FPA = pd.read_parquet(TAB / "condition_fingerprints.parquet")
REPRO = pd.read_csv(TAB / "pattern_reproducibility.csv") if (
    TAB / "pattern_reproducibility.csv").exists() else pd.DataFrame()

# mathematical quality of every model, read from the existing comparison tables
mq = []
for fam, base in FAMILIES.items():
    p = base / "clustering" / "ALL_MODELS_comparison.csv"
    if p.exists():
        d = pd.read_csv(p, low_memory=False)
        d["family"] = fam
        mq.append(d)
MQ = pd.concat(mq, ignore_index=True) if mq else pd.DataFrame()
pr.note(f"metrics {MET.shape}, profiles {PROF.shape}, "
        f"fingerprints {FPA.shape}, model quality {MQ.shape}")
pr.step("inputs")

# ------------------------------------------------------------ 3. shortlist
R = SEL.prepare(MET, PROF, REPRO, MQ, PRIMARY)
R.to_parquet(TAB / "ranking_inputs_primary.parquet")
SHORT = SEL.build_shortlist(R)
SHORT.to_csv(TAB / "candidate_shortlist.csv", index=False)
SUM = SEL.shortlist_summary(SHORT)
SUM.to_csv(TAB / "candidate_shortlist_summary.csv", index=False)
pr.note("\n3. CANDIDATE SHORTLIST BY STRATEGY\n" + SUM.round(3).to_string(index=False))
if len(SHORT):
    pr.note("\ndiversity of the shortlist (no single source may dominate):\n"
            + "top conditions: "
            + str(SHORT.top_condition.value_counts().to_dict())
            + "\nrepresentations: "
            + str(SHORT.representation.value_counts().to_dict())
            + "\nalgorithms: " + str(SHORT.algorithm.value_counts().to_dict())
            + "\nmodel families: " + str(SHORT.family.value_counts().to_dict()))
pr.step("candidate selection")

# ---------------------------------------------------------- 4. redundancy
UNIQ = (SHORT.drop_duplicates(["family", "model_id", "analysis", "cluster"])
        .reset_index(drop=True))
# strategies are collapsed onto the unique cluster so that one cluster
# selected by several strategies is one candidate, not several
strat = (SHORT.groupby(["family", "model_id", "analysis", "cluster"])
         .strategy.agg(lambda s: "+".join(sorted(set(s)))).rename("strategies"))
UNIQ = UNIQ.merge(strat, on=["family", "model_id", "analysis", "cluster"],
                  how="left")
pr.note(f"\nunique shortlisted clusters: {len(UNIQ):,} "
        f"(from {len(SHORT):,} strategy rows, "
        f"{UNIQ.model_id.nunique()} models)")

META = {fam: FP.load_meta(fam) for fam in UNIQ.family.unique()}
POPIDS = {fam: m.index[FP.population_mask(m, PRIMARY)] for fam, m in META.items()}
ref = sorted(POPIDS)[0]
pop_ids = POPIDS[ref]
for fam, ids in POPIDS.items():
    if not ids.equals(pop_ids):
        shared = ids.intersection(pop_ids)
        pr.note(f"!! {fam} primary population differs from {ref}: "
                f"{len(ids):,} vs {len(pop_ids):,}, shared {len(shared):,}; "
                f"using the intersection")
        pop_ids = shared
pr.note(f"shared primary population for membership comparison: {len(pop_ids):,}")

_LAB = {}
def labels_of(family, model_id, analysis):
    k = (family, model_id, analysis)
    if k not in _LAB:
        sub = "multistate" if analysis == "multi_state" else "clustering"
        _LAB[k] = FP.load_labels(
            str(FAMILIES[family] / sub / "labels" / f"{model_id}.parquet"))
    return _LAB[k]

M, K, cover = FAM.membership_matrix(UNIQ, labels_of, pop_ids)
O = FAM.overlap_matrices(M, K)
PCOLS = PRO.profile_vector_columns(UNIQ)
SP = FAM.profile_similarity(UNIQ, PCOLS)
pr.note(f"membership matrix {M.shape}, profile columns {len(PCOLS)}")

SENS = FAM.threshold_sensitivity(O, SP, JACCARD_GRID)
SENS.to_csv(TAB / "family_threshold_sensitivity.csv", index=False)
pr.note("\n4. SENSITIVITY OF THE FAMILY STRUCTURE TO THE MEMBERSHIP THRESHOLD\n"
        + SENS.round(3).to_string(index=False))

labs = {t: FAM.build_families(O, SP, t) for t in JACCARD_GRID}
agree = []
for i, a in enumerate(JACCARD_GRID):
    for b in JACCARD_GRID[i + 1:]:
        agree.append({"threshold_a": a, "threshold_b": b,
                      "pair_agreement": FAM.family_agreement(labs[a], labs[b])})
pd.DataFrame(agree).to_csv(TAB / "family_threshold_agreement.csv", index=False)

fam_idx = labs[JACCARD_DEFAULT]
UNIQ["family_index"] = fam_idx
REPS = FAM.choose_representatives(UNIQ, O, fam_idx)
pr.note(f"\nfamilies at Jaccard {JACCARD_DEFAULT}: {REPS.shape[0]} "
        f"(target band {TARGET_FAMILIES[0]}-{TARGET_FAMILIES[1]})")

# membership table: every shortlisted cluster with its family
MEMB = UNIQ.merge(REPS[["family_index", "phenotype_family_id"]],
                  on="family_index", how="left")
MEMB.to_csv(TAB / "phenotype_family_membership.csv", index=False)

# pairwise overlap of the shortlist, long format (Task 4 numerical output)
iu = np.triu_indices(len(UNIQ), 1)
PAIR = pd.DataFrame({
    "a": [f"{UNIQ.family[i]}/{UNIQ.model_id[i]}/{UNIQ.cluster[i]}" for i in iu[0]],
    "b": [f"{UNIQ.family[j]}/{UNIQ.model_id[j]}/{UNIQ.cluster[j]}" for j in iu[1]],
    "jaccard": O["jaccard"][iu], "a_in_b": O["a_in_b"][iu],
    "b_in_a": O["b_in_a"][iu], "containment": O["containment"][iu],
    "shared_population_coverage": O["shared_population_coverage"][iu],
    "profile_similarity": SP[iu],
    "family_a": fam_idx[iu[0]], "family_b": fam_idx[iu[1]]})
PAIR[(PAIR.jaccard > 0.1) | (PAIR.containment > 0.5)].to_parquet(
    TAB / "shortlist_pairwise_overlap.parquet")
pr.step("phenotype families")

# ------------------------------------------------------- 5. model selection
MT = MOD.model_table(R, MEMB, PROF, PCOLS)
MT.to_csv(TAB / "model_level_metrics.csv", index=False)
MK = MOD.rank_models(MT)
MK.to_csv(TAB / "model_rankings.csv", index=False)
MS = MOD.model_shortlist(MK)
MS.to_csv(TAB / "model_shortlist.csv", index=False)
pr.note("\n5. MODEL SHORTLIST (appearing on the first Pareto front of several "
        "complementary criteria; cluster count is never rewarded)\n"
        + MS.head(20).round(3).to_string(index=False))
pr.step("model selection")

# ------------------------------------------------------------- 6. catalogue
fp = FPA.copy()
fp["cluster"] = fp.cluster.astype(str)
key = ["family", "model_id", "analysis", "cluster"]
CAT = REPS.copy()

# prevalence across all conditions, every population, for the representatives
sel = fp.merge(CAT[key + ["phenotype_family_id"]], on=key, how="inner")
sel.to_csv(TAB / "catalogue_condition_prevalence.csv", index=False)

wide = (sel[sel.population == PRIMARY]
        .pivot_table(index="phenotype_family_id", columns="group",
                     values="p_equal_well"))
wide.columns = [f"prevalence_{c}" for c in wide.columns]
CAT = CAT.merge(wide.reset_index(), on="phenotype_family_id", how="left")

wideu = (sel[sel.population == PRIMARY]
         .pivot_table(index="phenotype_family_id", columns="group",
                      values="p_equal_well_unconditional"))
wideu.columns = [f"unconditional_prevalence_{c}" for c in wideu.columns]
CAT = CAT.merge(wideu.reset_index(), on="phenotype_family_id", how="left")

CAT["descriptive_motion_label"] = CAT.apply(PRO.descriptive_label, axis=1)
# literature-informed characterisation: an interpretative reference, never a
# ground-truth label.  A family may match several behaviours or none, and one
# matching none is kept and marked rather than forced into a category.
CAT = PHE.annotate(CAT)
CAT["phenotype_category"] = np.select(
    [CAT.universal_phenotype.fillna(False),
     CAT.n_preferred_conditions.fillna(0) == 1,
     CAT.n_preferred_conditions.fillna(0) >= 2,
     CAT.rare_phenotype.fillna(False)],
    ["universal", "preferential_single_condition",
     "preferential_condition_subset", "rare"], default="graded")

front = ["phenotype_family_id", "phenotype_name", "descriptive_motion_label",
         "reference_behaviours", "matches_no_reference_behaviour",
         "naming_evidence", "supporting_measurements",
         "missing_measurements", "behaviours_not_assessable",
         "phenotype_category", "analysis", "family", "model_id", "cluster",
         "n_trajectories", "n_movies_present_total", "n_wells_present_total",
         "prevalence_population", "top_condition", "preferred_conditions",
         "preference_gap_pp", "prevalence_range_pp",
         "biological_specificity_entropy", "range_over_within_well_sd",
         "well_consistency", "complete_well_separation", "movie_consistency",
         "loo_sign_stable", "technical_quality_flag",
         "technical_quality_reason", "temporal_interaction_phenotype",
         "centered_pattern_cosine", "acquisition_matched",
         "family_size", "family_n_models", "family_n_representations",
         "family_n_algorithms", "family_strategies", "silhouette",
         "screening_status"]
cols = [c for c in front if c in CAT.columns] + \
       [c for c in CAT.columns if c.startswith("prevalence_")] + \
       [c for c in CAT.columns if c.startswith("unconditional_prevalence_")] + \
       [c for c in CAT.columns if c not in front and not c.startswith(
           ("prevalence_", "unconditional_prevalence_"))]
CAT = CAT[[c for c in dict.fromkeys(cols)]]
CAT.to_csv(TAB / "phenotype_catalogue.csv", index=False)

COV = PHE.coverage_table(CAT)
COV.to_csv(TAB / "reference_behaviour_coverage.csv", index=False)

pr.note("\n6. AUTOMATIC PHENOTYPE CATALOGUE\n"
        + CAT[[c for c in ["phenotype_family_id", "analysis",
                           "reference_behaviours", "descriptive_motion_label",
                           "phenotype_category",
                           "top_condition", "preferred_conditions",
                           "prevalence_range_pp", "prevalence_population",
                           "family_size", "technical_quality_flag"]
               if c in CAT.columns]].round(4).to_string(index=False))
pr.note("\nREFERENCE-BEHAVIOUR COVERAGE (interpretative reference only; "
        "clusters were never forced into these categories)\n"
        + COV[["reference_behaviour", "n_families_matched", "assessable",
               "measurements_missing"]].to_string(index=False))
nov = CAT[CAT.matches_no_reference_behaviour]
pr.note(f"\nphenotypes matching NO reference behaviour: {len(nov)} "
        "(retained and marked; these may be additional patterns worth "
        "investigating)\n"
        + (nov[["phenotype_family_id", "analysis",
                "descriptive_motion_label", "top_condition",
                "prevalence_range_pp"]].round(3).to_string(index=False)
           if len(nov) else ""))
pr.step("catalogue")

pr.note(f"\ntotal {(time.time()-t0)/60:.1f} min")
pr.note("\nNOTE. Recurrence of a phenotype across models is NOT independent "
        "biological validation: the models share descriptors, preprocessing "
        "and trajectories, so rediscovery is expected.")
pr.finish(str(TAB))
