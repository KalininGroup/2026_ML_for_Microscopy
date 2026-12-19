"""Stage 6: figures and the directly readable catalogue report (Task 7).

Usage:
    python run/c4_report.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from catalog import fingerprints as FP
from catalog import phenotypes as PHE
from catalog import profiles as PRO
from catalog import report as RP
from catalog.config import (CLEANED, FAMILIES, JACCARD_DEFAULT, OUT,
                            POPULATIONS, PHYSICAL, PRIMARY, STATE_OCC,
                            TEMPORAL)
from vfpfull.ckpt import Progress

TAB = OUT / "tables"
FIG = OUT / "figures"
REP = OUT / "reports"
for d in (FIG, REP):
    d.mkdir(parents=True, exist_ok=True)
LOG = OUT / "logs" / "c4_report.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Catalogue 4/5 - figures and report", 8, LOG)
t0 = time.time()

CAT = pd.read_csv(TAB / "phenotype_catalogue.csv", low_memory=False)
MEMB = pd.read_csv(TAB / "phenotype_family_membership.csv", low_memory=False)
WELL = pd.read_parquet(TAB / "cluster_prevalence_by_well.parquet")
SEL = pd.read_csv(TAB / "catalogue_condition_prevalence.csv", low_memory=False)
MS = pd.read_csv(TAB / "model_shortlist.csv")
SENS = pd.read_csv(TAB / "family_threshold_sensitivity.csv")
DES = pd.read_csv(TAB / "population_design.csv")
SUMS = pd.read_csv(TAB / "candidate_shortlist_summary.csv")
COV = pd.read_csv(TAB / "reference_behaviour_coverage.csv")
PRO_T = pd.read_parquet(TAB / "cluster_motion_profiles_primary.parquet")
# cluster ids round-trip through CSV as integers for purely numeric models and
# as strings for HDBSCAN noise, so every table is normalised before any join
for _d in (CAT, MEMB, WELL, SEL, PRO_T):
    if "cluster" in _d.columns:
        _d["cluster"] = _d.cluster.astype(str)
pr.note(f"catalogue {CAT.shape}, members {MEMB.shape}")
pr.step("inputs")

G = CAT[CAT.analysis == "global"].reset_index(drop=True)
M = CAT[CAT.analysis == "multi_state"].reset_index(drop=True)
figs = {}

figs["master_global"] = RP.master_heatmap(
    G, "master_heatmap_global", FIG,
    "Motion phenotype families x biological conditions "
    f"({POPULATIONS[PRIMARY]['label']}) - global trajectory population")
figs["master_multistate_conditional"] = RP.master_heatmap(
    M, "master_heatmap_multistate_conditional", FIG,
    "Multi-state phenotype families - CONDITIONAL prevalence "
    "(share of the multi-state trajectories)")
figs["master_multistate_unconditional"] = RP.master_heatmap(
    M, "master_heatmap_multistate_unconditional", FIG,
    "Multi-state phenotype families - UNCONDITIONAL prevalence "
    "(share of ALL trajectories of the population)",
    value_prefix="unconditional_prevalence_")
pr.step("master heatmaps")

figs["physical"] = RP.profile_heatmap(
    CAT, PHYSICAL + ["duration_s", "n_spots"], "profile_heatmap_physical",
    FIG, "Physical descriptor profile of each phenotype family")
figs["state"] = RP.profile_heatmap(
    CAT, STATE_OCC, "profile_heatmap_state_occupancy", FIG,
    "Motion-state occupancy of each phenotype family")
figs["temporal"] = RP.profile_heatmap(
    CAT, TEMPORAL, "profile_heatmap_temporal", FIG,
    "Temporal transition profile of each phenotype family")
pr.step("profile heatmaps")

figs["wells"] = RP.well_prevalence_panels(CAT, WELL, PRIMARY, FIG)
figs["technical"] = RP.technical_summary(CAT, FIG)
pr.step("well and technical figures")

# ------------------------------------------------------ trajectory gallery
META = {fam: FP.load_meta(fam) for fam in CAT.family.unique()}
POPIDS = {fam: m.index[FP.population_mask(m, PRIMARY)] for fam, m in META.items()}
FEAT = {fam: PRO.load_features(fam) for fam in CAT.family.unique()}
PCOLS = [c for c in PHYSICAL if c in next(iter(FEAT.values())).columns]

picks = {}
for r in CAT.itertuples(index=False):
    sub = "multistate" if r.analysis == "multi_state" else "clustering"
    p = FAMILIES[r.family] / sub / "labels" / f"{r.model_id}.parquet"
    if not p.exists():
        continue
    lab = FP.load_labels(str(p))
    lab = lab.reindex(lab.index.intersection(POPIDS[r.family])).dropna()
    picks[r.phenotype_family_id] = [
        str(t) for t in RP.representative_members(
            lab, FEAT[r.family], str(r.cluster), PCOLS, n=3)]
SEGS = pd.read_parquet(CLEANED / "datasets" / "all" / "segments.parquet",
                       columns=["track_id", "start_idx", "end_idx",
                                "class_final"])
figs["gallery"] = RP.trajectory_gallery(CAT, picks, CLEANED / "spots",
                                        SEGS, FIG)
pd.DataFrame([{"phenotype_family_id": k, "track_id": t}
              for k, v in picks.items() for t in v]).to_csv(
    TAB / "representative_trajectories.csv", index=False)
pr.step("trajectory gallery")

for k, v in figs.items():
    pr.note(f"  figure {k:34s} {'OK  ' if v else 'SKIPPED '} "
            f"{Path(v).name if v else ''}")

# ------------------------------------------------------------------ report
def tbl(df, cols, n=None, floatfmt=4):
    d = df if n is None else df.head(n)
    cols = [c for c in cols if c in d.columns]
    d = d[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(floatfmt)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def rel(p):
    return f"../figures/{Path(p).name}" if p else None


cond_cols = RP.condition_columns(CAT)

L = []
L.append("# Automatic motion phenotype catalogue\n")
L.append(f"Generated from {MEMB.model_id.nunique()} clustering models "
         f"({MEMB.family.nunique()} model families) without refitting "
         "anything.\n")
L.append("Primary evaluation population: **"
         + POPULATIONS[PRIMARY]["label"] + "**.\n")
L.append("> " + POPULATIONS[PRIMARY]["note"].replace("\n", " ") + "\n")

L.append("\n## How to read this catalogue\n")
L.append("""
Each row of the catalogue is a *phenotype family*: a motion phenotype that
several independent clustering models rediscovered. The representative cluster
of a family is the one whose membership is most central to the family and
which scores well on mathematical quality, biological consistency, technical
quality and observational support.

Recurrence across models is **not** independent biological validation. The
models share descriptors, preprocessing and trajectories, so rediscovery is
expected and says more about the stability of the partition than about
biology.

Prevalence is **equal-well weighted** throughout: the mean over wells of the
within-well prevalence. Trajectories from one well are not independent
biological replicates and are never counted as such.
""")

L.append("\n## 1. The catalogue\n")
L.append(f"**{len(CAT)} phenotype families** "
         f"({len(G)} global, {len(M)} multi-state), from "
         f"{len(MEMB)} shortlisted clusters.\n")
if figs.get("master_global"):
    L.append(f"\n![master heatmap global]({rel(figs['master_global'])})\n")
if figs.get("master_multistate_conditional"):
    L.append("\n### Multi-state families\n")
    L.append("Conditional prevalence is the share of the *multi-state* "
             "trajectories; unconditional prevalence is the share of all "
             "trajectories of the population. Both are reported because a "
             "phenotype can be a large share of a small subpopulation.\n")
    L.append(f"\n![master heatmap multistate conditional]"
             f"({rel(figs['master_multistate_conditional'])})\n")
if figs.get("master_multistate_unconditional"):
    L.append(f"\n![master heatmap multistate unconditional]"
             f"({rel(figs['master_multistate_unconditional'])})\n")

L.append("\n### Catalogue table\n")
L.append(tbl(CAT, ["phenotype_family_id", "analysis",
                   "descriptive_motion_label", "phenotype_category",
                   "top_condition", "preferred_conditions"] + cond_cols
             + ["prevalence_range_pp", "biological_specificity_entropy",
                "range_over_within_well_sd", "well_consistency",
                "n_trajectories", "n_movies_present_total",
                "n_wells_present_total", "technical_quality_flag",
                "family_size", "family_n_models"]))

L.append("\n## 2. Literature-informed characterisation\n")
L.append("""
Published single-virus tracking describes a richer vocabulary of motion than
the four elementary DC-MSS states. Each phenotype family was matched against
that vocabulary **as an interpretative reference, not as ground truth**. No
cluster was forced into a category: a family may match several reference
behaviours, one, or none, and a family matching none is kept and marked,
because it may be an additional pattern worth investigating.

""" + PHE.MECHANISM_CAUTION + """

Reference reading: Conca et al. 2025 (PMID 39976108); Christie et al. 2022
(PMID 36490345); Lin et al. 2026 (DOI 10.64898/2026.04.03.716319, preprint);
Milewska et al. 2018 (PMID 29142129); PMID 36016458; Ewers et al. 2005
(PMID 16219700); Schelhaas et al. 2008 (PMID 18773072); Helmuth et al. 2007
(PMID 17532228); DeepSPT 2025 (DOI 10.1038/s41592-025-02665-8).
""")
L.append("\n### Which reference behaviours the data support\n")
L.append("\n" + tbl(COV, ["reference_behaviour", "n_families_matched",
                          "assessable", "measurements_used",
                          "measurements_missing", "families"]))
L.append(f"""
`assessable = False` means the decisive measurement does not exist in this
project, so the behaviour can neither be confirmed nor excluded. That is
different from `n_families_matched = 0` with `assessable = True`, which means
the measurements exist and no selected family met the criteria.

**Not assessable at all with the current descriptors.** Drifting confinement
requires the displacement of the *centre* of a confined segment over time; we
compute only whole-trajectory radius of gyration, which cannot separate a
drifting confinement zone from a larger static one.

**Assessable but weakly.** Directional reversals and anisotropic linear
diffusion are currently called from state-transition structure and from
whole-trajectory asymmetry rather than from geometry; per-segment heading
angles would make both calls direct. Stop-and-go directional motion would
benefit from an explicit moving/stationary duty cycle, and hop-like motion
from the displacement accumulated between successive immobile periods.

### Useful additional descriptors

For a future extraction round (**not** launched here):

| descriptor | would resolve |
|---|---|
| displacement of the confinement centre per confined segment | drifting versus static confinement |
| MSD-plateau confinement radius per segment | tight versus loose confinement, independently of trajectory length |
| per-segment heading and inter-segment turning angle | directional reversals, persistent directed motion, anisotropy |
| displacement between successive immobile periods | hop diffusion versus generic intermittency |
| moving/stationary duty cycle within a directed phase | quantitative stop-and-go |
| stability of the principal axis of displacement | anisotropic linear diffusion versus a merely elongated path |

### Phenotypes that match no reference behaviour
""")
novel = CAT[CAT.matches_no_reference_behaviour]
L.append(f"\n{len(novel)} of {len(CAT)} families match none of the reference "
         "behaviours. They are retained, not discarded. Most are mixed-state "
         "or partially-immobile patterns that fall between the published "
         "categories.\n")
if len(novel):
    L.append("\n" + tbl(novel, ["phenotype_family_id", "analysis",
                                "descriptive_motion_label",
                                "phenotype_category", "top_condition",
                                "preferred_conditions",
                                "prevalence_range_pp", "n_trajectories"]))

L.append("\n### Naming evidence, family by family\n")
L.append("For every family: which measurements support the name, and which "
         "measurements are missing.\n")
L.append("\n" + tbl(CAT, ["phenotype_family_id", "phenotype_name",
                          "reference_behaviours", "naming_evidence",
                          "supporting_measurements", "missing_measurements"]))

L.append("\n## 3. Motion profiles\n")
L.append("A phenotype's identity is its motion. Families were grouped on "
         "membership overlap **and** motion profile, never on biological "
         "prevalence alone.\n")
for k, cap in (("physical", "Physical descriptors"),
               ("state", "Motion-state occupancy"),
               ("temporal", "Temporal transition structure")):
    if figs.get(k):
        L.append(f"\n**{cap}**\n\n![{k}]({rel(figs[k])})\n")

L.append("\n## 4. Well-level evidence\n")
L.append("Every point is one well. A difference that is not visible between "
         "wells is not a biological difference.\n")
if figs.get("wells"):
    L.append(f"\n![well prevalence]({rel(figs['wells'])})\n")

L.append("\n## 5. Technical quality and reliability\n")
if figs.get("technical"):
    L.append(f"\n![technical]({rel(figs['technical'])})\n")
flagged = CAT[CAT.technical_quality_flag.fillna(False)]
L.append(f"\n{len(flagged)} of {len(CAT)} families are technically flagged "
         "(short, gappy or badly fitted trajectories). They are kept in the "
         "catalogue and marked, not deleted.\n")
if len(flagged):
    L.append("\n" + tbl(flagged, ["phenotype_family_id",
                                  "descriptive_motion_label",
                                  "technical_quality_reason", "top_condition",
                                  "prevalence_range_pp"]))

L.append("\n## 6. Representative trajectories\n")
if figs.get("gallery"):
    L.append("Members were chosen to span the distance-to-centroid "
             "distribution, so these are typical members rather than the most "
             "photogenic ones.\n")
    L.append(f"\n![gallery]({rel(figs['gallery'])})\n")

L.append("\n## 7. Most informative complete clustering models\n")
L.append("No single model is selected. These are the partitions that appear "
         "on the first Pareto front of several complementary criteria. A "
         "model never scores higher merely for having more clusters; in "
         "ranking `M2_parsimonious_coverage` the cluster count is an "
         "objective to be minimised.\n")
L.append("\n" + tbl(MS, ["family", "model_id", "analysis", "representation",
                         "algorithm", "k", "n_rankings", "rankings",
                         "n_families_covered", "n_clusters_evaluated",
                         "median_silhouette", "frac_clusters_clean",
                         "median_prevalence_range_pp",
                         "internal_profile_redundancy"], n=20))

L.append("\n## 8. How the candidates were selected\n")
L.append("Seven complementary strategies, each with its own Pareto fronts. "
         "The objectives are never collapsed into a single weighted score, "
         "and per-strategy diversity caps prevent one condition, "
         "representation, algorithm or model from flooding the shortlist.\n")
L.append("\n" + tbl(SUMS, list(SUMS.columns)))

L.append("\n## 9. Sensitivity of the family structure\n")
L.append("Families are connected components of a graph whose edges require "
         "both membership overlap (Jaccard, or asymmetric containment so that "
         "one coarse phenotype may correspond to several finer subclusters) "
         "and motion-profile agreement.\n")
L.append("\n" + tbl(SENS, list(SENS.columns)))
L.append(f"\nThe catalogue uses Jaccard {JACCARD_DEFAULT}.\n")

L.append("\n## 10. Evaluation populations\n")
L.append("Populations are never merged. A comparison that is confounded is "
         "evaluated and flagged, not silently presented as controlled.\n")
pop = (DES[DES.available.fillna(False) & (DES.family == "FULL")]
       .pivot_table(index=["population", "label", "matched"], columns="group",
                    values="movies", aggfunc="sum", fill_value=0).reset_index())
L.append("\n" + tbl(pop, list(pop.columns)))
L.append("\n**Notes on each population**\n")
for k, v in POPULATIONS.items():
    L.append(f"\n- **{k}** â€” {v['label']}"
             f" ({'matched' if v['matched'] else 'CONFOUNDED'}). "
             + v["note"].replace("\n", " "))

L.append("\n\n## 11. Limitations\n")
L.append("""
These discoveries are exploratory.

- **Replication is limited.** Most conditions contribute two wells on the
  primary population; Wuhan contributes two wells that differ in acquisition
  window, and only one if the window is also matched. Well-level variability
  is reported for every phenotype, and where it cannot be estimated it is
  flagged as undefined rather than set to zero.
- **Many candidates were examined.** Thousands of clusters were screened by
  seven strategies. No multiplicity correction can make a selected candidate
  into a validated finding.
- **The models are not independent.** They share descriptors, preprocessing
  and trajectories. Recurrence of a phenotype across models is expected.
- **Acquisition is confounded in several places**, and this is stated on every
  table that uses such a population: cell line with session, Omicron day 2
  with acquisition setting, and on day 2 each condition with its own setting.
- **An observed zero is an observed zero.** No phenotype is claimed to be
  biologically absent from a condition because no trajectory was assigned to
  it; the sampling of the depleted condition is reported alongside.
- **No molecular mechanism is claimed.** The descriptive labels describe
  measured motion, not interaction chemistry.
- **Unavailable robustness is not demonstrated robustness.** Where a
  reproducibility or acquisition-sensitivity measurement does not exist, it is
  reported as missing.

## 12. Prepared, not executed

The catalogue and the model shortlist are in a form suitable for held-out S20
projection (the fitted preprocessing, PCA and clustering objects of both
families are saved) and for targeted stability testing of the representative
clusters. Neither analysis has been run.
""")

(REP / "automatic_phenotype_catalogue.md").write_text("\n".join(L),
                                                      encoding="utf-8")
pr.note(f"\nreport written: {REP / 'automatic_phenotype_catalogue.md'}")
pr.step("report")
pr.note(f"\ntotal {(time.time()-t0)/60:.1f} min")
pr.finish(str(REP))

