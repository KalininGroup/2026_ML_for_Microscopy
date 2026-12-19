# Final integration — Branch B on S24, model-family comparison, and completion summary

Output directories:

| | |
|---|---|
| Branch A (new S24 models) | `cleaned_data/feature_clustering_S24_primary_v1/` |
| Branch B on the full-dataset models | `.../feature_clustering_full_primary_v1/phenotype_discovery/` |
| Branch B, full-dataset models re-evaluated on S24 | `.../feature_clustering_full_primary_v1/phenotype_discovery_eval_s24/` |
| Branch B on the new S24 models | `.../feature_clustering_S24_primary_v1/phenotype_discovery/` |
| Family comparison | `cleaned_data/model_family_comparison_v1/` |

Explorers (read saved results only, refit nothing):
`notebooks/viral_fingerprint_S24_results_explorer.ipynb`,
`viral_fingerprint_full_results_explorer.ipynb` (14/14 cells pass each) and
`notebooks/phenotype_discovery_explorer.ipynb` (9/9 cells pass; it switches
between all three evaluation sets).

---

## 1. Computational completion

| stage | scope | result |
|---|---|---|
| Branch A — S24 fitting | 330 models (PCA, K-means, GMM, HDBSCAN, global + multi-state) | complete, ≈ 10 min |
| Branch A — figures | 351 figure sets | complete, 10.3 min |
| Branch B — full dataset | 330 models, 2,620 clusters | complete, 16.8 min |
| Branch B — S24 models | 330 models, 2,571 clusters | complete, 8.9 min |
| Branch B — full models on S24 | 330 models, 2,620 clusters | complete, 11.7 min |
| Family comparison | 3 evaluation sets | complete, 0.1 min |

Branch B table volumes: 437,070 / 445,400 / 877,700 prevalence rows and
123,408 / 125,760 / 248,900 contrast rows for the three evaluation sets.
Per-model checkpoints are kept in each `_checkpoints/` directory so any stage
can be resumed without recomputation.

### Errors encountered and fixed

1. **S24 ranking stage crashed** (`AttributeError: 'DataFrame' object has no
   attribute 'diff_trajectory_pp'`). Cause: inside S24 the
   acquisition-sensitivity contrast (within-D1 Wuhan, S33 versus S24) cannot
   exist at all, because S33 is deliberately excluded from the training
   population. Every row was an unavailable stub carrying only the descriptive
   columns. `phen/rank.py` now reports the objective as **missing** instead of
   crashing — and, as required, never substitutes zero. The same guard was
   added to the day-reproducibility block. Re-run with `--resume` reused all
   330 per-model checkpoints.
2. **DC-MSS baseline figures** had been failing silently in stage 6 of *both*
   runs (`ValueError: invalid literal for int() with base 10: 'confined'` —
   `vfpfull/figs.py::cluster_order` assumed integer cluster labels). This was
   a pre-existing defect. Fixed, and 5/5 baseline figure sets regenerated for
   both populations. Only figures were affected; the CSVs were already
   complete.
3. **Phenotype notebook**: wrong availability gate, a metadata column
   (`setting`) that is joined at run time rather than stored, and a widget
   observer firing mid-repopulation. All fixed; 9/9 cells now pass.

No original or cleaned data file was modified at any point.

---

## 2. Comparisons that are structurally unavailable

These are reported as missing everywhere and are **never scored as zero
variability or zero difference**.

| comparison | FULL on full | FULL on S24 | S24 on S24 |
|---|---|---|---|
| the six within-Calu-3 virus/activity contrasts | available | available | available |
| the three within-LLC contrasts | available | **unavailable** | **unavailable** |
| NL63act Calu-3 vs LLC | available | **unavailable** | **unavailable** |
| NL63inact / Wuhan Calu-3 vs LLC | **unavailable** | **unavailable** | **unavailable** |
| **Omicron D1–D2 repeatability** | nominally present but **acquisition-confounded** (Omicron D2 is S20 only) | **unavailable** | **unavailable** |
| within-D1 acquisition sensitivity (Wuhan S33 vs S24) | available | available | **unavailable** (S33 excluded by construction) |

Consequences inside S24:

- Only **three** contrasts have both days: `Calu3_NL63act_vs_NL63inact`,
  `Calu3_Wuhan_vs_NL63act`, `Calu3_Wuhan_vs_NL63inact`. Ranking
  **C_reproducible_contrast returns zero candidates for every Omicron
  contrast**, which is correct, not a defect.
- Ranking **E_acquisition_robust produces no S24 candidates at all**, because
  its objective is structurally unmeasurable in this population.
- Cell line is fixed to Calu-3 by construction, so no cell-line contrast
  exists in the S24 family.
- `Calu3_NL63act` on D2 rests on a single well (3 movies, 262 trajectories).

The compensating gain is decisive for day comparisons: within S24 **every**
day comparison that exists is acquisition-matched (7,860 / 7,860 and
7,713 / 7,713 rows flagged `acquisition_matched_both_days`), whereas on the
full dataset only 7,860 of 15,720 were.

---

## 3. Head-to-head on the identical S24 trajectory population

This is the only legitimate direct comparison: the evaluation population is
byte-identical, so a difference is attributable to the **training**
population. (`tables/head_to_head_same_population.csv`,
`figures/enrichment_ecdf_same_population.png`.)

| contrast (global) | median abs. equal-well difference, FULL models | S24 models | S24 − FULL |
|---|---|---|---|
| NL63act vs NL63inact | 0.92 pp | 0.87 pp | −0.04 |
| Omicron vs NL63act | 1.19 | 1.21 | +0.02 |
| Omicron vs NL63inact | 1.92 | 1.64 | −0.29 |
| Wuhan vs NL63act | 2.37 | 2.21 | −0.17 |
| Wuhan vs NL63inact | 1.84 | 1.95 | +0.11 |
| Wuhan vs Omicron | 1.35 | 1.15 | −0.20 |

Multi-state differences are of the same size and sign pattern
(−0.20 to +0.11 pp). Well-consistency fractions differ by at most 0.024,
and the difference-over-within-SD ratios by at most 0.08.

**The two families perform essentially identically on the shared population.**
Refitting on S24 did not produce systematically stronger cluster-level
biological enrichment, and it did not produce systematically weaker
enrichment either. Observational support is marginally cleaner in the new
family (zero single-movie-dominated clusters versus five; `frac_support_ok`
0.996 versus 0.974), simply because the S24 models were fitted on the
population they are being evaluated on.

Mathematical quality is likewise near-identical (median silhouette: global
K-means 0.502 FULL vs 0.483 S24; HDBSCAN 0.498 vs 0.514; multi-state HDBSCAN
0.334 vs 0.399). Screening-status counts differ by at most 7 models in any
cell.

**No conclusion that the S24 analysis is superior is drawn.** Its advantage is
not better numbers; it is that the comparisons it *can* make are acquisition
matched, and that it makes the unavailable ones visible instead of silently
confounded.

### Aggregate separation is lower on S24 — and that is expected

Median `R_overall` falls from 1.486 (FULL, global) to 1.341 (S24). This is
**not** a quality loss. The full-dataset ratio is inflated by the Calu-3
versus LLC-MK2 contrast, which is removed from S24 by construction and which
is itself almost perfectly confounded with acquisition setting. Note also
that `R_within_session` moves the other way (1.476 → 1.658).

---

## 4. Branch B — what the per-cluster analysis found

Candidate categories (regime `common_setting`, support-filtered):

| category | FULL on full | S24 on S24 | FULL on S24 |
|---|---|---|---|
| cat1 common preferential | 6,246 | 3,388 | 3,375 |
| cat2 rare enriched | 2,706 | 1,423 | 1,561 |
| cat3 apparently condition-specific | 23 | **9** | 12 |
| cat4 reproducible signed contrast | 2,535 | 1,808 | 1,869 |
| cat5 well consistent | 7,146 | 3,807 | 3,719 |
| cat6 multi-state specific | 5,214 | 3,193 | 3,161 |
| cat7 temporal interaction | 6,180 | 3,746 | 3,687 |

HDBSCAN noise is carried as an explicit category throughout and is never
counted as a phenotype. Observed zero prevalence is reported as observed
zero; it is not read as biological absence.

### The prioritised comparison: Wuhan versus Omicron within D1 at S24

This is the fully acquisition-matched, two-wells-per-side contrast the
specification asked to prioritise. 2,299 supported cluster/contrast rows,
**700 with complete well separation**. The strongest candidates:

| model | cluster | Wuhan | Omicron | Δ (pp) | Δ / within-SD | n (W/O) | movies | flags |
|---|---|---|---|---|---|---|---|---|
| `ms__F1__kmeans__k3` | 0 | 19.07 % | 29.76 % | **−10.70** | −1.37 | 90 / 337 | 118 | complete separation, LOO-stable, not flagged |
| `ms__F1F3__kmeans__k5` | 1 | 8.78 % | 18.64 % | −9.86 | −1.86 | 43 / 215 | 109 | complete separation |
| `F1__gmm__k4` (global) | 2 | 9.37 % | 17.57 % | −8.20 | **−2.84** | 273 / 1,084 | 129 | complete separation, strongest normalised |

`F1__gmm__k4` cluster 2 is physically interpretable and technically clean: a
purely **confined**, single-state, short phenotype — median duration 1.46 s,
57 detections, D_eff 0.48 µm²/s, α 0.54, R_g 0.46 µm, 59 % confined
occupancy, no transitions, gap fraction 0.054, MSD fit R² 0.95, no technical
quality flag. It is roughly **twice as prevalent in Omicron as in Wuhan** on
D1 under matched acquisition, consistently across all four wells.

This direction is consistent with the Branch A aggregate observation that
multi-state prevalence is much higher for Wuhan (26.9 %) than Omicron
(18.5 %) in S24.

**It is not independently validated.** Omicron has no S24 D2, so this
contrast has no day reproduction at all inside S24. It is an exploratory
association.

### The `ms__T__kmeans__k8` cluster-5 example, re-examined

The user's visual reading was verified exactly against the full-dataset
tables (D1: Wuhan 16.23 % vs Omicron 7.16 %; D2: 19.35 % vs 13.37 %; complete
well separation on both days). Re-evaluating the *same full-dataset model* on
the S24 population only:

| regime | Wuhan | Omicron | Δ | support |
|---|---|---|---|---|
| common_setting (= S24) | 15.00 % | 7.16 % | +7.84 pp, log₂ ratio 1.218 | 488 / 84 traj, 33 / 23 movies, 4 / 2 wells |
| D1_common_setting | 10.65 % | 7.16 % | **+3.49 pp**, Δ/SD = 2.53 | 45 / 84 traj, 9 / 23 movies, 2 / 2 wells |
| D2_common_setting | — | — | **unavailable** | 0 / 0 movies |

Two cautions must travel with this result.

1. **Its acquisition sensitivity exceeds its matched biological difference.**
   The within-D1 Wuhan S33-versus-S24 contrast moves this cluster by
   **+9.88 pp** pooled, and by +17.28 pp in well W2 alone against +2.49 pp in
   W1 — far larger, and far less consistent, than the +3.49 pp matched
   biological difference. The cluster's profile explains why: in the
   full-dataset model it is a long-duration immobile phenotype (median
   duration 23.88 s, 1,081 detections, 91.6 % immobile), and the larger S33
   field of view retains particles longer.
2. **The D2 reproduction is not acquisition-matched.** Omicron D2 is S20 and
   Wuhan D2 is S24, so the apparent consistency across days in the complete
   dataset is a confounded contrast, not independent validation.

Separately, in the **new S24 model family** `ms__T__kmeans__k8` cluster 5 is a
*different phenotype altogether* (553 trajectories, two-state, median duration
2.22 s). This is the concrete illustration of B9: identical numerical cluster
labels in different models do not denote the same phenotype, and cross-model
comparison must go through membership overlap, which the explorer provides on
demand.

---

## 5. Limitations

- Recorded inoculum volume is metadata only. Nothing was excluded, stratified
  or corrected by it, and it is not treated as a known viral concentration.
  The dedicated Phase-I investigation found no systematic inoculum effect that
  the design can establish; the raw inoculum contrast is confounded with day,
  and within D1 it reverses.
- Field-of-view extent is **inferred** from the spread of detections, not
  verified against camera metadata. Only the nominal frame interval is exact.
- All statistics are exploratory. Trajectories and movies from one well are
  not independent biological replicates; equal-well, equal-movie and
  trajectory weightings are reported separately and never pooled.
- Two experimental days cannot establish causation for any day effect.
- Enrichment magnitudes are not comparable across models with different
  numbers of clusters: finer partitions and selection over 330 models both
  inflate maxima.
- Trajectory fragmentation was not corrected and no reconnection algorithm was
  developed, by explicit instruction.

## 6. Not done, by instruction

Extended-feature clustering (stage 8), stability and descriptor-perturbation
experiments (stage 9), exhaustive cross-model membership comparison, batch
correction, and the eight future steps of §5 of the specification were **not**
executed and await explicit authorisation. No final clustering model has been
selected and no biological mechanism is claimed.
