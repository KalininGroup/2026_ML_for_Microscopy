# Fingerprint preprocessing, PCA and clustering

**Single-virus surface-dynamics dataset (SARS-CoV-2 and HCoV-NL63, Calu-3 and LLC-MK2)**

Unsupervised analysis of the three-fingerprint representation on the 5,000-trajectory
screening sample, with the reliability evidence of the companion report
(`feature_development_and_reliability_report.md`) as its input.

| | |
|---|---|
| Output directory | `cleaned_data/feature_clustering_v1/` |
| Representations | 7 fingerprint combinations × {primary, extended} = 14 |
| Preprocessing configurations | 13 |
| Partitions fitted | **12,834** |
| Stability experiments | 372 candidates × (10 seeds + 20 subsamples + 23 well hold-outs) |
| Environment | Python 3.11.7, numpy 1.26.4, scipy 1.12.0, scikit-learn 1.2.2, pandas 2.1.4, hdbscan 0.8.38.post2 |

---

## Summary of the main result, stated up front

The three-fingerprint clustering **does not, on this sample, discover particle behaviour
beyond what the DC-MSS segmentation already encodes.** The best-scoring partitions of F2,
F3 and their combinations reproduce *which set of motion states a trajectory visits* with
adjusted Rand index up to **0.96**. That category is not discovered: it is handed to the
algorithm by the one-hot boundary states and by the structural zeros of the occupancy
composition.

Three consequences shape everything below.

1. **Silhouette is not usable as the primary criterion here.** The highest silhouette in
   the whole study (0.87) belongs to a partition that is essentially a relabelling of the
   occupied-state set.
2. **High stability is not evidence of discovery.** A partition that re-expresses a
   deterministic label is trivially reproducible: median subsampling ARI 0.987 and median
   generalisation-to-an-unseen-well ARI 0.992 across 372 candidates.
3. **The informative analyses are the ones that hold the state structure fixed** — F1
   alone, the categorical-ablation experiments, and the within-state and within-state-set
   clustering. Those are where the remaining signal is, and it is weak.

This is a negative result about *discrete clusters*, not about the fingerprints. Sections
10, 19 and 21 state carefully what it does and does not license.

---

## 1. Analytical objectives

1. Build an explicit, reproducible numerical representation of each fingerprint, with
   every transformation, encoding and scaling decision recorded rather than implied.
2. Characterise each fingerprint's linear structure by PCA and decide how many components
   to retain, with "no reduction" as a first-class baseline.
3. Cluster each fingerprint independently, then in all seven combinations, under two
   combination strategies, and compare.
4. Repeat for the extended representation on matched populations.
5. Establish how much of any structure found is (a) already in the DC-MSS labelling,
   (b) technical, (c) genuinely new.
6. Test stability properly: seeds, subsampling, well hold-out, and sensitivity to every
   preprocessing choice.
7. Deliver a shortlist of candidate models with their trade-offs, not a single winner.

Experimental condition labels were never clustering inputs. They appear only as
descriptions of results.

---

## 2. Final feature manifests

Manifests are explicit objects (`fingerprint/vfp/manifests.py`), saved to
`manifests/feature_manifests.csv`. Selection rationale is in the companion report §16.

### 2.1 Primary — 18 conceptual descriptors

| Block | Descriptors |
|---|---|
| **F1** (6) | `D_effective_100ms`, `alpha_nonnegative`, `radius_gyration_um`, `asymmetry_wagner`, `displacement_autocorr_normalized`, `trajectory_complexity_index` |
| **F2** (7) | `time_frac_{immobile,confined,free,directed}`, `occupancy_entropy`, `global_D_dcmss_gap_aware_time_weighted_mean`, `global_mss_slope_median` |
| **F3** (5) | `switching_rate_per_s`, `longest_run_fraction`, `first_state`, `final_state`, `half_mobility_change_normalized` |

After encoding (Hellinger composition, one-hot with `immobile` as reference level), the
full primary fingerprint is **22 numerical columns** on **4,943** complete cases (98.86%).

### 2.2 Extended — 34 conceptual descriptors

Primary plus `D_ratio_200_over_100ms`, `mss_slope`, `turn_circular_variance`,
`step_cv_robust`, `step_skew` (F1); the four `*_D_dcmss_gap_aware_occupancy_weighted`
(F2); `n_toward_immobile`, `n_away_immobile`, `n_immediate_reversals`,
`first_state_duration_s`, `last_state_duration_s`, `third_mobility_change_normalized`
(F3). **37 columns** on **4,389** complete cases (87.78%).

### 2.3 Redundancy reduction — corrected rule

The first implementation was wrong: it removed every entry of the drop dictionary as soon
as a representation contained two blocks, without checking that the duplicated
counterpart was present. It also relied on pooled correlation, which is misleading in a
sample where 81.8% of trajectories are single-state and collapse onto a single point.

The corrected rule (`manifests.reduce_redundancy`) applies a drop only when

- **(i)** the counterpart is actually in the selected representation, and
- **(ii)** the redundancy is an exact mathematical dependency, **or** holds at
  |Spearman| ≥ 0.90 in *every* examined subpopulation.

Measured evidence (`preprocessing/conditional_redundancy_evidence.csv`):

| Candidate drop | Pooled ρ | Worst subpopulation ρ | Decision |
|---|---|---|---|
| `occupancy_entropy` ← composition | exact | exact (1.7e-16) | **applied** |
| `global_D_dcmss_gap_aware_twm` ← `D_effective_100ms` | +0.987 | +0.986 | **applied** |
| `switching_rate_per_s` ← `longest_run_fraction` | −0.992 | **−0.428** (multi-state) | withdrawn |
| `mss_slope` ← `global_mss_slope_median` | +0.896 | +0.732 (multi-state) | withdrawn |
| `immobile_D_…_occupancy_weighted` ← `time_frac_immobile` | +0.943 | **+0.052** (state present) | withdrawn |
| `confined_…` | +0.994 | +0.662 | withdrawn |
| `free_…` | +0.932 | +0.605 | withdrawn |
| `directed_…` | +1.000 | +0.896 | withdrawn |

The immobile case is the clearest: pooled ρ = +0.943 falls to **+0.052** among the 1,857
trajectories where the immobile state is actually present. The pooled value was entirely
an artefact of the structural zero.

Resulting plan (`manifests/redundancy_reduction_plan.csv`): `F1+F3` loses **nothing** (it
previously lost two descriptors to counterparts that were not there); `F2+F3` loses only
the entropy; `F1+F2` and `F1+F2+F3` lose entropy and the global segment D. The eight
superseded matrices were moved to `preprocessing/superseded_reduced_matrices/` — nothing
deleted — and 1,104 partitions were refitted.

---

## 3. Preprocessing methodology

Order: assemble by `track_id` → missing-data policy → compositional treatment →
categorical encoding → marginal transformation → centre and scale → optional block
weighting. Every step is fitted on a training index and stored, so the identical
transformation can be reapplied to held-out trajectories — required for the
generalisation experiments in §17.

**Alignment.** All tables are joined on `track_id`, with uniqueness and index-equality
asserted at load. Row-position alignment is never used.

---

## 4. Missing-value treatment

Missingness here is structural: the descriptor is undefined for that trajectory, not lost.
No zero imputation is performed anywhere, and no trajectory is deleted for containing a
missing *candidate* descriptor that the manifest does not use.

Complete-case analysis is the baseline (`preprocessing/complete_case_populations.csv`):

| Representation | Complete cases | % |
|---|---|---|
| primary F1, F2, F1+F2 | 5,000 | 100.00 |
| primary F3 and anything containing it | 4,943 | 98.86 |
| extended F1, F1+F2 | 4,715 | 94.30 |
| extended F3, F2+F3 | 4,411 | 88.22 |
| extended F1+F3, F1+F2+F3 | 4,389 | 87.78 |

The **matched population** of 4,389 trajectories — complete under *both* manifests — is
used for every primary-versus-extended comparison (§16), so no difference can be an
artefact of a different sample. The 554 trajectories the extended manifest discards
relative to the primary one are characterised rather than ignored
(`preprocessing/excluded_population_comparison.csv`); they are lost mainly to
`third_mobility_change_normalized` (88.22% available) and `mss_slope` (94.54%).

A median-imputation-with-indicators variant is implemented and available but is not the
default, because imputing a structurally undefined physical quantity invents a value.

---

## 5. Feature transformations

Per-descriptor, recorded in the manifest, with diagnostics in
`preprocessing/transformation_diagnostics.csv`.

| Transform | Applied to | Reason |
|---|---|---|
| `log` (with a fitted shift) | `D_effective_100ms`, `radius_gyration_um`, `global_D_…`, boundary durations | Positive, multiplicatively distributed over orders of magnitude. The shift is half the smallest positive value, fitted on training data and **recorded** (e.g. 2.88e-4 for `D_effective_100ms`), not hidden. |
| `log1p` | `asymmetry_wagner`, `switching_rate_per_s`, transition counts, occupancy-weighted D | Non-negative and zero-inflated. |
| `sqrt` | the four occupancies | Hellinger embedding (§6). |
| `identity` | `alpha_nonnegative`, `displacement_autocorr_normalized`, `trajectory_complexity_index`, `longest_run_fraction`, `half_mobility_change_normalized`, slopes | Already bounded or roughly symmetric; sign is physically meaningful and must be preserved. |

|skew| was reduced for 18 of 31 numeric columns and increased for two
(`time_frac_free`, `global_D_dcmss_gap_aware_time_weighted_mean`), which are reported
rather than re-tuned. A Yeo–Johnson reference fit is saved
(`preprocessing/yeo_johnson_reference.csv`) but is not the default: it is a fitted,
data-dependent transform whose parameter would have to be refitted inside every resample
and which destroys the physical interpretability of the units.

**Sensitivity:** removing all transformations changes the partition only moderately
(median ARI 0.940 across representations; §17.5).

---

## 6. Compositional treatment, categorical encoding, scaling and weighting

### 6.1 The occupancy composition

The four time fractions are a **closed composition** (sum to 1; maximum deviation
2.2e-16). Their structure is extreme (`preprocessing/composition_structure.json`):

- **99.98%** of trajectories contain at least one structural zero;
- **81.84%** are single-state, i.e. the composition is a unit vector;
- `occupancy_entropy` is reproduced from the four fractions to **1.7e-16**.

Three treatments were implemented and all three were clustered:

| Mode | Handling | Status |
|---|---|---|
| `raw` | the four fractions as-is | sensitivity |
| **`hellinger`** | square roots (sphere embedding) | **default** |
| `ilr` | 3 orthonormal log-ratio coordinates, zero-replacement δ = 1e-3 | sensitivity, with a caveat |

Hellinger is the default because it handles structural zeros **exactly**, whereas ilr
requires replacing them; with 99.98% of trajectories containing a zero, ilr coordinates
are dominated by the arbitrary replacement constant. Empirically the choice barely matters
(median ARI 0.996 between compositional treatments; ilr vs canonical 0.985), which is
itself reassuring.

### 6.2 Categorical encoding

`first_state` and `final_state` are one-hot encoded with `immobile` as the reference
level — **never as ordinal integers**, since immobile/confined/free/directed have no
natural order and encoding them 0–3 would assert that directed is three times immobile.

### 6.3 Scaling

Standard (mean/SD) by default; robust (median/IQR) as a fully clustered alternative.
A single scaler is fitted on the whole training population — **never per well or per
condition**, which would remove exactly the between-condition differences of interest.

### 6.4 Block weighting

w_i = 1/√p_i applied after encoding, so each fingerprint contributes comparable total
variance regardless of how many columns its encoding produces (F1 6 → 0.408,
F2 7 → 0.378, F3 9 after one-hot expansion → 0.333). A group-level variant
(weights by conceptual descriptor rather than by block) is also clustered.

Note a structural point: for a **single-block** representation 1/√p_i is a uniform
rescaling and therefore cannot change a Euclidean partition at all. Block weighting is
only meaningful for multi-block representations, and the measured sensitivity (§17.5)
reflects this exactly: median ARI 1.000, minimum 0.069.

---

## 7. Independent PCA

PCA is fitted on the already centred and scaled matrix.

**All-component unwhitened PCA is an exact rotation.** Verified numerically across all 92
matrices: the maximum absolute difference between pairwise distances before and after
projection is **3.55e-14** (`pca/isometry_check.csv`). Therefore *"all components" and
"no PCA" are provably the same clustering input*, and the no-PCA baseline is included
everywhere at no extra cost. Scores are never whitened by default, because whitening
would inflate precisely the low-variance directions that estimation noise occupies.

| Representation | p | PC1 % | PC1–3 % | 80% at | 90% at | 95% at | elbow | participation ratio |
|---|---|---|---|---|---|---|---|---|
| primary F1 | 6 | **72.3** | 94.2 | 2 | 3 | 4 | 2 | 1.80 |
| primary F2 | 7 | 46.4 | 83.6 | 3 | 4 | 5 | 2 | 3.33 |
| primary F3 | 9 | 29.6 | 65.9 | 5 | 6 | 7 | 4 | 5.48 |
| primary F1+F2 | 13 | 56.7 | 78.0 | 4 | 5 | 6 | 2 | 2.81 |
| primary F1+F3 | 15 | 37.3 | 64.6 | 5 | 7 | 9 | 3 | 5.05 |
| primary F2+F3 | 16 | 31.5 | 69.9 | 4 | 6 | 8 | 6 | 5.08 |
| primary F1+F2+F3 | 22 | 39.6 | 69.5 | 5 | 7 | 9 | 5 | 4.58 |
| extended F1 | 11 | 57.7 | 78.9 | 4 | 5 | 7 | 2 | 2.74 |
| extended F3 | 15 | 24.2 | 55.5 | 6 | 8 | 9 | 6 | 7.10 |
| extended F1+F2+F3 | 37 | 33.2 | 57.4 | 8 | 12 | 16 | 5 | 6.39 |

**F1 is by far the most compressible fingerprint** (PC1 alone 72.3%; effective rank 1.80),
and F3 the least (PC1 29.6%; effective rank 5.48). This ordering is itself informative:
the coordinate-based physical descriptors are dominated by one axis, while the temporal
descriptors are not.

What that axis is (`interpretation/f1/`):

- **primary F1 PC1 (72.3%)**: `radius_gyration_um` −0.96, `alpha_nonnegative` −0.95,
  `displacement_autocorr_normalized` −0.92, `trajectory_complexity_index` +0.90.
  A single **mobility / exploration** axis: large, persistent, super-diffusive exploration
  at one end; small, tortuous, sub-diffusive confinement at the other.
- **primary F1 PC2 (17.0%)**: `asymmetry_wagner` +0.95 — a nearly pure **shape anisotropy**
  axis, almost orthogonal to mobility.
- **extended F1 PC2/PC3**: `step_skew` and `step_cv_robust` load strongly (0.67, 0.82),
  i.e. the extended additions open genuinely new directions — see §16 for whether that
  helps.

Parallel analysis (100 permutations, 95th percentile) retains far fewer components than
the variance criteria: **1** for primary F1, 3 for F2, 3 for F3, 4 for primary F1+F2+F3,
7 for extended F1+F2+F3 (`pca/parallel_analysis.csv`). For primary F1 only one component
exceeds what column-permuted data produce.

---

## 8. Component-count selection

Seven criteria were computed; none was allowed to decide alone.

| Criterion | primary F1+F2+F3 | Comment |
|---|---|---|
| all components (= no PCA) | 22 | exact baseline, provably isometric |
| 80% / 90% / 95% variance | 5 / 7 / 9 | |
| scree elbow | 5 | |
| Kaiser (eigenvalue > 1) | 5 | valid only for standard-scaled input |
| parallel analysis | 4 | the most conservative |
| fixed 2 / 3 | 2 / 3 | for visualisation and parsimony |

All of `{all, 2, 3, 90%}` were clustered for the canonical configuration, and
`{all, 3}` for the sensitivity configurations. The prioritisation is recorded in
`clustering/grid_definition.csv` rather than left implicit.

**Component count matters moderately**: median ARI between partitions under different
counts is 0.931 (all vs pc90 0.961, all vs pc3 0.936, all vs pc2 0.899). Reducing to 2–3
components systematically *raises* silhouette — for primary F1+F2+F3, 0.551 at 22
components against 0.726 at 3 — which is a property of measuring compactness in fewer
dimensions, not evidence that the low-dimensional partition is better.

---

## 9. Independent clustering of the primary fingerprints

Algorithms: k-means and Ward (k = 2…10), Gaussian mixtures with full and diagonal
covariance (k = 2…10), HDBSCAN over min_cluster_size ∈ {25,50,100,150,250} ×
min_samples ∈ {5,25}. Indices: silhouette, Calinski–Harabasz, Davies–Bouldin, BIC/AIC,
noise fraction, cluster sizes.

Best k-means at 3 components, canonical preprocessing:

| Representation | k | silhouette | CH | DB |
|---|---|---|---|---|
| primary F1 | 2 | 0.552 | 8,248 | 0.702 |
| primary F2 | 4 | 0.767 | — | — |
| primary F3 | 10 | 0.850 | 17,461 | 0.660 |
| primary F2+F3 | 8 | 0.818 | — | — |
| primary F1+F2+F3 | 4 | 0.726 | — | — |

### 9.1 Neither BIC nor the gap statistic selects a model

Gaussian-mixture BIC decreases monotonically to the edge of k ≤ 10 for every
representation. Extending the range to k = 30 (`clustering/bic_extended_k.csv`) finds
minima at k = 10 (extended F1+F2+F3), **14** (primary F1+F2+F3), **15** (primary F3) and
**29** (primary F2) — far above any interpretable cluster count. BIC is tracking density
detail in a continuous cloud, not a small number of generative components.

The gap statistic on 3 PCs never satisfies its selection criterion within k ≤ 10 for
primary F1+F2+F3 (the gap is still rising at k = 10), and gives k = 9 for extended
F1+F2+F3 (`clustering/gap_statistic.csv`).

**Read together, these say the data are not well described as a small number of discrete
clusters.** That conclusion is reinforced by §10.

### 9.2 Special handling of F3

Most F3 descriptors are structurally degenerate for the 81.8% single-state trajectories
(no transitions; `longest_run_fraction` = 1; `first_state` = `final_state`). F3 was
therefore also analysed on the **908 multi-state trajectories alone**, with the entire
chain refitted inside the subpopulation (§10.3).

---

## 10. Comparison of F1, F2 and F3 — and what the clusters actually are

This section contains the study's central finding. Three independent lines of evidence.

### 10.1 The partitions reproduce the occupied-state set

For each representation, the best k-means partition on 3 PCs was compared with structures
that are *not* clustering inputs in their own right but are implicit in the encoding
(`comparison/agreement_with_encoded_structure.csv`):

| Representation | silhouette | ARI `dominant_state` | ARI `first→final` | ARI **`occupied_state_set`** | ARI `is_multistate` |
|---|---|---|---|---|---|
| primary F3 | 0.850 | 0.738 | 0.922 | **0.962** | 0.265 |
| primary F2+F3 | 0.818 | 0.771 | 0.934 | **0.959** | 0.259 |
| extended F2+F3 | 0.737 | 0.740 | 0.902 | **0.952** | 0.283 |
| extended F1+F2+F3 | 0.689 | 0.735 | 0.885 | **0.928** | 0.284 |
| primary F2 | 0.767 | 0.795 | 0.866 | 0.855 | 0.173 |
| primary F1+F2+F3 | 0.726 | 0.780 | 0.870 | 0.852 | 0.176 |
| **primary F1** | **0.552** | 0.544 | 0.449 | **0.423** | 0.004 |
| **extended F1** | 0.559 | 0.623 | 0.497 | **0.464** | 0.001 |

Several HDBSCAN partitions on all components reach **ARI = 1.000, NMI = 1.000** with
`dominant_state` (extended F3 and extended F1+F3). The median over all representative
partitions is 0.737.

**F1 is the clear outlier at 0.42–0.46.** It is the only block with no DC-MSS input, and
the only one whose partition is not largely a restatement of the labelling.

### 10.2 The geometry explains it

Nearest-neighbour distances relative to the total spread
(`clustering/nearest_neighbour_distances.csv`):

| Representation | median NN / total SD | % with a neighbour within 5% of the spread |
|---|---|---|
| primary F3 | **0.0003** | **82.4** |
| primary F2 | 0.0076 | 85.8 |
| primary F2+F3 | 0.0264 | 71.9 |
| primary F1 | **0.1118** | **1.8** |
| extended F1 | 0.2074 | 0.05 |

F2/F3 space is a **lattice of tight category clumps**; F1 space is a continuum.

An earlier hypothesis — that these are literally coincident points — was tested and
**refuted**: every canonical matrix has at most one duplicated row, and recomputing
silhouette on distinct rows only changes it by a median of 0.000. The stage-4b log that
asserted otherwise has been corrected in place. The clumping is tight but not degenerate,
and it comes from few-valued columns: the one-hot boundary states (2 values each, modal
value held by 50–98% of trajectories) and the occupancy composition's structural zeros
(`sqrt_time_frac_directed` takes its modal value for 96.0%).

### 10.3 Removing the categorical columns collapses F3 — but not F2

`comparison/categorical_removal_effect.csv`, k-means on 3 PCs:

| Representation | silhouette with → without one-hot | ARI with `occupied_state_set` |
|---|---|---|
| **primary F3** | 0.850 → 0.678 | **0.962 → 0.228** |
| **extended F3** | 0.597 → 0.524 | **0.830 → 0.207** |
| primary F1+F3 | 0.686 → 0.549 | 0.831 → 0.624 |
| extended F1+F3 | 0.594 → 0.537 | 0.787 → 0.542 |
| primary F2 | 0.767 → 0.767 | 0.855 → 0.855 *(no categorical columns)* |
| primary F2+F3 | 0.818 → 0.770 | 0.959 → 0.963 |

F3's apparent structure was **entirely** the two one-hot boundary-state columns. F2 is
untouched because its state information lives in the composition's structural zeros, which
cannot be removed without destroying the fingerprint.

And what does continuous-only F3 then find? **The single-state/multi-state split**:
primary F3 collapses to k = 2 with ARI **0.839** against `is_multistate` (extended F3:
0.717). This is the Simpson's-paradox structure flagged in the companion report §9.3,
surfacing as a clustering result.

### 10.4 What this does **not** mean

F2 and F3 are *designed* to carry DC-MSS-derived information; reproducing it is not a
defect, and it does not make them useless. The right questions are whether they add
characterisation *beyond* the dominant state and whether they separate trajectories that
share a state structure. Those are answered in §19.2, by holding the state structure fixed
— and there F2 and F3 do retain some discriminative power.

---

## 11. Combined primary clustering

All seven combinations were clustered under both approaches.

| Combination | p | best k-means (3 PCs) | silhouette | ARI occupied-state set |
|---|---|---|---|---|
| F1 | 6 | 2 | 0.552 | 0.423 |
| F2 | 7 | 4 | 0.767 | 0.855 |
| F3 | 9 | 10 | 0.850 | 0.962 |
| F1+F2 | 13 | 4 | 0.617 | 0.831 |
| F1+F3 | 15 | 4 | 0.686 | 0.831 |
| F2+F3 | 16 | 8 | 0.818 | 0.959 |
| F1+F2+F3 | 22 | 4 | 0.726 | 0.852 |

Adding F1 to F2 or F3 *lowers* silhouette and *lowers* agreement with the state set —
F1 contributes continuous variation that blurs the categorical clumps. Whether that is an
improvement depends on the question: it is worse by the compactness indices and better by
the "adds information beyond the labels" criterion.

**Cross-representation agreement** (`comparison/cross_representation_agreement.csv`):
within the same representation across algorithms, median ARI 0.929; across different
representations, median ARI 0.823 — i.e. the different fingerprints largely agree with one
another, consistent with all of them tracking the same underlying state structure.

**Cross-fingerprint redundancy.** The decisive measurement is Spearman +0.987 between
`D_effective_100ms` (F1) and `global_D_dcmss_gap_aware_time_weighted_mean` (F2), stable at
+0.986 in both the single- and multi-state subpopulations. The DC-MSS segmentation adds
essentially nothing to the *magnitude* of mobility; its contribution is the state
*partition*.

---

## 12. Approach A versus Approach B

- **Approach A** — concatenate the preprocessed blocks, then one joint PCA. The number of
  dimensions each fingerprint contributes is determined by its share of total variance.
- **Approach B** — reduce each block independently, then concatenate the scores, so each
  fingerprint contributes a fixed number of dimensions by design. Two rules (3 components
  per block; per-block 90% variance) × with/without 1/√n weighting = 32 matrices, 1,472
  partitions (`clustering/cluster_metrics_approachB.csv`,
  `clustering/approachB_block_components.csv`).

Approach B's best result (primary F2+F3, 3 components per block, HDBSCAN, k = 8,
silhouette 0.834) is close to Approach A's (0.818–0.868) and the two reach the shortlist on
equal terms. B's advantage is control: it guarantees F1 is not drowned out by the
higher-dimensional F2/F3 encodings. Its disadvantage is that the per-block component count
is a free parameter, and it discards cross-block covariance before clustering.

Given that block weighting under Approach A achieves much the same balance with one fewer
free parameter, **Approach A with block weighting is the better default**, with B retained
as a cross-check.

---

## 13. Extended-feature selection

The extended manifest was fixed **before** any extended clustering was run, from the
reliability evidence alone — not retrospectively from clustering metrics.

Complementarity was then measured as the fraction of each addition's variance *not*
explained by the full primary set (`interpretation/extended_descriptor_assessment.csv`):

| Addition | Unique variance | Nearest primary partner (ρ) | Downsampling RMSE/IQR |
|---|---|---|---|
| `step_cv_robust` | **89.1%** | `time_frac_free` (−0.24) | **0.768** |
| `step_skew` | 65.7% | `global_mss_slope_median` (−0.37) | **1.846** |
| `immobile_D_…_occupancy_weighted` | 50.7% | `time_frac_immobile` (+0.93) | not tested |
| `turn_circular_variance` | 46.0% | `time_frac_immobile` (−0.68) | 0.378 |
| `first_state_duration_s` | 45.0% | `global_D_…` (−0.45) | not tested |
| `n_immediate_reversals` | 39.6% | `longest_run_fraction` (−0.55) | not tested |
| `D_ratio_200_over_100ms` | 25.0% | `alpha_nonnegative` (+0.87) | not tested |
| `third_mobility_change_normalized` | 18.0% | `half_mobility_change_normalized` (+0.88) | 0.690 |
| `mss_slope` | **12.9%** | `alpha_nonnegative` (+0.91) | 0.138 |

**The two most complementary additions are the two least reliable.** `step_cv_robust`
carries 89.1% unique variance but has a downsampling RMSE/IQR of 0.768; `step_skew` carries
65.7% but 1.846 — its perturbation error is nearly twice the population spread. Conversely
`mss_slope`, the most reliable addition (0.138), is 87% explained by the primary set.
This tension is the core difficulty of the extended representation.

---

## 14. Independent extended clustering

| Representation | p | best k-means (3 PCs) | silhouette | ARI occupied-state set |
|---|---|---|---|---|
| extended F1 | 11 | 2 | 0.559 | 0.464 |
| extended F2 | 11 | 5 | 0.763 | 0.818 |
| extended F3 | 15 | 7 | 0.597 | 0.830 |
| extended F1+F2+F3 | 37 | 6 | 0.689 | 0.928 |

Effective dimensionality rises throughout (extended F3 participation ratio 7.10 against
5.48 primary; extended F1+F2+F3 needs 12 components for 90% variance against 7).

---

## 15. Combined extended clustering

All seven extended combinations were clustered under both approaches and all 13
preprocessing configurations. The pattern matches §11: combinations containing F2 or F3
reproduce the state set (0.78–0.93), F1 alone does not (0.46).

---

## 16. Primary versus extended — matched populations

All numbers below are on the **4,389** trajectories complete under both manifests
(`interpretation/primary_vs_extended_comparison.csv`).

| Combination | p | k | silhouette | effective rank | 90% at | ARI(primary, extended) | ARI occupied-set | ε² duration |
|---|---|---|---|---|---|---|---|---|
| F1 | 6→11 | 2→2 | 0.550→0.559 | 1.80→2.74 | 3→5 | 0.825 | 0.423→0.464 | 0.143→0.120 |
| F2 | 7→11 | 7→5 | 0.756→0.763 | 3.26→4.10 | 4→5 | 0.857 | 0.951→0.818 | 0.205→0.172 |
| **F3** | 9→15 | 10→7 | **0.823→0.597** | 5.69→7.10 | 6→8 | 0.818 | 0.956→0.830 | **0.229→0.392** |
| F1+F2 | 13→22 | 4→4 | 0.626→0.663 | 2.77→3.93 | 5→8 | 0.892 | 0.811→0.775 | 0.161→0.150 |
| F1+F3 | 15→26 | 5→4 | 0.694→0.594 | 5.07→6.81 | 7→12 | 0.794 | 0.878→0.787 | 0.181→0.215 |
| F2+F3 | 16→26 | 7→7 | 0.814→0.737 | 5.15→6.95 | 6→9 | 0.967 | 0.951→0.952 | 0.214→0.241 |
| F1+F2+F3 | 22→37 | 5→6 | 0.724→0.689 | 4.57→6.39 | 7→12 | 0.945 | 0.900→0.928 | 0.191→0.232 |

**Assessment against the eight questions asked:**

1. *Which descriptors were added and why* — §13 and `manifests/feature_manifests.csv`.
2. *Does each add complementary information?* — Mixed. Four additions carry > 45% unique
   variance; `mss_slope` carries 12.9% and `third_mobility_change_normalized` 18.0%.
3. *Better physical interpretation?* — Partly yes. The extended F1 PCs separate step-shape
   (PC2/PC3: `step_skew` 0.67, `step_cv_robust` 0.82) from mobility, which the primary set
   cannot express. But `asymmetry_wagner` becomes entangled with `step_skew` rather than
   remaining a clean anisotropy axis.
4. *Better clustering quality?* — **No.** Silhouette falls in 5 of 7 combinations, sharply
   for F3 (0.823 → 0.597).
5. *Better stability?* — No. Comparable on the full populations, but markedly **worse under
   scaling choice**: median ARI between standard and robust scaling is 0.910 for primary F1
   against **0.310** for extended F1, and 0.029–0.256 for the other extended
   representations (§17.5).
6. *More technical sensitivity?* — **Yes, clearly for F3.** The duration effect size across
   clusters nearly doubles, ε² 0.229 → 0.392, and the gap-fraction effect rises from 0.024
   to 0.087. The boundary-duration and transition-count additions accumulate with
   observation time by construction.
7. *Does it just reproduce more DC-MSS structure?* — Not uniformly: agreement rises for
   F1+F2+F3 (0.900 → 0.928) and falls for F3 (0.956 → 0.830).
8. *Is the complexity justified?* — **On this sample, no, as a default.** The extended
   manifest costs 554 trajectories (11.2%), raises effective dimensionality by ~40%,
   lowers silhouette in most combinations, roughly doubles F3's duration sensitivity, and
   its two most complementary descriptors are its two least reliable. Its one clear
   benefit — resolving step-shape structure in F1 — is worth pursuing as a targeted
   question rather than as a blanket extension.

**Recommendation: use the primary manifest as the default; treat the extended one as a
hypothesis-generating variant,** specifically for step-shape structure within F1.

---

## 17. Cluster stability

372 candidate partitions (14 representations × 3–4 preprocessing configurations × 2–3
component counts × 4 algorithms). Every experiment refits the **entire chain** —
preprocessing, scaling, PCA, clustering — inside the resample, so nothing leaks from the
full dataset. All jobs are checkpointed (`stability/_checkpoints/`).

Four questions are kept separate, as requested.

### 17.1 Projection strategies, stated explicitly

| Algorithm | Out-of-sample rule | Status |
|---|---|---|
| k-means, Gaussian mixture | native `predict` | exact |
| HDBSCAN | `approximate_predict` | exact for the method; points returned as noise are reported separately (mean projected noise rate 3.3%, max 35.5%) and excluded from the agreement indices |
| **Ward** | **nearest centroid in the training feature space** | **approximate — Ward has no out-of-sample rule.** Labelled as such in every output row. |

This matters: Ward's generalisation numbers are not directly comparable with k-means's,
because they measure the quality of an approximation that the algorithm itself does not
provide.

### 17.2 Results

| Experiment | Median | Mean | Min |
|---|---|---|---|
| Random seed (k-means, GMM; Ward and HDBSCAN are deterministic) | **1.000** | 0.991 | 0.387 |
| Subsampling, 20 × 80%, whole chain refit — **overlap** | **0.987** | 0.951 | 0.218 |
| Leave-one-well-out, 23 wells — **overlap** | **0.993** | 0.960 | 0.337 |
| Leave-one-well-out — **generalisation to the unseen well** | **0.992** | 0.956 | 0.334 |
| Per-cluster Jaccard | 0.969 | 0.936 | 0.000 |

Per-cluster: **75 of 1,963 clusters (3.8%) fall below Jaccard 0.5**; 1,712 (87%) are at or
above 0.75. The unstable ones are almost all small HDBSCAN clusters — e.g.
`primary__F1F2__canonical__pc90` cluster 0 (n = 101, Jaccard 0.000),
`primary__F3__canonical__all` cluster 8 (n = 34, 0.005).

The single worst partition overall is `extended:F1+F2` GMM at k = 2 (seed ARI 0.387,
subsample 0.218, min pairwise ARI −0.013): different initialisations find unrelated
two-way splits. It is the one candidate where the algorithm genuinely fails to converge on
a solution.

### 17.3 How to read these numbers

Stability this uniform is **not** strong evidence of discovery. A partition that
re-expresses a deterministic categorical label will be near-perfectly reproducible under
any resampling, because the label is a property of each trajectory rather than of the
sample. The high medians are therefore consistent with §10 rather than in tension with it.
The diagnostic value lies in the exceptions — the 3.8% of unstable clusters, and the
scaling sensitivity below.

### 17.4 Separating the four questions

1. **Overlap stability** (median 0.987–0.993) — the partition of the *same* trajectories is
   reproducible.
2. **Generalisation** (median 0.992) — trajectories from a *held-out well* receive the same
   assignment from a model that never saw that well. This is the stronger claim and it
   holds, with the Ward caveat above.
3. **Per-cluster stability** — mostly high, with an identifiable unstable tail.
4. **Overall partition stability** — see 1 and 2.

### 17.5 Sensitivity to analytical choices

`stability/preprocessing_sensitivity.csv`, ARI between the partitions obtained under two
settings (1.0 = the choice is irrelevant):

| Axis | Median ARI | Range | n |
|---|---|---|---|
| Block weighting | 1.000 | 0.069–1.000 | 112 |
| Compositional treatment | 0.996 | 0.401–1.000 | 112 |
| Marginal transformations | 0.940 | 0.566–1.000 | 56 |
| Number of components | 0.931 | 0.012–1.000 | 272 |
| Redundancy reduction | 0.930 | 0.062–1.000 | 64 |
| **Scaling (standard vs robust)** | **0.495** | **−0.015–1.000** | **112** |

**Scaling is by a wide margin the most consequential preprocessing choice**, and it is one
for which no principled argument selects a winner. Per representation:

| Representation | ARI standard vs robust |
|---|---|
| primary F1 | 0.910 |
| primary F2+F3 | 0.560 |
| primary F1+F2+F3 | 0.530 |
| primary F3 | 0.347 |
| extended F1 | 0.310 |
| extended F2 | 0.256 |
| extended F2+F3 | 0.097 |
| extended F1+F3 | 0.056 |
| **extended F1+F2** | **0.029** |

For the extended representations, switching from mean/SD to median/IQR produces an
essentially **unrelated** partition. Any extended-fingerprint cluster structure must
therefore be reported as conditional on an arbitrary scaling decision. Primary F1 is the
most robust (0.910).

By algorithm, HDBSCAN is the least sensitive overall (median 0.993), Ward the most (0.905).

---

## 18. Technical confounding

Low ARI with well identity establishes only that the clusters are not *the same partition*
as the wells. It does not rule out batch effects. Three further tests were run on **77
models** — a systematic sweep of the best partition per representation × algorithm ×
component count, unioned with every model that reached the final multi-lens shortlist of
§20 (`interpretation/technical_confounding_full.csv`, `confounding_shortlist.csv`).

### 18.1 Prevalence varies strongly between groups

| Grouping | median Cramér's V | max | median max-prevalence range |
|---|---|---|---|
| **movie_id** | **0.353** | **0.666** | **0.909** |
| cell_line | 0.279 | 0.323 | 0.247 |
| session | 0.236 | 0.322 | 0.325 |
| well_id | 0.227 | 0.387 | **0.566** |
| frame_interval_ms | 0.226 | 0.317 | 0.296 |
| condition | 0.172 | 0.324 | 0.399 |

**Cluster prevalence differs substantially between movies and wells even where the ARI
with well identity is ~0.01.** For some models a cluster's prevalence ranges from 0 to 1
across movies. Heatmaps and stacked proportion plots are in `figures/confounding/`.

### 18.2 Technical covariates differ across clusters

Median Kruskal–Wallis ε² over all shortlisted models:

| Covariate | median ε² | max |
|---|---|---|
| **`msd_logfit_r2`** | **0.609** | 0.687 |
| `n_spots` | 0.199 | 0.412 |
| `n_lag1_pairs` | 0.188 | 0.408 |
| `duration_s` | 0.180 | 0.401 |
| `n_valid_triplets` | 0.176 | 0.403 |
| `frame_interval_s` | 0.099 | 0.124 |
| `n_gap_events` | 0.085 | 0.129 |
| `bad_window_fraction` | 0.044 | 0.082 |
| `max_local_gap_density` | 0.040 | 0.058 |
| `start_frame` | 0.027 | 0.119 |
| `max_consec_missing` | 0.020 | 0.032 |
| `gap_fraction` | 0.017 | 0.096 |
| **`mean_y`, `mean_x`** | **0.001, −0.000** | 0.003, 0.000 |

Two readings, which must be kept apart:

- **Position in the field of view has no association whatsoever** (ε² ≈ 0 for both
  coordinates). There is no optical or spatial gradient driving the clusters. This is a
  genuinely clean result.
- **Time of first appearance is nearly irrelevant** (`start_frame` ε² 0.027, max 0.119),
  so the clusters are not an artefact of photobleaching or of drift over the course of a
  movie.
- **Gap structure contributes little** (`gap_fraction` 0.017, `max_consec_missing` 0.020),
  which is the expected payoff of the gap-aware estimators of the companion report.
- **Trajectory length and fit quality are strongly associated.** `msd_logfit_r2` is the
  single largest effect — but it is *not* a purely technical variable: the companion report
  established that its median is 0.471 for immobile-dominant and 0.995 for free-dominant
  trajectories. Fit quality tracks mobility. `n_spots` and `duration_s`, however, are
  technical, and their effect sizes (0.18–0.20, up to 0.41) are substantial.

### 18.3 Cluster membership is predictable from technical variables alone

Leave-one-well-out grouped validation over **77 models**, gradient-boosted trees on 15
technical covariates with **no feature data at all**
(`interpretation/technical_predictability.csv`):

| Model | balanced accuracy | prior baseline | ratio |
|---|---|---|---|
| **primary F1, HDBSCAN, all components** | **0.987** | 0.500 | 1.97× |
| extended F1, HDBSCAN, all | 0.987 | 0.500 | 1.97× |
| extended F1+F2, HDBSCAN, all | 0.960 | 0.500 | 1.92× |
| primary F1, HDBSCAN, 3 PCs | 0.946 | 0.500 | 1.89× |
| **primary F1, k-means, all / 3 PCs** | **0.919** | 0.500 | 1.84× |
| primary F1+F2, reduced, HDBSCAN, 3 PCs | 0.726 | 0.333 | 2.18× |
| primary F1+F2+F3, reduced, k-means, 3 PCs | 0.534 | 0.250 | 2.14× |
| primary F2+F3, k-means, 3 PCs | 0.308 | 0.125 | 2.46× |
| primary F3, k-means, 3 PCs | 0.236 | 0.100 | 2.36× |
| **extended F1+F3, robust scaling, Ward, k = 2** | **0.500** | 0.500 | **1.00×** |

Two things must be read off this table separately. The **ratio** column is near-constant
at 1.8–2.5× across almost all models, i.e. technical covariates carry a comparable *amount*
of information about every partition. What distinguishes the F1 models is the **absolute**
level: at k = 2 a ratio of 1.97× means 98.7% accuracy, which is near-total recovery of the
partition. The one genuine exception is the robust-scaled extended F1+F3 split, which sits
exactly at chance.

**This is the most serious caveat in the study.** The F1 two-cluster split — the partition
most attractive on the grounds that it is independent of the DC-MSS labels — is
**91.9–98.7% recoverable from trajectory length, detection count, gap statistics and fit
quality alone**, from a model trained on other wells.

Part of this is expected and not a defect: mobility and duration are genuinely associated
(companion report §9.2, Spearman −0.51), and if the F1 split is a mobility split it *must*
be partly predictable from duration. The companion report's shortening experiment shows the
association is not a simple finite-length estimation artefact. But "not a simple
finite-length artefact" is much weaker than "not technical", and the 0.919 figure means the
split cannot currently be interpreted as purely biological. §19.1 examines what the split
actually is.

---

## 19. Physical and experimental interpretation

### 19.1 The F1 partition in original units

Best k-means, primary F1 (`interpretation/f1/exploration_and_duration_by_cluster.csv`):

| | Cluster 0 (n = 3,223, 65.2%) | Cluster 1 (n = 1,720, 34.8%) |
|---|---|---|
| `radius_gyration_um` (median) | **0.968** [0.705, 1.315] | **0.145** [0.084, 0.231] |
| `D_effective_100ms` (µm² s⁻¹) | **1.395** [0.907, 2.018] | **0.032** [0.013, 0.140] |
| `duration_s` | 1.277 [0.818, 1.982] | **2.882** [1.178, 14.844] |
| `n_spots` | 54 [35, 84] | **128** [52, 658] |
| `frame_interval_s` | 0.0238 | 0.0200 |

The split is **mobile/exploring versus immobile/confined**, separated by a factor of ~44 in
effective mobility and ~6.7 in spatial extent. Separating descriptors by Kruskal ε²:
`radius_gyration_um` 0.65, `alpha_nonnegative` 0.65, `displacement_autocorr_normalized`
0.64, `D_effective_100ms` 0.61, `trajectory_complexity_index` 0.57, and
`asymmetry_wagner` only **0.03** — shape anisotropy, which owns 17% of the variance as PC2,
plays almost no role in the partition.

Cohen's d on PC1 is **±4.19**, with |d| ≤ 0.23 on every other component: this is a
one-dimensional split along the mobility axis, not a multivariate cluster structure. Taken
with the BIC and gap results (§9.1), the honest description is **a continuous mobility
gradient that k-means is cutting in two**, not two discrete populations.

The immobile cluster has **longer** trajectories (2.88 s vs 1.28 s; 128 vs 54 detections),
exactly as the D–duration association predicts, and it is the main driver of the
predictability result in §18.3.

**Residual acquisition-frequency dependence.** Even with mobility measured at a fixed
100 ms physical lag, cluster prevalence still varies across frame intervals, with a maximum
prevalence range of **0.476** (primary) and **0.780** (extended). The descriptor-level
correlations show why the fixed-lag choice helped but did not eliminate the issue: the
frame-interval association is far weaker for `D_effective_100ms` than for the one-frame
`D_app_lag1`, but the two acquisition speeds were also used for different wells, so
frequency is partly confounded with experiment.

Representative trajectories with their DC-MSS state sequences and cluster-averaged MSD
curves (exact frame lags only; gaps spanned, never interpolated) are in `figures/f1/`.

### 19.2 Do F2 and F3 add anything once the state structure is fixed?

This is the test that decides whether §10 is a verdict on the fingerprints or only on the
full-population clustering. Subgroups were analysed only above **n ≥ 200**, with the whole
chain refitted inside each (`interpretation/within_state_clustering.csv`,
`interpretation/subgroup_inventory.csv`).

**Within a fixed DC-MSS dominant state** (k-means, 3 PCs):

| Subgroup | n | F1 | F2 | F3 | F1+F2+F3 |
|---|---|---|---|---|---|
| free | 2,506 | 0.337 | 0.798 | **0.884** | 0.736 |
| immobile | 1,652 | 0.415 | 0.761 | 0.736 | 0.656 |
| confined | 711 | 0.347 | 0.734 | 0.703 | 0.590 |
| *directed* | *77* | — | — | — | *not analysed (below threshold)* |

But these F2/F3 silhouettes are still inflated: within a fixed *dominant* state the
*occupied set* still varies, and the within-subgroup partitions track it at ARI 0.914 (F2),
0.906 (F1+F2+F3) and 0.869 (F3). **F1's within-state partition tracks it at only 0.042** —
F1 is genuinely separating something else.

**Within a fixed occupied-state set** — the strict control, where the state structure is
constant by construction:

| Subgroup | n | F1 | F2 | F3 | F1+F2+F3 |
|---|---|---|---|---|---|
| free only | 2,160 | 0.317 | 0.399 | 0.344 | 0.319 |
| immobile only | 1,326 | 0.382 | **0.650** | 0.429 | 0.419 |
| confined only | 490 | 0.340 | 0.396 | — | 0.354 |
| confined+free | 276 | 0.436 | 0.459 | 0.481 | 0.399 |
| immobile+free | 224 | 0.426 | 0.429 | 0.416 | 0.376 |
| immobile+confined | 223 | 0.414 | 0.466 | 0.330 | 0.369 |

Silhouettes fall to 0.29–0.65 — much weaker, but **not zero**, and the agreement with the
remaining state structure collapses (ARI with `dominant_state` ≤ 0.05 for F1, F2 and
F1+F2+F3). So:

- **Yes, F2 provides characterisation beyond the dominant state.** Within immobile-only
  trajectories it reaches silhouette 0.650 on state-resolved mobility and occupancy
  detail — the best within-state-set result in the study.
- **Yes, F3 distinguishes trajectories with the same occupied set but different ordering.**
  Within a fixed state set, F3's partition still tracks `first→final` at ARI **0.551**
  while tracking the dominant state at 0.008. That is precisely "same occupancies,
  different temporal sequence".
- **F1 separates behaviour within every DC-MSS state** at silhouette 0.31–0.45, k = 2, with
  essentially no relation to the labels (ARI 0.042). Weak, but its own.

Six state-set subgroups and three dominant states were large enough; **`directed` (n = 77)
and all multi-state sets beyond pairs were too small** and are reported as untested rather
than omitted.

### 19.3 The multi-state subpopulation

Refitting on the 908 multi-state trajectories: F3's PC1 drops to 22.1% and 90% of variance
needs **7 of 9** components (extended: 24.1%, 8 of 15). Best silhouettes fall to 0.31–0.55,
with k = 2 selected almost everywhere; primary F3 reaches only 0.309 with ARI 0.046 against
the state set.

**This does not establish that the temporal fingerprint is noise.** What it establishes is
that *the current temporal representation is not strongly compressible into a few linear
dimensions*. At least five explanations are consistent with it, and this study does not
separate them:

1. **Genuinely multidimensional temporal behaviour** — switching rate, dwell asymmetry,
   transition direction and mobility trend may be real and largely independent axes.
2. **Continuous rather than discrete phenotypes** — a filled continuum has no low-rank
   linear structure and no clusters, yet is biologically meaningful. The BIC and gap
   results (§9.1) independently favour this reading.
3. **Descriptor uncertainty** — the companion report measured RMSE/IQR 0.881 for
   `half_mobility_change_normalized` and 1.846 for `step_skew`. Noise of that magnitude on
   several descriptors would flatten the eigenvalue spectrum on its own.
4. **Within-trajectory heterogeneity** — a single per-trajectory summary cannot represent a
   particle whose behaviour changes; averaging over a change produces an intermediate value
   belonging to no mode.
5. **Limitations of the descriptor set** — 908 trajectories, mostly with 2–3 runs, may
   simply not contain enough transitions for the chosen descriptors to resolve.

Distinguishing 1–2 from 3–5 requires measurement-error modelling or simulation, which is
proposed in §22, not claimed here.

### 19.4 Experimental conditions

Agreement between cluster labels and experimental factors is near zero: max ARI 0.123
(cell line), 0.035 (condition), 0.017 (well), 0.013 (variant). Prevalence differences do
exist (§18.1), with condition-level Cramér's V up to 0.324.

All condition comparisons use the **well** as the unit of analysis, never the trajectory,
because trajectories from one well share a monolayer, a dilution and an imaging session.
Track-level χ² values are reported alongside but explicitly flagged as anticonservative
(`interpretation/condition_association_*.json`).

No biological claim is made. In particular, nothing here establishes viral attachment,
internalisation or infection, and the disappearance of a particle is not evidence of entry.

---

## 20. Recommended candidate models

Rather than one automatically selected winner, candidates were drawn through **12
explicit lenses**, each answering a different question
(`interpretation/model_shortlist.csv`, `.md`). 29 entries, 25 distinct partitions, drawn
from a comparison table of 1,116 partitions.

The "technical predictability" column is balanced accuracy of a leave-one-well-out
classifier that sees **only** technical covariates — never the fingerprint. Its baseline
(the prior) is given beside it; a value at baseline means cluster membership cannot be
recovered from acquisition artefacts at all, and a value far above it is a warning.

| Lens | Model | k | silhouette | noise | subsample ARI | generalisation ARI | ARI state-set | technical predictability (baseline) |
|---|---|---|---|---|---|---|---|---|
| **A** original screen | primary F3, canonical, 3 PCs, k-means | 10 | 0.850 | 0 | 0.990 | 0.992 | **0.962** | 0.236 (0.100) |
| **B** label-independent | **primary F1, canonical, all, HDBSCAN** | 2 | 0.689 | 0.296 | 1.000 | 1.000 | **0.423** | **0.987 (0.500)** |
| **C** best generalisation | extended F1+F3, canonical, all, HDBSCAN | 3 | 0.492 | 0.252 | 1.000 | 1.000 | 0.912 | 0.748 (0.333) |
| **D** least redundant with DC-MSS | **primary F1, weighted, 3 PCs, k-means** | 2 | 0.552 | 0 | 0.994 | 0.996 | **0.423** | **0.919 (0.500)** |
| **E** density-based, noise < 15% | primary F2+F3, reduced, 3 PCs, HDBSCAN | 7 | 0.829 | 0.027 | 1.000 | 1.000 | 0.959 | 0.320 (0.143) |
| **F** most parsimonious | primary F3, weighted, 3 PCs, GMM | 6 | 0.839 | 0 | 1.000 | 1.000 | 0.962 | 0.402 (0.167) |
| **G** robust scaling | extended F1+F3, robust, 3 PCs, Ward | 2 | 0.852 | 0 | — | — | 0.787 | **0.500 (0.500)** |
| **H** block-weighted | primary F1+F3, weighted, all, HDBSCAN | 3 | 0.552 | 0.188 | 1.000 | 1.000 | 0.897 | 0.716 (0.333) |
| **I** redundancy-reduced | primary F2+F3, reduced, pc90, HDBSCAN | 9 | 0.698 | 0.067 | 1.000 | 1.000 | — | 0.239 (0.111) |
| **I′** redundancy-reduced, combined | primary F1+F2+F3, reduced, all, GMM | 5 | 0.510 | 0 | 1.000 | 1.000 | 0.917 | 0.479 (0.200) |
| **J** Approach B | primary F2+F3, B/3-per-block, HDBSCAN | 8 | 0.834 | 0.059 | — | — | — | 0.287 (0.125) |
| **K** 90% variance | primary F2+F3, reduced, pc90, HDBSCAN | 9 | 0.698 | 0.067 | 1.000 | 1.000 | — | 0.239 (0.111) |
| **L** rare cluster < 1% | primary F2+F3, reduced, pc90, HDBSCAN | 9 | 0.698 | 0.067 | 1.000 | 1.000 | — | smallest cluster 0.98% |

Read as ratios to baseline, the warning is concentrated in exactly one place: the F1
models (lens B 1.97×, lens D 1.84×, lens C 2.25×, lens H 2.15×). Every F2/F3-containing
model sits at 2.0–2.4× a *much* smaller baseline, i.e. mildly above chance, and the
robust-scaled model G sits **exactly at chance (0.500 vs 0.500)** — its two-way split
carries no recoverable technical signature at all. That is a point in G's favour that
silhouette alone would never have surfaced, and it is why the shortlist is multi-lens.

### Three candidates worth carrying forward, with their trade-offs

**Candidate 1 — primary F1, 2 clusters (lens B/D).**
*For:* the only representation that does not restate the DC-MSS labelling (ARI 0.423);
physically transparent (a 44-fold mobility contrast); perfectly stable; the most robust to
scaling choice (ARI 0.910); fully interpretable in original units.
*Against:* **91.9–98.7% predictable from technical variables alone**; Cohen's d ±4.19 on PC1
alone means it is a cut through a continuous gradient, not a discrete structure; k = 2 adds
little beyond thresholding mobility. The HDBSCAN form of this candidate also leaves
**29.6% of trajectories unassigned**, which is itself a statement that much of the
population does not belong to either mode — consistent with a continuum. The k-means form
(lens D) assigns everything but only by construction.

**Candidate 2 — F2 within fixed occupied-state set, immobile-only (§19.2).**
*For:* the strongest evidence that a fingerprint adds information beyond the labelling
(silhouette 0.650 with ARI ≤ 0.05 against the state structure); 1,326 trajectories.
*Against:* a subgroup analysis, not a global model; F2 descriptors have **no perturbation
reliability evidence at all**; needs replication on the full dataset.

**Candidate 3 — primary F2+F3, reduced manifest, HDBSCAN (lens E/K/L).**
*For:* density-based, so it does not force a partition; low noise (2.7–6.7%); perfectly
stable; contains a rare but **stable** sub-1% cluster (Jaccard ≥ 0.5,
`interpretation/rare_but_stable_clusters.csv`) worth inspecting.
*Against:* ARI 0.959 with the occupied-state set — it is largely the labelling.

**A fourth, raised by the predictability analysis — extended F1+F3 under robust scaling,
2 clusters (lens G).**
*For:* the highest silhouette of any F1-containing model (0.852), and the only shortlisted
model whose membership is **exactly at chance** under technical prediction (0.500 vs 0.500)
— the one candidate on which the §18.3 objection has no purchase.
*Against:* it exists only under robust scaling, the single most consequential and least
principled preprocessing choice (§17.5); it is a Ward partition, so its generalisation
rests on an approximate projection and was not measured; and it still tracks the occupied
state set at ARI 0.787. It is a lead to test, not a result.

**Rare clusters** were neither auto-accepted nor auto-excluded. Those below 1% prevalence
with per-cluster Jaccard ≥ 0.5 are listed for investigation; the unstable small clusters
(e.g. n = 34 at Jaccard 0.005) are flagged as artefacts.

---

## 21. Limitations

**About the clustering**

1. **The dominant result is negative**: on this sample the fingerprints do not yield
   discrete clusters beyond the DC-MSS state structure. BIC selects k = 10–29, the gap
   statistic has no interior solution, and the F1 split is one-dimensional.
2. **Failure to find stable discrete clusters does not establish the absence of meaningful
   continuous behavioural variation.** The mobility gradient in §19.1 is real and
   continuous; it is simply not cluster-shaped.
3. **High agreement with the DC-MSS labels does not establish that F2 and F3 are
   uninformative** — §19.2 shows they are, once the state structure is held fixed.
4. **Limited PCA compressibility does not establish noise** (§19.3).
5. **Silhouette is unreliable here** and was deliberately not used as the sole criterion.
6. **Results are conditional on scaling.** For the extended representations, standard vs
   robust scaling gives essentially unrelated partitions (ARI 0.029–0.31).

**About confounding**

7. **Low ARI with well identity does not rule out batch effects.** Prevalence varies
   strongly by movie (Cramér's V up to 0.666) and well.
8. **The F1 partition is largely predictable from technical variables** (0.919–0.987).
9. **Acquisition frequency still matters** after the fixed-lag mobility choice (prevalence
   range 0.476–0.780), and is partly confounded with experiment.
10. **The shortening experiment argues against a simple finite-length explanation for the
    D–duration association, but does not exclude all estimator-related effects** — it tested
    one mechanism, on gap-free, long, non-representative reference trajectories.

**About the data and scope**

11. **5,000 of 77,184 trajectories (6.5%).** Everything inherits that sampling error.
12. **F2 has no perturbation reliability evidence** (would require re-running DC-MSS).
13. **Directed motion is untestable here**: n = 77 as a dominant state, below threshold.
14. **The primary temporal descriptor is the least reliable measured** (RMSE/IQR 0.881);
    `step_skew` is worse (1.846).
15. **Everything rests on the "All" analysis of `class_final`**, which is not comparable
    with the "Land" analysis.
16. **Ward's generalisation numbers rest on an approximate nearest-centroid projection.**
17. **No biological conclusion is supported.** Successful clustering does not establish
    attachment, internalisation or infection.

---

## 22. Proposed next steps

**Reframe the question from clusters to gradients.** The evidence favours continuous
variation. Characterise the mobility axis as a continuum — its distribution, its
dependence on condition at the well level, and whether it is bimodal — instead of
thresholding it.

**Resolve the duration confound directly.** Two designs would do it without discarding
signal: (i) analyse within narrow duration strata and test whether the F1 structure
survives; (ii) use fixed-length windows from within long trajectories so every particle
contributes a comparable observation.

**Give F2 a reliability basis.** The only honest route is re-running DC-MSS on perturbed
trajectories. Until then every F2 result carries an untested-robustness caveat.

**Model measurement error explicitly** to separate explanations 1–2 from 3–5 in §19.3 —
e.g. propagate the measured per-descriptor RMSE through the PCA to predict how flat the
spectrum should be under noise alone, and compare with the observed spectrum.

**Pursue the two positive leads**: F2 within immobile-only trajectories (silhouette 0.650),
and F3's within-state-set ordering signal (ARI 0.551 with first→final).

**Scaling up to the full 77,184 trajectories** — note the following, which differ
materially from the screening sample:
- exact silhouette is O(n²); at 77k it needs subsampling with a documented scheme;
- Ward's O(n²) memory is infeasible at 77k — use k-means/GMM/HDBSCAN, or Ward on
  subsamples with an explicit projection rule;
- HDBSCAN scales acceptably but `approximate_predict` cost grows;
- the rare subgroups that were below threshold here (directed, n = 77; multi-state sets
  beyond pairs) would reach several thousand trajectories and become analysable — this is
  the single strongest argument for the full dataset;
- the well-level design stays at 23 wells, so **between-condition statistical power does
  not improve** with more trajectories; only within-condition resolution does.

---

## 23. Addendum — revised interpretation of these results (added after review)

*This section was added after the analysis was complete, at the user's direction, to
record a revised reading of the results above. **No numerical result in sections 1–22 has
been changed, recomputed or restated.** What changes is the interpretive weight placed on
them. Where this section disagrees with an interpretation offered earlier, this section
takes precedence.*

### 23.1 DC-MSS operates on segments; the fingerprints describe whole trajectories

Sections 10 and 21 treated high agreement with the DC-MSS state structure as the study's
central negative finding. That framing conflates two different objectives.

DC-MSS classifies **segments**. The fingerprint framework describes **complete
trajectories**. In this sample 81.84% of trajectories occupy a single state, so a
trajectory-level summary of a single-state particle *is* largely a description of that
state. Under those conditions, high agreement between a trajectory-level clustering and
the occupied-state set is close to arithmetically unavoidable — it is a consequence of the
population composition, not a failure of the representation.

High agreement should therefore not be read as a negative result by itself. Four distinct
objectives need to be kept apart:

1. **Recovery of established motion regimes** — what the ARI ≈ 0.96 results in §10 measure.
2. **Additional physical characterisation within those regimes** — what §19.2 measures,
   and where F1 (silhouette 0.31–0.45, ARI 0.042 with the state set) and F2 within
   immobile-only trajectories (silhouette 0.650) are positive.
3. **Characterisation of complete multi-state trajectories** — barely addressed here; the
   multi-state population was only 908 trajectories (§19.3).
4. **Biological associations of the resulting phenotypes** — not addressed at all in this
   report beyond the near-zero ARI values of §19.4, which are a weak and probably
   inappropriate instrument (see §23.6).

A concrete example of why (1) is not worthless: if a virus preferentially exhibits
persistent confined motion on a particular cell line, that is a meaningful biological
finding whether or not DC-MSS already named the confinement. The appropriate test of the
fingerprints is not independence from DC-MSS but **what they add beyond a simple
DC-MSS summary** — a comparison this report does not make, and which is deferred to the
full-dataset analysis.

### 23.2 The multi-state question was under-powered, not answered

The potential added value of F2 and especially F3 lies in distinguishing trajectories that
occupy the **same** states with **similar** occupancies but follow different temporal
courses — free→confined→immobile against immobile→confined→free; repeated free/immobile
alternation against persistent free motion ending in abrupt immobilisation; intermittent
restriction against sustained restriction. Occupancies alone cannot separate any of these
pairs.

The global agreement figures in §10 say nothing about this. They measure whether the
clustering recovers *which* states were occupied, which is a different question from
whether it distinguishes *orderings* of the same states.

The evidence that does bear on it is §19.2: within a fixed occupied-state set, F3's
partition still tracks the first→final sequence at **ARI 0.551** while tracking the
dominant state at 0.008. That is a genuine positive signal for temporal characterisation,
and it was reported as a secondary result when it should have been a primary one.

It rests on 908 multi-state trajectories out of 4,943 — too few to resolve the behaviours
listed above. The honest statement is that the multi-state question is **under-powered in
this sample, not answered negatively**. The examples above are illustrations of
potentially meaningful behaviour, not a set of classes a clustering must recover.

### 23.3 Within-state clustering is a complementary probe, not the main strategy

Section 19.2 is the report's strongest evidence, but it should not be read as a
recommendation to partition the dataset by state before clustering. State occupancy, and a
particle's tendency to remain in one state, are themselves potentially important
biological characteristics. Splitting on state removes that information from the primary
analysis.

The right role for within-state clustering is **follow-up to a specific question** — for
instance, if one virus shows greater confinement prevalence than another, then asking
whether their mobility or geometry *within* confined motion also differs. The separate
multi-state analysis is the exception, because it addresses the distinct question of
whether temporal behaviour is masked by the single-state majority.

### 23.4 Duration and detection count are not unambiguously technical

Section 18.3 is the strongest caveat in this report, and it was stated too strongly. The
leave-one-well-out classifier recovering the F1 split at 91.9–98.7% balanced accuracy is a
real and important measurement. But the conclusion drawn from it — that the split "cannot
currently be interpreted as purely biological" — rested on calling the predictors
technical, and several of them are not cleanly so.

`msd_logfit_r2` (ε² 0.609, by far the largest effect) is explicitly **motion-derived**:
the companion report measured its median at 0.471 for immobile-dominant and 0.995 for
free-dominant trajectories. Fit quality tracks mobility. Predicting a mobility split from
fit quality is close to circular, and tells us much less about artefacts than the raw
number suggests.

Duration and detection count are also not purely instrumental. Rapid particles may be
preferentially lost by the tracking algorithm; slow particles may remain observable
longer; persistent interactions with the surface may *cause* longer observation.
Localisation uncertainty and motion blur affect apparent mobility in a
mobility-dependent way. Each of these makes duration partly a **consequence of the
behaviour being measured**.

Four categories should be distinguished, and §18.2 merged them:

| Category | Variables here | Interpretation if associated with a cluster |
|---|---|---|
| **Acquisition parameters** | `frame_interval_s` (ε² 0.099) | genuinely technical; set by the experimenter |
| **Tracking / observation quality** | `gap_fraction` (0.017), `n_gap_events` (0.085), `bad_window_fraction` (0.044), `max_consec_missing` (0.020) | largely technical |
| **Observation history** | `duration_s` (0.180), `n_spots` (0.199), `n_lag1_pairs` (0.188), `start_frame` (0.027) | **mixed** — partly instrumental, partly a consequence of particle behaviour |
| **Motion-derived diagnostics** | `msd_logfit_r2` (**0.609**) | **not technical**; a property of the motion regime |

Read this way, the clean technical variables contribute little (ε² ≤ 0.10), the dominant
predictor is motion-derived, and the intermediate category is genuinely ambiguous. The
revised conclusion is that **the F1 split is strongly entangled with observation history
and fit quality, and this analysis cannot separate instrumental cause from behavioural
cause** — which is weaker than "largely technical".

The shortening experiment (companion report §12) argues against a simple upward
finite-length bias in apparent D. It does not distinguish biological retention from
tracking selection, and it does not exclude other estimator effects.

Accordingly: duration-associated physical descriptors should **not** be residualised
against duration, duration-associated clusters should not be discarded, and their physical
differences should not be labelled artefacts. Fixed-duration analysis is a useful later
sensitivity experiment, but it cannot replace complete-trajectory clustering, because
truncation both discards temporal information and selects for particles that survive long
enough to be truncated.

### 23.5 Evidence for a dominant axis is not evidence about modality

Section 19.1 concluded that the F1 structure is "a continuous mobility gradient that
k-means is cutting in two". The first half of that is well supported; the second half
over-reaches. Four specific over-readings:

- **Cohen's d = ±4.19 on PC1 does not establish continuity or bimodality.** A large
  standardised separation is equally consistent with two genuine modes and with a
  threshold through a unimodal distribution. It measures separation, not shape.
- **BIC selecting k = 10–29 and the gap statistic having no interior solution do not
  prove the absence of motion phenotypes.** A Gaussian mixture needs many components to
  approximate one non-Gaussian continuous distribution, so a large selected k is evidence
  about *Gaussianity*, not about the number of biologically meaningful groups.
- **HDBSCAN's 29.6% noise assignment is not measurement noise.** It means those points lie
  in lower-density regions at the chosen parameters. Treating them as biologically
  irrelevant, as §20 implicitly did, is unwarranted.
- **PC2 carrying 17.0% of variance while contributing ε² 0.03 to the partition does not
  make geometry biologically irrelevant.** `asymmetry_wagner` is a nearly pure anisotropy
  axis almost orthogonal to mobility; the correct reading is that it is *overshadowed by*
  stronger mobility variation in this particular partition, not that it carries no
  information. It should be retained and characterised continuously.

Properly testing modality requires tools this study did not use — dip tests, explicit
mixture-versus-unimodal comparison, or density estimation along PC1. The supported claim
is narrower: **F1 is dominated by one mobility/exploration axis (72.3% of variance), and
the k = 2 partition is essentially a cut along that axis.** Whether the underlying
distribution is unimodal, bimodal or multimodal is **not determined here**.

The general implication is that continuous physical characterisation should be carried
alongside clustering, not replaced by it.

### 23.6 Biological evaluation was not actually performed

Section 19.4 reported near-zero ARI between cluster labels and experimental factors
(cell line 0.123, condition 0.035, variant 0.013) and the prevalence differences of
§18.1 (condition Cramér's V up to 0.324), and drew no biological conclusion.

Low ARI with a condition label is close to meaningless as a test of biological difference.
ARI asks whether the clustering *is* the condition partition — whether every Wuhan
trajectory lands in one cluster and every Omicron trajectory in another. Nobody expects
that. The biologically meaningful question is whether the **distribution over clusters
differs between conditions**, which ARI cannot express and which this report never
measured properly.

The prevalence figures were also never analysed at the correct unit. All condition
comparisons here are pooled over trajectories within a condition; with 23 wells and three
imaging sessions, the well is the replicate, and between-well variability under the same
condition was never compared against between-condition variability.

Preliminary visual inspection of the prevalence figures in `figures/confounding/` suggests
differences between Calu-3 and LLC-MK2, possible enrichment of some extended F2/F3
clusters in NL63, similar tendencies between active and inactive NL63 in some
representations, substantial differences between Calu-3 D1 and D2, and possible reversal
of some Wuhan–Omicron contrasts between D1 and D2. **These are exploratory visual
impressions, not results.** They are recorded here as hypotheses for the full-dataset
analysis and deliberately carry no numbers, because no verified prevalence table was
computed at the well level for them.

Two design facts constrain any such comparison and are documented here for the record:

- **Cell line is partly confounded with session.** LLC-MK2 appears only in session
  240228_LLC_D1; Calu-3 appears in 240305_Calu3_D1 and 240313_Calu3_D2. A Calu-3/LLC-MK2
  difference cannot be attributed to the cell line.
- **Calu-3 D1 and D2 are intended biological repetitions** of the same conditions, which
  makes their agreement the single most important reproducibility question for the full
  dataset.

### 23.7 Net effect on the conclusions of this report

| Section 21 limitation | Status after this review |
|---|---|
| "The dominant result is negative" | **Overstated.** High agreement with DC-MSS is largely a consequence of an 81.84% single-state population; it is not by itself a negative result (§23.1). |
| "Failure to find discrete clusters does not establish absence of continuous variation" | Stands, and is reinforced — the modality of the distribution is genuinely undetermined (§23.5). |
| "High agreement with DC-MSS does not establish F2/F3 are uninformative" | Stands, and should have been given more weight (§23.2). |
| "The F1 partition is largely predictable from technical variables" | **Weakened.** The dominant predictor is motion-derived; clean technical variables contribute ε² ≤ 0.10 (§23.4). |
| "Low ARI with well identity does not rule out batch effects" | Stands. |
| "No biological conclusion is supported" | Stands — but because the appropriate analysis was never run, not because it was run and came out null (§23.6). |

The summary stated at the top of this report should therefore be read as: *the
fingerprints largely recover the DC-MSS state structure on a sample where 81.84% of
trajectories occupy one state; the evidence that they add characterisation beyond it is
positive but limited; and the biological question was not tested.*

---

## Code and outputs

| Path | Contents |
|---|---|
| `fingerprint/vfp/` | `manifests.py`, `preprocess.py`, `pca_tools.py`, `cluster.py`, `checkpoint.py`, `viz.py`, `io.py`, `config.py` |
| `fingerprint/run/s2…s15` | the analysis stages, in order |
| `manifests/` | feature manifests, redundancy drops and the reduction plan |
| `preprocessing/` | 196 matrices, availability, populations, transformation diagnostics, conditional redundancy evidence, superseded matrices |
| `pca/` | variance, loadings, correlation loadings, scores, component selection, parallel analysis, isometry, QC association |
| `clustering/` | 12,834 partitions, labels, discreteness and nearest-neighbour diagnostics, extended-k BIC, gap statistic |
| `stability/` | seed, subsample, per-cluster, well hold-out, sensitivity, checkpoints |
| `comparison/` | agreement with reference and encoded structure, categorical-removal effect, cross-representation ARI |
| `interpretation/` | profiles, within-state clustering, confounding, F1 deep dive, primary-vs-extended, shortlist |
| `figures/` | `pca/`, `clustering/`, `confounding/`, `f1/`, `interpretation/` |

All original cleaning, screening and reliability outputs are unmodified.
