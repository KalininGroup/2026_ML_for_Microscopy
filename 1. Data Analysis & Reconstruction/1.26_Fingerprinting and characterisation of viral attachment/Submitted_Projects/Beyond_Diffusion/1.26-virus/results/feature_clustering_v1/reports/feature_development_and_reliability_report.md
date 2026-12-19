# Feature development and reliability analysis

**Single-virus surface-dynamics dataset (SARS-CoV-2 and HCoV-NL63, Calu-3 and LLC-MK2)**

Reconstruction, independent verification and audit of everything implemented between the
data-cleaning report and the start of the clustering analysis.

| | |
|---|---|
| Input datasets | `cleaned_data/datasets/`, `cleaned_data/spots/`, `cleaned_data/qc/` |
| Reconstructed pipelines | `feature_screen_all_5000_42/`, `feature_corrections_reliability_v1/`, `feature_temporal_downsampling_v1/` |
| New outputs | `cleaned_data/feature_clustering_v1/review/` |
| Verification result | **107 of 107 reported findings independently reproduced** |
| Environment | Python 3.11.7, numpy 1.26.4, pandas 2.1.4, scipy 1.12.0, scikit-learn 1.2.2, pyarrow; hdbscan 0.8.38.post2 added for the clustering stage |

Everything stated below as a *verified* number was recomputed from the saved Parquet/CSV
outputs and the notebook source code during this audit; the full check list with reported
and observed values side by side is `review/verification_checks.csv`. No previously
produced file was modified or overwritten.

---

## 1. Scientific motivation

The dataset records individual fluorescently labelled virus particles diffusing on and
near the apical surface of live epithelial cells. The organisers' processing chain
(TrackMate detection and linking, then DC-MSS segmentation) already assigns every
trajectory a sequence of motion states — *immobile*, *confined*, *free*, *directed* — and
a diffusion coefficient per segment. The question this project asks is one level above
that: **can single particles be described by a reproducible, low-dimensional
"fingerprint" of their surface dynamics, and does that fingerprint reveal behavioural
classes that the four-state labelling does not already encode?**

Three considerations shape the whole design.

1. **The state labels are a model output, not ground truth.** DC-MSS is a
   moment-scaling-spectrum classifier applied to short, noisy trajectories; the cleaning
   report already demonstrated that the organisers' *reclassification* step, which
   converts DC-MSS classes into `class_final`, uses a data-driven threshold that differs
   between the "All" and "Land" analyses and relabels 69.7% of DC-MSS-confined segments
   under "All" against only 23.8% under "Land" on identical diffusion coefficients.
   Any descriptor built on `class_final` inherits that choice. The fingerprint framework
   therefore deliberately includes a block (F1) that never looks at the labels.

2. **Trajectory length and frame rate vary enormously, and most descriptors are
   length-biased.** The cleaned dataset mixes acquisitions at ≈20, 24, 33 and 50 ms per
   frame, and retained trajectories run from 20 to several thousand detections. A
   descriptor that is systematically larger for longer trajectories will produce clusters
   that are, in substance, length classes. Quantifying and controlling this is a
   first-class objective, not an afterthought.

3. **A fingerprint is only useful if it is reproducible.** Before any descriptor is used
   for clustering it must survive the perturbations the microscope itself imposes:
   missing detections, limited observation time, and limited temporal resolution. The
   three perturbation experiments in sections 11–13 exist for exactly this reason, and
   they are what ultimately decided the primary feature list.

> **Scope note.** This report documents descriptor construction, correction and
> reliability. It makes no biological claims. In particular, nothing here establishes that
> a particle that stops being detected has entered the cell, and no cluster or descriptor
> value is interpreted as evidence of infection.

---

## 2. Dataset and sampling

### 2.1 The cleaned dataset

All feature work starts from the outputs of the cleaning stage, none of which were
modified:

| Quantity | Verified value |
|---|---|
| Dataset A — retained trajectories (all analyses) | **77,184** |
| Dataset B/C — landing trajectories | **69,822** |
| Non-landing trajectories | **7,362** |
| Segments, "All" analysis | **163,849** |
| Experimental wells | **23** |
| Detected positions retained | **19.95 million** |

`track_id` is unique in Dataset A, and the landing set is an exact subset of Dataset A
(both verified). The cleaning thresholds recorded in the saved configuration were also
re-read and confirmed against the data: `MIN_SPOTS = 20`, `MIN_DURATION_S = 0.25`,
`MAX_GAP_FRAC = 0.20`, `MAX_UNCLASSIFIED_FRAC = 0.0`, `LOCAL_WINDOW_S = 0.5`,
`BAD_WINDOW_GAP_THRESHOLD = 0.30`, `MAX_BAD_WINDOW_FRAC = 0.10`. The observed minima and
maxima in the retained data respect all three numerical thresholds.

### 2.2 The screening sample

Feature development was carried out on a stratified random sample of **5,000**
trajectories drawn from Dataset A with seed 42 (`feature_screen_all_5000_42/`). Verified
properties:

- the sample is a subset of Dataset A;
- the per-well allocation is within **1 trajectory** of a strictly proportional quota
  (largest observed deviation 0.590 of a trajectory);
- every sampled trajectory was successfully processed — **0 extraction errors**.

The sample composition drives much of what follows:

| Property | Verified value |
|---|---|
| Single-state trajectories (one DC-MSS state occupied) | **81.84%** (4,092) |
| Multi-state trajectories | **908** |

**This 82/18 split is the single most consequential property of the dataset for feature
design.** For a single-state trajectory, most temporal descriptors are not merely missing
— they are *structurally constant*: there are no transitions, the longest run is the whole
trajectory, and the occupancy vector is a unit vector. Any analysis that treats F3 as a
generic continuous feature block will spend most of its resolving power separating
single- from multi-state particles.

### 2.3 Grouping structure

Trajectories are nested: particle → movie → well → (cell line × virus × virus state).
Trajectories from the same well share the same cell monolayer, the same virus dilution and
the same imaging session. **They are not independent biological replicates**, and every
uncertainty statement in this report that involves between-condition comparison uses the
well, not the trajectory, as the unit of analysis.

---

## 3. The three-fingerprint framework

The 274 candidate descriptors are organised into three blocks that differ in *what
information they are allowed to use*, not merely in subject matter.

| Block | n | Information used | Rationale |
|---|---|---|---|
| **F1 — state-independent physical** | 63 | Coordinates and frame numbers only | Completely independent of DC-MSS and of the organisers' reclassification threshold. If F1 alone recovers structure, that structure cannot be an artefact of the *labelling* — though it can still be technical in origin, and the clustering report finds that it largely is. |
| **F2 — state-based** | 121 | DC-MSS `class_final` segment labels, their durations and their supplied diffusion coefficients | Compresses the segmentation into per-trajectory summaries: how much time in each state, and how fast within each state. |
| **F3 — temporal evolution** | 90 | The *order* of states and the time course of mobility | Captures behaviour that is invisible to a time-averaged summary: switching, dwell times, early-versus-late mobility. |

Verified counts: F1 **63**, F2 **121**, F3 **90**, total **274**.

The three blocks are intentionally *overlapping in subject but disjoint in evidence*. F1
and F2 both quantify mobility, but F1 does so from raw displacements and F2 from the
DC-MSS segment coefficients. Comparing the two is therefore a direct test of how much the
segmentation adds — and section 9 shows that, for the global mobility summary, it adds
almost nothing (Spearman 0.99).

---

## 4. Mathematical and physical definitions

Full definitions for all **344** catalogued descriptors are in
`review/feature_catalogue.csv` (one row per descriptor: definition, units,
interpretation, support requirement, missing-frame treatment, degenerate cases, duration
and frequency dependence, availability, redundancy and reliability evidence, limitations,
selection status). This section states the conventions and the definitions that matter for
the selected features.

### 4.1 Conventions that are easy to get wrong

- **Units.** Positions in µm, time in s, diffusion coefficients in µm² s⁻¹.
- **Duration.** `duration_s = (end_frame − start_frame) × frame_interval_s`. This is the
  *observation window*, not `(n_spots − 1) × dt`; the two differ whenever detections are
  missing.
- **Segment indices.** DC-MSS `start_idx`/`end_idx` are **1-based inclusive indices into
  the detected points**, not frame numbers, and adjacent segments **share their boundary
  point**. Treating them as frame numbers, or as half-open ranges, silently corrupts every
  state-resolved descriptor.
- **Missing detections are absent rows**, never NaN rows. A gap is an absence in the frame
  sequence.
- **The lag convention.** For a lag of *k* frames, only position pairs whose actual frame
  difference equals *exactly k* are used. Gaps may be *spanned* — a pair separated by
  exactly *k* frames counts even if frames in between are missing — but coordinates are
  **never interpolated**. One-frame-step statistics and turning angles additionally require
  genuinely adjacent frames.
- **Support thresholds.** `MIN_PAIRS = 8` for displacement statistics,
  `MIN_MOMENT_PAIRS = 20` for moment-scaling quantities, `MIN_FIT_LAGS = 3` for MSD fits,
  maximum fitted lag `MAX_MSD_LAG_S = 0.20 s` and additionally capped at `duration/4`.
  Below threshold the descriptor is **missing, not zero**.

### 4.2 Mean squared displacement and the mobility descriptors

For lag *k* and the set *P(k)* of pairs exactly *k* frames apart,

$$\mathrm{MSD}(k) = \frac{1}{|P(k)|}\sum_{(i,j)\in P(k)} \lVert \mathbf{r}_j - \mathbf{r}_i \rVert^2 .$$

Three *physical* lags are of interest — 50, 100 and 200 ms — but a movie's frame interval
rarely divides them exactly. The pipeline therefore records, for each target lag, the MSD
at the nearest available integer frame lag, accepted only if it lies within
`LAG_REL_TOL = 15%` of the target (`msd_{50,100,200}ms_um2`), and separately an
*interpolated* value obtained by linear interpolation **in the MSD-versus-lag curve** of
the same trajectory (`interpolated_msd_{50,100,200}ms_um2`). The interpolation is between
two genuinely measured lags; no coordinate is ever interpolated.

From these, the descriptor used throughout the clustering work:

$$D_{\mathrm{eff}}(\tau) = \frac{\mathrm{MSD}_{\text{interp}}(\tau)}{4\tau},\qquad \tau = 0.10\ \mathrm{s}.$$

This is an **effective, timescale-explicit mobility**, not an assertion that the motion is
Brownian. It is defined for any trajectory whose MSD curve brackets 0.1 s, and — crucially
— it is tied to a *physical* lag rather than to the frame rate, which is why it survives
temporal downsampling (section 13).

Related F1 quantities: `D_app_lag1` = mean squared one-frame displacement / (4·dt) (frame-rate
dependent by construction); `D_linear`, `alpha` and `D_alpha` from a log–log fit
MSD(τ) = 4·D_α·τ^α over the admissible lag range; `mss_slope` from the moment-scaling
spectrum. `alpha_nonnegative` and `D_alpha_nonnegative` repeat the fit under the constraint
α ≥ 0.

### 4.3 Geometry, shape and directionality (F1)

`radius_gyration_um` (root-mean-square distance from the trajectory's own centroid);
`net_displacement_um`, `path_observed_um`, `straightness_observed`,
`efficiency_observed`; `max_excursion_um`, bounding-box side lengths and diagonal; convex
`hull_area_um2` / `hull_perimeter_um`; `asymmetry_wagner` (an anisotropy measure built
from the eigenvalues of the position gyration tensor, **adapted from** the Wagner-type
asymmetry index rather than reproducing any published implementation line for line);
`projected_position_kurtosis_pearson`; `fractal_dimension_observed` and the derived
`trajectory_complexity_index`; `turn_mean_cos` and `turn_circular_variance` from turning
angles at genuinely adjacent frame triplets; `displacement_autocorr_lag1`;
`trappedness_proxy_raw`.

Two of these required correction and are discussed in section 10.

### 4.4 State-based descriptors (F2)

Occupancies are computed three ways and all three are retained:
`original_frac_<state>` (as supplied), `point_interval_frac_<state>` (fraction of detected
points) and `time_frac_<state>` (fraction of observation **time**, the version used
downstream). `occupancy_entropy` is the Shannon entropy of the four time fractions
normalised by log 4. `dominant_state`, `dominant_frac`, `n_distinct_states` and
`restricted_time_frac` complete the composition summary.

For each of {global, immobile, confined, free, directed}: median, time-weighted mean and
SD of the supplied segment D; the same three for the MSS slope; medians of the six
generalised moment coefficients and scaling powers; and per-state `D_app_lag1`,
`step_median_um`, `speed_median_um_s` recomputed from coordinates. Plus
`confined_radius_median_um` / `_sd_um`.

### 4.5 Temporal descriptors (F3)

Segment-sequence quantities: `n_state_runs`, `n_transitions`, `switching_rate_per_s`,
`has_switch`, `first_state`, `final_state`, `first_transition`, `first_state_duration_s`,
`last_state_duration_s`, `longest_run_fraction`, `time_to_first_transition_s`, dwell-time
statistics, the 12 directed transition counts/rates/conditional probabilities,
`transition_entropy`, `n_toward_immobile`, `n_away_immobile`, `n_immediate_reversals`,
per-state dwell medians and maxima, and first-passage times to each state.

Mobility-evolution quantities compare an early and a late window:
`early_D_app`, `late_D_app`, `late_minus_early_D`, `late_over_early_D`, plus
`local_D_sd` and `local_D_slope_per_s` from a sliding window.

Two naming facts, verified against the parquet files:
- the perturbation-experiment tables store these with a `temporal__` prefix;
- the base `early_D_app`, `late_D_app`, `late_minus_early_D`, `late_over_early_D` are
  **numerically identical** to the `fixed500ms_*` variants, because the base definition
  uses the same fixed 0.5 s window.

### 4.6 The DC-MSS reproduction estimator

To test how the organisers' diffusion coefficients were computed, the audit uses

$$D_{\text{5lag}} = \frac{1}{4}\exp\!\left(\frac{1}{5}\sum_{k=1}^{5}\ln\frac{\mathrm{MSD}(k)}{k}\right),$$

i.e. the geometric mean of MSD(k)/k over the first five lags, divided by 4. This mirrors
the DC-MSS MATLAB routine. It is evaluated in two ways — **gap-aware** (lag = true frame
difference) and **compressed** (lag = index difference among detected points, i.e. missing
frames are ignored and the sequence is treated as contiguous). Section 8 shows that only
the second reproduces the supplied values.

---

## 5. Feature extraction pipeline

The pipeline as reconstructed from the notebooks (extracted, read-only, to
`fingerprint/notebook_code/`):

1. **Sample** 5,000 trajectories, stratified by well, seed 42.
2. **Load** per-movie spot tables and the segment table for the "All" analysis.
3. For each trajectory, compute **F1** from `(frame, x, y, dt)` alone; **F2** and **F3**
   from the segment sequence plus the coordinates within each segment.
4. Record, alongside every descriptor, the **QC support counters** that say how it was
   computed: number of lag-1 pairs, number of fitted lags, the realised lag for each
   target MSD lag, per-state segment counts and valid-D counts, window fill flags, hull
   rank, autocorrelation pair count, and so on. These 97 QC columns are what make the
   missingness analysis in section 6 possible, and they are never used as clustering
   inputs.
5. **Save** `F1.parquet`, `F2.parquet`, `F3.parquet`, `QC.parquet`,
   `sample_metadata.parquet`, all indexed by `track_id`.

Verified: all 5,000 sampled trajectories were extracted, with **0 errors**, and every
table carries a unique `track_id` index that matches across tables. Throughout this audit
all joins are by `track_id`; nothing is aligned by row position.

A later stage added 65 corrected and supplementary descriptors (section 10) to produce
`F1_augmented` (75 columns), `F2_augmented` (159) and `F3_augmented` (105) in
`feature_corrections_reliability_v1/`. Verified: the augmented tables preserve every
original column **unchanged** (checked value by value for all three blocks), the index
matches the screening tables exactly, no addition collided with an existing name (no `_v2`
renames exist in any augmented feature table), and there were **0 correction errors**.

Catalogue arithmetic, verified: 274 candidates + 65 additions = **339**; the catalogue
file also carries 5 purely derived rows (`D_effective_{50,100,200}ms`, `step_cv_robust`,
`D_ratio_200_over_100ms`) for a total of **344** rows. Those five are deterministic
functions of already-saved columns, computed at load time in `vfp/io.py::add_derived`;
nothing is re-extracted from coordinates.

---

## 6. Availability and missingness

Missingness here is almost never "data loss". It is nearly always **structural**: the
descriptor is undefined for that trajectory given its length, frame rate or state
composition. Treating such a value as zero would be a physical error, and it is not done
anywhere in this project.

### 6.1 Verified availabilities

| Descriptor | Available | Reason for the shortfall |
|---|---|---|
| `msd_50ms_um2` (nearest-lag) | **39.04%** | At dt ≈ 20 ms the nearest frame lag to 50 ms is 3 frames (≈59.9 ms), outside the 15% tolerance; the 24 ms movies pass. |
| `interpolated_msd_50ms_um2` | **100%** | Interpolation between measured lags removes the tolerance problem entirely. |
| `interpolated_msd_100ms_um2` | **100%** | — |
| `interpolated_msd_200ms_um2` | **99.96%** | A handful of trajectories too short to bracket 0.2 s. |
| `fitted_msd_200ms_um2` | **0.00%** | **Structurally empty.** The realised frame intervals are ≈19.9/23.9/33.1/49.8 ms, so the largest supported integer frame lag never reaches exactly 0.200 s (maximum observed `fit_max_lag_s` = 0.19999 s), and the descriptor requires 0.200 s to lie inside the fitted range. |
| `D_effective_100ms` | **100%** | — |
| `step_cv_robust` | **99.76%** | Undefined where the median step length is 0. |
| `displacement_autocorr_normalized`, `alpha_nonnegative`, `trajectory_complexity_index` | **100%** | — |
| `half_mobility_change_normalized` | **98.86%** | Both halves must contain enough adjacent pairs. |
| `third_mobility_change_normalized` | **88.22%** | Thirds are shorter, so more trajectories fail the support threshold. |
| `fixed500ms_mobility_change_normalized` | **68.50%** | A fixed 0.5 s window at each end requires ≥1 s of non-overlapping observation. |

The `fitted_msd_200ms_um2` case is worth stating plainly: **one descriptor in the
catalogue can never be computed on this dataset at all.** It is flagged
`constant_or_empty` and excluded. It is a reminder that a descriptor's definition and the
acquisition settings have to be checked jointly.

The *window-definition* gradient — 68.50% → 88.22% → 98.86% for fixed-0.5 s, thirds and
halves — is the reason the halves definition was adopted for the primary temporal
descriptor despite being the least physically standardised of the three: the alternatives
discard between 12% and 32% of the sample.

### 6.2 Missingness policy

- Structural missingness is **never** imputed with zero.
- Complete-case analysis is used as the baseline, and the trajectories it excludes are
  characterised rather than ignored (see the clustering report, which documents that the
  extended manifest costs 554 of 4,943 trajectories and compares the two groups
  descriptor by descriptor).
- Where a descriptor's availability is itself informative (e.g. a state-conditional
  quantity is missing exactly when the state is absent), that information is carried by
  the occupancy composition instead, which is defined for everyone.

---

## 7. Numerical validation

Each of the following was recomputed from the saved tables during this audit.

| Finding | Verified value | Interpretation |
|---|---|---|
| Trajectories with negative `alpha` | **270** | **98.5% are immobile-dominant.** A negative apparent anomalous exponent is the signature of an MSD curve that is flat and dominated by localisation noise, not of a physically meaningful sub-diffusive exponent. This is why the constrained `alpha_nonnegative` exists. |
| `alpha_nonnegative ≥ 0` everywhere | **True** | The constrained fit behaves as intended; where α ≥ 0 the constrained intercept coincides with the OLS intercept, so `D_alpha_nonnegative` equals `D_alpha` there. |
| `trajectory_complexity_index > 2` | **1,897** | The index is a finite-sample estimator of a quantity bounded by 2 for a planar curve; exceeding the bound is an estimator artefact on short/noisy tracks, not a data error. Flagged, retained, and interpreted only comparatively. |
| `trappedness_proxy_raw < 0` | **2,122** | The proxy is defined through a probability expression that becomes negative outside its validity domain. Flagged; the descriptor is not used in either manifest. |
| `|displacement_autocorr_lag1| > 1` | **17** (original) → **0** (corrected) | The original statistic was not normalised by the vector magnitudes and could exceed the correlation bound. See section 10. |
| Median MSD log-fit R², immobile-dominant | **0.471** | |
| Median MSD log-fit R², free-dominant | **0.995** | **The quality of the power-law description is itself state-dependent.** This matters later: PC1 of nearly every representation correlates with `msd_logfit_r2` at |ρ| ≈ 0.8, which is *not* evidence of a technical artefact but of the fact that fit quality tracks mobility. |
| Time occupancies sum to 1 | **True** (max deviation 2.22 × 10⁻¹⁶) | The composition is exactly closed, which is what justifies the compositional treatment in the clustering stage. |

---

## 8. Diffusion coefficient investigation

This is the most consequential technical finding in the feature-development work, and it
was fully reproduced.

### 8.1 The question

The organisers supply a diffusion coefficient per segment. Its *units* and its *treatment
of missing frames* were both unclear. If D is reported per frame rather than per second,
every state-conditional mobility descriptor in F2 is on an uninterpretable scale; if D is
computed with missing frames ignored rather than spanned, it is biased for gappy segments.

### 8.2 Method

**10,485** segments from the screening sample were re-estimated with the five-lag
estimator of section 4.6, in both the gap-aware and the compressed form, and compared with
the supplied values.

### 8.3 Results (all verified)

| Quantity | Value |
|---|---|
| Segments examined | **10,485** |
| Reproduction rate, **compressed** time (frame units) | **98.81%** (10,360 / 10,485) |
| Reproduction rate, **gap-aware** frame units | **55.15%** |
| Median (reproduced / original) ratio, frame units | **exactly 1.0** |
| Screened segments containing at least one gap | **44.64%** |

Two conclusions follow.

1. **The supplied D is in per-frame units, not µm² s⁻¹.** The median ratio of exactly 1.0
   in frame units, with a 98.81% reproduction rate, settles this. All F2 mobility
   descriptors therefore required a unit correction (section 10), and the uncorrected
   `*_D_median` / `*_D_time_weighted_mean` / `*_D_sd` and generalised-moment aggregates
   are marked `excluded_unreliable` in the catalogue — not because they are wrong, but
   because a quantity whose unit depends on each movie's frame interval is not
   commensurable across movies.

2. **The supplied D compresses missing frames.** Gap-aware reproduction succeeds for only
   55.15% of segments against 98.81% for the compressed variant. Since 44.64% of segments
   contain gaps, this is exactly the population where the two definitions diverge.

### 8.4 Magnitude of the gap effect

Median relative change when a segment's D is recomputed gap-aware instead of compressed,
restricted to segments that actually contain gaps:

| State | Median change |
|---|---|
| confined | **−6.22%** |
| directed | **−5.33%** |
| free | **−4.58%** |
| immobile | **−0.76%** |
| *gap-free segments (control)* | **0.000%** |

The control is the important row: segments without gaps change by exactly zero, which
confirms the two estimators differ only through the gap treatment and not through some
other implementation difference. The bias is downward and state-dependent, largest for
confined motion — plausibly because compressing a gap in a confined segment shortens the
apparent lag over which a bounded displacement accrues, inflating the original estimate.

A gap-aware, unit-corrected replacement (`*_D_dcmss_gap_aware_*`) was therefore computed
for every state and for the trajectory as a whole, and it is the F2 mobility descriptor
carried forward.

---

## 9. Correlation and redundancy analysis

### 9.1 Pairwise redundancy

Over the 274 candidates, with a minimum of 100 jointly available pairs and a threshold of
|ρ| ≥ 0.90, there are exactly **960** highly correlated pairs (verified, and every
reported pair re-checked to exceed the threshold). The catalogue records, per descriptor,
how many high-correlation partners it has; the biggest contributors are the nine
`apparent_speed_um_s_*` statistics (exact 1/dt rescalings of the corresponding
`step_um_*`, with `_cv` numerically identical) and the per-state aggregate families, where
median / time-weighted mean / SD of the same quantity track one another closely.

Selected structural correlations:

| Pair | Spearman | Reading |
|---|---|---|
| `alpha` vs `mss_slope` | **+0.91** | Two routes to the same scaling exponent. Keeping both adds a dimension without adding evidence. |
| `D_effective_100ms` vs `global_D_dcmss_gap_aware_time_weighted_mean` | **+0.99** | *Cross-fingerprint*: the F1 coordinate-based mobility and the F2 segmentation-based mobility are the same measurement. This is the clearest demonstration that the DC-MSS segmentation adds essentially nothing to the *magnitude* of mobility — its contribution is the state *partition*, not the speed. |
| `switching_rate_per_s` vs `longest_run_fraction` | **−0.99** | Both are, in this dataset, proxies for "does this particle switch at all". |
| `occupancy_entropy` vs the occupancy composition | deterministic | Entropy is reproduced from the four time fractions to **1.7 × 10⁻¹⁶**. It is a function of the composition, not independent information. |

### 9.2 The duration dependence

This is the second major finding, and it is robust.

| Association | Spearman ρ |
|---|---|
| `D_app_lag1` vs `duration_s` (pooled) | **−0.549** |
| `D_effective_100ms` vs `duration_s` (pooled) | **−0.507** |

Crucially, the association is **negative in every subgroup**:

- in all **23 wells** (range −0.287 to −0.715);
- in all four dominant states (immobile −0.630, confined −0.431, free −0.370,
  directed −0.358);
- in all seven conditions (−0.389 to −0.644);
- in both single-state (−0.503) and multi-state (−0.749) trajectories.

Full table: `review/mobility_duration_subgroups.csv`.

**Interpretation, stated carefully.** There are at least two mechanisms, and the data here
cannot separate them.

- *A tracking mechanism.* A fast particle leaves the focal plane, or is lost by the
  linker, sooner than a slow one. Faster ⇒ shorter track. This is a selection effect of the
  measurement.
- *A biological mechanism.* A particle that engages a receptor and becomes immobilised both
  slows down *and* remains trackable for longer. Slower ⇒ longer track, for a real reason.

The uniformity across wells, states and conditions is consistent with a measurement-wide
effect, but it does **not** prove one: the biological mechanism would also act in every
well. The project therefore does not "correct" descriptors for duration. Instead, duration
is carried as a QC covariate and every clustering result is tested against it. Treating
this association as a pure artefact and regressing it out would discard a potentially real
biological signal; treating it as pure biology would be equally unjustified.

### 9.3 A sign reversal worth knowing about

`switching_rate_per_s` versus `n_transitions`:

| Population | Spearman ρ |
|---|---|
| Pooled (all 5,000) | **+0.986** |
| Multi-state only (908) | **−0.245** |

Pooled, the correlation is driven entirely by the 82% of trajectories with zero of both.
Within the trajectories that actually switch, the relationship *reverses*: among switchers,
a higher transition count goes with a *lower* rate, because transition counts accumulate in
long trajectories whose denominator grows faster than their numerator. This is a textbook
Simpson's-paradox structure, and it is a direct warning that **any F3 statistic computed on
the pooled sample is predominantly a single-state/multi-state indicator**. It is the reason
the clustering stage runs a separate multi-state-only analysis.

---

## 10. Feature corrections

**65 descriptors** were added (F1 +12, F2 +38, F3 +15), verified, with the originals left
untouched.

### 10.1 F1 additions (12)

| Addition | What it fixes |
|---|---|
| `displacement_autocorr_normalized` | The original `displacement_autocorr_lag1` was not normalised and exceeded the correlation bound for **17** trajectories. The corrected form is Σa·b / √(Σ|a|²·Σ|b|²), bounded in [−1, 1]; **0** violations after correction. |
| `alpha_nonnegative`, `D_alpha_nonnegative` | Constrained refit for the 270 trajectories with negative apparent α. |
| `fitted_nonnegative_msd_100ms_um2` | The 100 ms MSD implied by the constrained fit. |
| `interpolated_msd_{50,100,200}ms_um2` | Removes the 15%-tolerance availability cliff (39.04% → 100% at 50 ms). |
| `hull_area_corrected_um2`, `hull_perimeter_corrected_um` | Degenerate (rank-deficient) hulls. Note: the saved `F1.parquet` still holds raw NaN for `hull_perimeter_um`; the patch is persisted only as the `_corrected` column. |
| `trajectory_complexity_index` | Rescaled form of the fractal-dimension estimator. |
| `D_dcmss_gap_aware_whole_um2_s`, `D_dcmss_compressed_whole_um2_s` | Whole-trajectory versions of the two reproduction estimators from section 8. |

### 10.2 F2 additions (38)

For each of two corrected estimators — `D_original_corrected_units` (the supplied D
converted to µm² s⁻¹, retained as a *diagnostic* of the unit hypothesis) and
`D_dcmss_gap_aware` (recomputed gap-aware and unit-correct) — across global plus the four
states: `_median`, `_time_weighted_mean`, `_sd`, plus `_occupancy_weighted` for the four
states. The 20 `*_D_original_corrected_units_*` columns are marked `diagnostic_only`: they
*test* the unit hypothesis rather than providing a corrected measurement.

### 10.3 F3 additions (15)

For three window definitions (`fixed500ms`, `half`, `third`): `_early_D_app`, `_late_D_app`,
`_late_minus_early_D`, `_late_over_early_D` and `_mobility_change_normalized`. The
normalised form, (late − early)/(late + early), is bounded in [−1, 1] and is well behaved
when either window has near-zero mobility, unlike the raw ratio.

### 10.4 Derived descriptors (5)

Computed at load time, not stored: `D_effective_{50,100,200}ms` = interpolated MSD / (4τ);
`step_cv_robust` = IQR/median of step length; `D_ratio_200_over_100ms`.

---

## 11. Artificial-gap experiments

### 11.1 Design

**172** gap-reference windows were selected, stratified by dominant state and by length
stratum (25–39, 40–79, 80–199, 200+ detections), each verified to be **gap-free** at the
outset. Detections were then deleted at random to impose a target gap fraction, and every
descriptor recomputed. Two deletion patterns (random-uniform and burst) × gap levels ×
repeats gave **13,760** trials, with **0** errors.

Two design properties were verified and both matter:

- **Gap trials preserve the observation duration.** The first and last detections are kept,
  so `duration_s` is unchanged and the experiment isolates the effect of *missing
  detections* from the effect of *shorter observation*. Without this, gap and length effects
  would be confounded.
- **3.9% of gap trials fail the cleaning criteria** they would have faced as real
  trajectories. These were **retained** in the analysis rather than dropped, deliberately:
  dropping them would make the reliability estimates optimistic by removing exactly the
  hardest cases. The figure is small enough not to dominate, and it is reported.

### 11.2 Sampling coverage and its limits

`review/reference_sampling_coverage_copy.csv` records eligible and selected counts per
cell. The directed state is severely under-represented:

| State | 25–39 | 40–79 | 80–199 | 200+ |
|---|---|---|---|---|
| immobile | 636 / 12 | 924 / 12 | 587 / 12 | 275 / 12 |
| confined | 587 / 12 | 468 / 12 | 182 / 12 | 32 / 12 |
| free | 2,752 / 12 | 3,262 / 12 | 1,241 / 12 | 127 / 12 |
| **directed** | 140 / 12 | 34 / 12 | **4 / 4** | **0 / 0** |

(*eligible / selected*)

**There are zero eligible long directed references.** Verified. Every reliability statement
about directed motion at long trajectory lengths is therefore unsupported by this
experiment, and is flagged as such wherever directed descriptors appear.

### 11.3 Metrics

For every descriptor and every perturbation setting: signed bias, MAE, RMSE, median
absolute relative deviation, within-reference SD, and RMSE normalised by the
**reference-population IQR**. The normalised form is the one used for ranking, because it
puts descriptors with different units and spreads on a common scale: RMSE/IQR ≈ 0.1 means
the perturbation error is a tenth of the spread the descriptor has to resolve.

Each reference trajectory is given **equal weight**: trials are averaged within a reference
first, then across references. Without this, references that happened to receive more
trials would dominate.

---

## 12. Trajectory-length experiments

### 12.1 Design

**46** reference windows of ≥100 detections and **45** of ≥200 (one trajectory can supply
both), truncated to shorter lengths and re-measured: **4,540** shortening trials, **0**
errors. Total reference windows across the gap and length experiments: **263**.

### 12.2 Result: apparent D is biased *downward*, not upward

`review/shortening_apparent_D_bias.csv`:

| Stratum | Truncated to | N refs | Signed bias (µm² s⁻¹) | MAE | Median abs. rel. |
|---|---|---|---|---|---|
| 100 | 20 | 46 | **−0.0198** | 0.130 | 21.4% |
| 100 | 30 | 46 | **−0.0047** | 0.105 | 16.7% |
| 100 | 50 | 46 | **−0.0063** | 0.073 | 11.2% |
| 100 | 75 | 46 | **−0.0069** | 0.039 | 6.7% |
| 200 | 20 | 45 | **−0.0203** | 0.113 | 23.9% |
| 200 | 30 | 45 | **−0.0246** | 0.101 | 18.8% |
| 200 | 50 | 45 | **−0.0245** | 0.082 | 13.8% |
| 200 | 75 | 45 | **−0.0177** | 0.069 | 10.8% |
| 200 | 100 | 45 | **−0.0170** | 0.053 | 9.4% |
| 200 | 150 | 45 | **−0.0191** | 0.035 | 5.4% |

The bias is **non-positive in all 10 settings** (verified). This is an important negative
result. The pooled observation of section 9.2 — short trajectories have *higher* apparent
D — is **not reproduced** when the same trajectory is artificially shortened: shortening
the very same particle makes its apparent D slightly *lower*, if anything.

**This is evidence against a simple finite-length explanation for the negative D–duration
association, but it does not establish that all estimator-related effects are absent.**
What was tested is one specific mechanism — upward bias of the apparent-D estimator on
short records — on 46 and 45 reference windows that were deliberately chosen to be long
and gap-free, and are therefore not representative of the population. Truncation also
preserves each particle's own dynamics, so it cannot speak to selection effects that act
on which particles are observed at all, nor to length-dependent behaviour of the *other*
descriptors.

With that mechanism argued against, the association is most plausibly a difference
*between* particles: fast particles are preferentially lost early (selection), or slow
particles are genuinely longer-lived in the field of view (biology), or both. These
remain candidate explanations, not findings.

The magnitude of the random error is nonetheless substantial: truncating a 200-detection
reference to 20 detections gives a median absolute relative deviation of **23.9%**, falling
to 5.4% at 150 detections. Precision, not bias, is the cost of short trajectories.

---

## 13. Temporal downsampling experiments

### 13.1 Design

**263** reference windows from **248** distinct trajectories were temporally downsampled
(every 2nd, 3rd, … frame retained) and re-measured, giving **2,367** paired comparisons,
**0** errors. Verified design properties:

- the reference D was reproduced exactly before downsampling (263/263), so the pipeline
  measures what it is supposed to;
- **the matched baseline spans the identical physical time window** as the downsampled
  trial. Without this, the comparison would conflate "fewer points" with "shorter
  observation" — the error that would make the whole experiment uninterpretable.

### 13.2 The mobility comparison

At factor 2 with 200-detection references (verified):

| Mobility estimator | Median abs. relative error | RMSE / IQR |
|---|---|---|
| `D_app_lag1` (apparent, one-frame) | **21.60%** | **0.360** |
| Gap-aware DC-MSS D | **31.12%** | **0.188** |
| Common-lag D (same physical lag both sides) | **2.92%** | **0.039** |

The ordering is the point. `D_app_lag1` is defined at *one frame*, so halving the frame
rate changes the quantity being measured; it is not a robustness failure but a definitional
one. The common-lag estimator, which compares the same *physical* lag on both sides, is
nearly invariant.

### 13.3 The descriptor ranking that decided the primary manifest

`review/downsampling_factor2_200spots.csv`:

| Descriptor | Median abs. rel. | RMSE / IQR | Available |
|---|---|---|---|
| `radius_gyration_um` | 1.06% | **0.016** | 100% |
| `interpolated_msd_200ms_um2` | 3.57% | **0.032** | 100% |
| `interpolated_msd_100ms_um2` | 2.87% | **0.043** | 100% |
| `alpha_nonnegative` | 10.44% | 0.092 | 98.9% |
| `trajectory_complexity_index` | 3.29% | 0.189 | 98.9% |
| `asymmetry_wagner` | 7.35% | 0.203 | 100% |
| `displacement_autocorr_normalized` | **59.62%** | 0.238 | 98.9% |
| `step_cv_robust` | 11.79% | **0.768** | 97.8% |
| `half_mobility_change_normalized` | **105.88%** | **0.881** | 98.9% |

This single table does most of the work of feature selection.

- `interpolated_msd_100ms_um2` — and hence `D_effective_100ms`, which is a fixed positive
  rescaling of it, so RMSE/IQR is unchanged — achieves **0.043**, nearly matching the
  purpose-built common-lag estimator (0.039) and **four times better than the gap-aware
  DC-MSS D (0.188)**. This is the decisive argument for using the F1 effective mobility
  rather than the F2 segmentation-based D as the primary mobility descriptor.
- `step_cv_robust` at **0.768** is effectively unusable as a stable descriptor: the
  perturbation error is three-quarters of the population spread.
- **`half_mobility_change_normalized`, the primary F3 temporal descriptor, is the *worst*
  of all: RMSE/IQR 0.881 and a median absolute relative error of 106%.** It is retained in
  the primary manifest because the temporal-evolution concept is scientifically central and
  no better-behaved alternative exists, but **any cluster structure that depends on it must
  be treated as provisional**, and this caveat is carried into the clustering report.
- `displacement_autocorr_normalized` has a modest RMSE/IQR (0.238) but a 60% median
  relative error, because the statistic is centred near zero — relative error is the wrong
  scale for it, and the normalised RMSE is the number to trust.

---

## 14. Joint descriptor uncertainty

Descriptor errors under perturbation are **not independent**. Across the downsampling
experiments, **986 feature pairs** have |ρ| ≥ 0.5 between their *errors* (verified).

This has a direct methodological consequence. If two descriptors' errors are strongly
correlated, then perturbing a trajectory moves it in a *preferred direction* in feature
space rather than scattering it isotropically. Clusters separated along that direction are
less trustworthy than their silhouette suggests, while clusters separated perpendicular to
it are more trustworthy. This is the main reason the clustering stage does not rely on
internal validation indices alone and instead refits the entire chain inside resamples
(see Report 2, section 17).

---

## 15. Reliability findings — summary

1. **The timescale-explicit F1 mobility is the most reliable mobility descriptor
   available.** `D_effective_100ms` beats the gap-aware DC-MSS D by a factor of four under
   downsampling and is 100% available.
2. **Shape and extent descriptors are the most robust of all.** `radius_gyration_um` at
   RMSE/IQR 0.016 is essentially invariant.
3. **Scaling exponents are moderately robust** (`alpha_nonnegative` 0.092).
4. **Temporal-evolution descriptors are the least robust** (0.881 for the halves variant),
   and this is a property of the concept, not of a particular implementation: comparing two
   short halves of a short trajectory is intrinsically noisy.
5. **Variability-of-step descriptors are not usable** (`step_cv_robust` 0.768).
6. **Short trajectories cost precision, not accuracy** — bias is non-positive at every
   truncation level, but the median relative error reaches 23.9% at 20 detections.
7. **Directed motion is untested at long lengths** — zero eligible references.
8. **State-based (F2) descriptors were not perturbation-tested at all**, because doing so
   honestly would require re-running DC-MSS on each perturbed trajectory. All 159 F2
   descriptors carry `not tested (requires DC-MSS rerun)` in the catalogue's three
   reliability columns. This is a genuine gap in the evidence base and is listed as such in
   section 17 rather than papered over.

---

## 16. Primary and extended feature-selection rationale

### 16.1 Principles

1. **Physical interpretability.** Every selected descriptor must have a statable meaning in
   µm, s or a dimensionless ratio.
2. **Demonstrated reliability**, using the RMSE/IQR ranking of section 13 where it exists.
3. **Availability** high enough that complete-case analysis does not distort the sample.
4. **Non-redundancy** — one descriptor per concept, chosen on reliability.
5. **Balance across blocks**, so that no fingerprint is represented by a single number.
6. **Parsimony.** With ~5,000 trajectories, 18 conceptual descriptors is already generous;
   339 would guarantee that distance is dominated by whichever concept happens to be
   measured most often.

### 16.2 The primary manifest — 18 conceptual descriptors, 24 numerical columns

**F1 (6)**

| Descriptor | Why |
|---|---|
| `D_effective_100ms` | Best-performing mobility estimator (RMSE/IQR 0.043), timescale-explicit, 100% available. |
| `alpha_nonnegative` | Anomalous scaling, physically constrained, 0.092. |
| `radius_gyration_um` | Spatial extent; most robust descriptor measured (0.016). |
| `asymmetry_wagner` | Anisotropy of exploration; 0.203. |
| `displacement_autocorr_normalized` | Directional persistence, corrected to its proper bound. |
| `trajectory_complexity_index` | Path tortuosity; complements extent and persistence. |

**F2 (7)**

| Descriptor | Why |
|---|---|
| `time_frac_immobile/confined/free/directed` | The state composition; the core of what the segmentation contributes. Treated as a **closed composition**, not four free variables. |
| `occupancy_entropy` | Diversity summary — retained for interpretability, but it is a deterministic function of the four fractions and is dropped in the redundancy-reduced variant. |
| `global_D_dcmss_gap_aware_time_weighted_mean` | Unit-corrected, gap-aware mobility from the segmentation route. |
| `global_mss_slope_median` | State-resolved scaling slope. |

**F3 (5)**

| Descriptor | Why |
|---|---|
| `switching_rate_per_s` | Transition frequency per unit time. |
| `longest_run_fraction` | Behavioural persistence; bounded, defined for every trajectory. |
| `first_state`, `final_state` | Categorical boundary states (one-hot encoded with `immobile` as the reference level — **never as ordinal integers**, since the four states have no natural order). |
| `half_mobility_change_normalized` | Mobility evolution. **Retained despite being the least reliable descriptor tested (RMSE/IQR 0.881)**, because temporal change is a central scientific question and the better-behaved window definitions cost 12–32% of the sample. Flagged throughout. |

The column count: 6 (F1) + 7 (F2) + 5 (F3) = 18 concepts; the two categorical descriptors
expand to 3 one-hot columns each, giving 6 + 7 + 3 + 3 + 3 = **22 encoded columns** after
one-hot encoding with a reference level (24 if both categoricals are encoded with all four
levels). Complete-case population: **4,943 of 5,000 (98.86%)**.

### 16.3 The extended manifest

Primary plus 16 complementary descriptors: `D_ratio_200_over_100ms`, `mss_slope`,
`turn_circular_variance`, `step_cv_robust`, `step_skew` (F1); the four
`*_D_dcmss_gap_aware_occupancy_weighted` state-mobility contributions (F2);
`n_toward_immobile`, `n_away_immobile`, `n_immediate_reversals`, `first_state_duration_s`,
`last_state_duration_s`, `third_mobility_change_normalized` (F3). Complete-case
population: **4,389 (87.78%)** — the cost of the extension is 554 trajectories, driven by
`third_mobility_change_normalized` (88.22% available) and `mss_slope` (94.54%).

`step_cv_robust` is included in the extended set **despite** its poor downsampling score,
precisely so that the extended-versus-primary comparison can show whether adding unreliable
descriptors helps or hurts. That is a hypothesis to test, not a recommendation.

### 16.4 What was excluded, and on what grounds

Catalogue status counts over all 344 rows:

| Status | F1 | F2 | F3 | Total |
|---|---|---|---|---|
| `primary_F1/F2/F3` | 6 | 7 | 5 | **18** |
| `extended_candidate` | 10 | 4 | 24 | 38 |
| `excluded_redundant` | 47 | 10 | 25 | 82 |
| `excluded_unreliable` | 14 | 45 | 4 | 63 |
| `diagnostic_only` | 1 | 23 | 3 | 27 |
| `not_selected` | 2 | 70 | 44 | 116 |
| **Total** | **80** | **159** | **105** | **344** |

Notable judgement calls, all recorded with reasons in the catalogue:

- `D_alpha` / `D_alpha_nonnegative` → `excluded_unreliable`, because their unit
  (µm² s^−α) depends on each trajectory's own exponent and the values are therefore not
  comparable across particles.
- The nine `apparent_speed_um_s_*` → `excluded_redundant` (exact 1/dt rescalings of
  `step_um_*`).
- All 20 `*_D_original_corrected_units_*` → `diagnostic_only`.
- All supplied-D aggregates → `excluded_unreliable` on the frame-unit grounds of section 8;
  the dimensionless `*_scaling_power_moment*` and state-conditional `*_mss_slope_*` →
  `not_selected` (the unit problem does not apply, but structural missingness does).

---

## 17. Limitations

1. **No F2 perturbation evidence.** The 159 state-based descriptors were never tested under
   gaps, shortening or downsampling, because an honest test requires re-running DC-MSS on
   each perturbed trajectory. Their robustness is **unknown**, not good.
2. **Directed motion is under-sampled.** Zero eligible long references; 4 at 80–199. No
   reliability claim about directed descriptors at length is supported.
3. **The perturbation references are not a random sample of the dataset.** They were
   selected to be gap-free and long, which makes them cleaner than typical trajectories.
   Reliability estimates from them are, if anything, optimistic.
4. **The duration dependence is unresolved.** Section 12 provides evidence against a simple
   finite-length estimator explanation, but it tested one mechanism on non-representative
   reference trajectories and does not establish that all estimator-related effects are
   absent. It does not distinguish tracking selection from biology, and this report does
   not claim to.
5. **One descriptor is structurally uncomputable** (`fitted_msd_200ms_um2`, 0% available).
6. **`trajectory_complexity_index` exceeds its theoretical bound for 1,897 trajectories**
   and `trappedness_proxy_raw` is negative for 2,122. Both are finite-sample estimator
   artefacts; the first is retained with the caveat, the second is not used.
7. **The screening sample is 5,000 of 77,184 trajectories (6.5%).** All reliability and
   correlation numbers inherit that sampling error. Rare behaviours — directed motion
   especially — are correspondingly imprecisely characterised.
8. **Descriptors adapted from the literature are adapted, not reproduced.**
   `asymmetry_wagner`, `trappedness_proxy_raw`, the fractal-dimension family and
   `mss_slope` follow the published *idea* with this project's own fitting choices. No claim
   of exact reproduction of any published implementation is made anywhere.
9. **The entire framework rests on the "All" analysis of `class_final`.** The cleaning
   report established that `class_final` is not comparable between the All and Land
   analyses. Every F2 and F3 descriptor would change if the Land labelling were used
   instead; this has not been tested.

---

## 18. Conclusions

1. **Every one of the 107 previously reported numerical findings was independently
   reproduced** from the saved data and notebook source. No discrepancy was found, and no
   earlier result required revision.
2. **The supplied diffusion coefficients are in per-frame units and compress missing
   frames** (98.81% reproduction compressed, 55.15% gap-aware, median ratio exactly 1.0 in
   frame units). Corrected, gap-aware, unit-correct replacements were constructed and are
   what the analysis uses.
3. **The gap effect on D is real, downward and state-dependent** (−6.22% confined to
   −0.76% immobile on gappy segments, exactly 0.000% on gap-free controls).
4. **Mobility and trajectory duration are negatively associated in every subgroup
   examined** (pooled ρ = −0.549), and the shortening experiment argues **against a simple
   finite-length estimator explanation** — the same particle shortened shows if anything a
   slightly *lower* apparent D. This does not establish that all estimator-related effects
   are absent. The association is most plausibly tracking selection or biology, and this
   work does not resolve which.
5. **Timescale-explicit descriptors are far more robust than frame-referenced ones.**
   `D_effective_100ms` achieves RMSE/IQR 0.043 against 0.188 for the gap-aware DC-MSS D and
   0.360 for the one-frame apparent D.
6. **The temporal fingerprint is the weakest link.** Its primary descriptor has RMSE/IQR
   0.881, and 82% of trajectories are single-state, for which most F3 descriptors are
   structurally degenerate. Both facts are carried forward as explicit constraints on the
   clustering analysis rather than as footnotes.
7. **Mobility magnitude is nearly identical whether measured from coordinates or from the
   segmentation** (ρ = 0.99). The segmentation's contribution is the state *partition*, not
   the speed — which is itself a useful finding about what F2 can and cannot add.

---

## 19. Code and output files

### Reconstruction and audit code (new, this stage)

| Path | Purpose |
|---|---|
| `fingerprint/vfp/config.py` | Paths, constants, thresholds, run configuration, environment capture |
| `fingerprint/vfp/io.py` | Loading and strict `track_id` alignment of F1/F2/F3/QC/metadata; derived descriptors |
| `fingerprint/vfp/manifests.py` | Explicit primary and extended feature manifests; documented redundancy drops |
| `fingerprint/run/s1_review.py` | The 107 verification checks |
| `fingerprint/tools/extract_notebooks.py` | Extracts notebook code and markdown to readable `.py` files |
| `fingerprint/tools/build_feature_catalogue.py` | Builds the 344-row feature catalogue |
| `fingerprint/tools/verify_catalogue.py` | Independent re-check of the catalogue against the parquet tables |

### Audit outputs

| Path | Contents |
|---|---|
| `feature_clustering_v1/review/verification_checks.csv` | All 107 checks: name, reported, observed, match |
| `feature_clustering_v1/review/feature_catalogue.csv` | 344 descriptors × 20 documentation fields |
| `feature_clustering_v1/review/mobility_duration_subgroups.csv` | D–duration Spearman by state, condition, well, state count |
| `feature_clustering_v1/review/shortening_apparent_D_bias.csv` | Bias/MAE/relative error at every truncation level |
| `feature_clustering_v1/review/downsampling_factor2_200spots.csv` | Per-descriptor downsampling reliability |
| `feature_clustering_v1/review/reference_sampling_coverage_copy.csv` | Eligible vs selected references per state × stratum |
| `feature_clustering_v1/review/environment.json` | Package versions |

### Pre-existing outputs consulted (unmodified)

`cleaned_data/datasets/`, `cleaned_data/spots/`, `cleaned_data/qc/`,
`cleaned_data/config/`, `feature_screen_all_5000_42/`,
`feature_corrections_reliability_v1/`, `feature_temporal_downsampling_v1/`, and the four
source notebooks (`viral_fingerprint_{preview,screening,reliability,downsampling}.ipynb`),
read via the extracted copies in `fingerprint/notebook_code/`.

### References

- Vega, A. R., Freeman, S. A., Grinstein, S. & Jaqaman, K. (2018). Multistep track
  segmentation and motion classification for transient mobility analysis.
  *Biophysical Journal* 114, 1018–1025. — the DC-MSS method applied by the data providers.
- Tinevez, J.-Y. *et al.* (2017). TrackMate: an open and extensible platform for
  single-particle tracking. *Methods* 115, 80–90. — the detection and linking software.

Descriptor families whose *idea* is drawn from the single-particle-tracking literature
(asymmetry, trappedness, fractal dimension, moment scaling spectrum) are implemented here
with this project's own fitting and support rules and are described as **adapted**. No
claim is made that any implementation reproduces a published one exactly.
