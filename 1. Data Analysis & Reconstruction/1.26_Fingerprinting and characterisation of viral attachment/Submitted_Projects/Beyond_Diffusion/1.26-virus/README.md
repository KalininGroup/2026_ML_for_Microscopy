# 1.26 Fingerprinting and characterisation of viral attachment
*Unsupervised, multi-fingerprint analysis of 77,184 single-particle trajectories of SARS-CoV-2 (Wuhan, Omicron) and human coronavirus NL63 on Calu-3 and LLC-MK2 cells.*

## Project summary

**Scientific question.** Single virus particles on a cell surface do not all move alike. Can the motion of *each* particle be described compactly and interpretably, can recurring **motion phenotypes** be discovered **without labels**, and do those phenotypes differ between SARS-CoV-2 variants, the endemic coronavirus NL63 and two cell environments - differences that must survive replicate wells, days, acquisition settings and observation duration?

| | |
|---|---|
| **Trajectories analysed** | **77,184** (78.1 % of 98,838 supplied tracks, after documented cleaning; 274 movies) |
| **Viral conditions** | **4** - SARS-CoV-2 Wuhan, SARS-CoV-2 Omicron, NL63 "active", NL63 "inactive" |
| **Cellular environments** | **2** - Calu-3 (human lung), LLC-MK2 (monkey kidney) |
| **Primary descriptor concepts** | **18** (F1 position-only 6 · F2 state composition 7 · F3 temporal order 5), selected from a 344-row documented catalogue |
| **Final clustering configurations** | **660** (a *FULL* and an *S24* branch, each 168 global + 162 multi-state models) |
| **Phenotype families** | 34 recurring families, **31 valid** representative phenotype families (3 excluded because their representative was an HDBSCAN noise label) |

**Methodological idea.** Instead of searching for a single "best" clustering - which, in a pilot, mostly rediscovered the DC-MSS state labels already supplied - we (i) describe every trajectory with **three complementary fingerprints** (how it moves physically from positions alone, which motion states it occupies, and how those states are ordered in time) plus a detailed multi-state temporal descriptor; (ii) run **hundreds of clustering models** and keep the clusters that **recur** across fingerprints and algorithms, grouped into phenotype families by membership overlap *and* motion-profile agreement, with virus identity never an input; (iii) test every association with **replicate wells as the unit**, duration standardisation, separation of day / session / acquisition setting and sensitivity to the state definition; and (iv) cross-check with a **direct state-sequence analysis that needs no clustering**.

**Key findings** (details, numbers and caveats in [§10](#10-main-discoveries-and-hypotheses-in-descending-evidential-strength); evidence labels explained below):
1. **Release from restricted starts [R].** Tracks that start immobile or confined are far more often followed by a free/directed run for Wuhan than for NL63 (duration-standardised Wuhan − NL63-inactive +22.6 / +13.1 / +13.2 pp in three populations, complete well separation).
2. **Two kinds of immobility [R, descriptive].** Short-observed immobility dominates NL63 (median whole-track immobile 1.4–1.9 s), while Wuhan additionally has a prolonged-observed, movie-limited subset (median whole-track immobile 10–16 s vs 1.4–1.9 s for NL63-inactive) - this is observation duration, not interaction lifetime.
3. **NL63 active vs inactive [R/S].** For immobile-type phenotypes the ordering is Wuhan < NL63-active < NL63-inactive (e.g. PF11 inactive − Wuhan +12.7 / +6.8 / +11.9 pp).
4. **A possibly shared SARS-CoV-2 trait [S].** Omicron, like Wuhan, shows less of the short-observed low-mobility phenotype PF11 than NL63-active; Omicron also shows more of the position-based, reversible-immobility phenotype PF30 than NL63-active in Calu-3 (complete well separation in all three comparisons, but only two independent days; FULL models, no further duration-standardised validation). Wuhan and Omicron are **not** claimed to be equivalent.
5. **Cell environment and time [H].** Phenotype mixes differ between Calu-3 and LLC-MK2 (session-confounded), and immobile occupancy rises between t0 and 30 min in 10 of 11 wells - hypotheses for designed experiments, not mechanisms.

<p align="center"><img src="results/final_interaction_patterns_v1/figures/fig1_transition_fingerprints.png" width="85%" alt="Transition fingerprints of motion-state sequences by condition"></p>

> **Authors:** Yasmina Siddiki and Mariia Sierikova (EPFL). Licence: MIT, see the repository root. Developed during the hackathon. The organizer data are **not** included.
> All findings are **exploratory**. Nothing here establishes virus attachment, detachment, internalisation, infectivity or a molecular mechanism: the data are positions of particles, not molecular events.
> The analysis code is included in full, but the pipeline has **not** been re-run from this repository copy (see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)).

**Contents**
[Summary](#project-summary) ·
[1 Overview](#1-project-overview-and-initial-scientific-task) ·
[2 Experimental input](#2-experimental-input-and-initial-observations) ·
[3 Cleaning](#3-data-cleaning-and-preparation) ·
[4 Fingerprints](#4-motion-fingerprints-f1-f2-f3-and-t) ·
[5 Reliability](#5-reliability-and-descriptor-sensitivity) ·
[6 Clustering](#6-unsupervised-clustering-and-methodological-evolution) ·
[7 Variability & validation](#7-experimental-variability-and-validation) ·
[8 Sequence analysis](#8-direct-motion-state-sequence-analysis) ·
[9 Integration](#9-integration-of-fingerprints-and-direct-sequences) ·
[10 Discoveries](#10-main-discoveries-and-hypotheses-in-descending-evidential-strength) ·
[11 Valency](#11-contribution-of-valency) ·
[12 Original task](#12-correspondence-with-the-original-task) ·
[13 Limitations](#13-limitations-and-how-to-resolve-them) ·
[14 Future](#14-future-methodological-perspectives) ·
[15 Reproducibility](#15-reproducibility-and-repository-navigation) ·
[16 Impact](#16-global-impact-and-future-applications)

**How evidence is labelled in this README.**
**[R]** *robust exploratory observation* - same direction in ≥ 3 populations or analyses, complete well separation, survives the checks that were run;
**[S]** *supportive* - consistent direction, but with a single-well side, a failed robustness rule or a known confounder;
**[H]** *hypothesis* - interesting, weakly supported or session-confounded; a suggestion for a designed experiment.
"pp" = percentage points; "well" = the replicate unit; "FULL" = models fitted on all trajectories (so comparisons are *not* held-out); "S24" = models fitted only on the homogeneous 23.9 ms Calu-3 acquisition setting (restricting to S24 controls the *nominal* acquisition setting only - not day, preparation, detection density, field of view or other acquisition-related effects). Every number below is copied from the written reports in [`results/`](results/) (see [`docs/SCIENTIFIC_CONSISTENCY_REVIEW.md`](docs/SCIENTIFIC_CONSISTENCY_REVIEW.md)).

---

## 1. Project overview and initial scientific task

**Data.** Single-virus tracking movies supplied for a hackathon (data owner / contact named in the organizer documentation: Dario Conca, Marta Bally lab, Umeå University): virus particles (SARS-CoV-2 Wuhan and Omicron, and human coronavirus NL63, the latter labelled "active" and "inactive") detected by fluorescence microscopy on Calu-3 (human lung) and LLC-MK2 ("LLC", monkey kidney) cells, tracked with TrackMate and segmented into motion states by DC-MSS (Vega *et al.*, Biophys. J. 2018). Sample preparation and imaging details beyond the organizer metadata were not available to us.

**What the task was *not*.** There is no ground truth and the aim is **not** to classify which virus a trajectory belongs to. Virus identity is never given to any clustering model.

**What the task was.** Build a trajectory *fingerprinting* module: a compact, interpretable description of how each particle moves, then use it to **discover and interpret recurring motion phenotypes without supervision** and ask whether and how they are associated with virus, variant and cell environment, *and* whether the associations survive replicate wells, days, acquisition settings and observation duration.

**Why fingerprints in addition to diffusion coefficients and state labels?**
* A diffusion coefficient or a DC-MSS state label describes a *segment*. A fingerprint describes a *whole trajectory* on three complementary axes: **how it moves physically** (F1, position-based, independent of the segmentation), **which states it occupies** (F2, composition), and **how those states are ordered in time** (F3, and the detailed temporal descriptor T). The same occupancy (e.g. 50 % immobile / 50 % free) can arise from very different histories (free → immobile vs. immobile → free), which segment-level statistics cannot separate.
* 82 % of trajectories are single-state, so most temporal descriptors are structurally degenerate for them; multi-state trajectories (17.6 %) are analysed separately.
* A fixed-lag, position-based mobility descriptor (`D_effective_100ms`) is much more robust to frame-interval changes than the segment-based diffusion coefficient (§5), which matters because acquisition settings differ between days and cell lines.

![Overview of cleaning impact](results/reports/figures/retention_by_condition.png)

---

## 2. Experimental input and initial observations

> **Provenance key used throughout:** **(ORG)** provided by the organizers / data owners · **(OURS)** computed, decided or inferred by this project · **(OURS-INF)** our inference, not a measurement.

### 2.1 Conditions and design (ORG)

| Cell line | Condition | Wells | Movies | Tracks (QC-passed, organizer) |
|---|---|---|---|---|
| Calu-3 | SARS-CoV-2 Wuhan | 4 | 44 | 17,483 |
| Calu-3 | SARS-CoV-2 Omicron | 4 | 47 | 13,829 |
| Calu-3 | NL63 active | 4 | 46 | 12,693 |
| Calu-3 | NL63 inactive | 4 | 48 | 10,996 |
| LLC-MK2 | SARS-CoV-2 Wuhan | 3 | 41 | 22,834 |
| LLC-MK2 | NL63 active | 2 | 24 | 10,983 |
| LLC-MK2 | NL63 inactive | 2 | 24 | 9,317 |

*No Omicron on LLC-MK2.* Dataset at a glance (ORG): **275 movies, 98,838 tracks, 26,666,202 localisations, 231,288 DC-MSS segments** ("All" segmentation), 23 wells, three experiments: `240228_LLC_D1` (LLC; frame intervals 0.0199 / 0.0200 / 0.0498 s), `240305_Calu3_D1` (0.0238 / 0.0239 / 0.0331 s), `240313_Calu3_D2` (0.0200 / 0.0239 s). Each movie lasts ≈ 60 s. Acquisition windows `t0` / `30min` / `60min` are recorded (their timing relative to virus addition is **unconfirmed**). Inoculum volume (µL) is recorded for Calu-3 wells only (LLC not recorded) - it is a volume, **not** a measured concentration. Tracking: TrackMate v7.11.1 (positions in µm). Segmentation: DC-MSS (MATLAB) into *immobile / confined / free / directed*. The organizers additionally **reclassified** confined segments with a diffusion coefficient below a threshold as immobile (`class_dcmss` = original; `class_final` = after reclassification; `class_final` is the organizer-recommended default). The numeric threshold is not given in the organizer documentation.

### 2.2 Organizer caveats that shaped the analysis (ORG)

Cell line is confounded with experiment day (LLC = one experiment; Calu-3 = two); frame intervals differ between and within wells and DC-MSS classification depends on sampling; track length differs between conditions; D of immobile segments is near the localisation-error floor; segments share their boundary point; dwell times are censored at track ends; "All" (DC-MSS on every track) vs "Land" (tracks appearing after the movie started) - "use All unless you study landing events"; NL63 active/inactive labels come from the original lab notes and the inactivation treatment is unconfirmed. QC flags: one LLC movie with an invalid stored frame interval (1 s; excluded), one 50 ms LLC movie with different sampling, and one Calu-3 movie in which 4 reclassified segments could not be matched.

### 2.3 What differs between acquisitions (ORG metadata + OURS-INF)

| Setting (our label) | Frame interval | Frames per movie | Field of view (inferred) | Where it occurs |
|---|---|---|---|---|
| S20 | ≈ 20.0 ms | 2,993 | ≈ 128.9 µm | LLC (all), Calu-3 day 2 (Omicron, NL63-active) |
| S24 | ≈ 23.9 ms | 2,508 | ≈ 141.7 µm | Calu-3 days 1 and 2 |
| S33 | 33.1 ms | 1,809 | ≈ 196.5 µm | Calu-3 day 1, Wuhan wells 1–2 only |
| S50 | 49.8 ms | – | – | one LLC movie (47 retained trajectories) |

The frame interval is exact metadata; the field-of-view extent is **inferred** from the spread of detections and has not been checked against microscope records. **Cell line and acquisition setting are almost perfectly confounded** (every LLC movie is S20; no LLC movie is S24), and on Calu-3 day 2 each condition tends to have its own setting.

### 2.4 Heterogeneity that has to be handled

* **Duration:** median observed duration of retained tracks 1.46 s (p90 ≈ 11.8 s, max 59.9 s); duration differs between conditions (Wuhan longer).
* **Sampling:** four frame intervals, see above.
* **Single- vs multi-state imbalance (class_final, All; OURS):** 63,565 single-state (82.36 %) vs **13,619 multi-state (17.64 %)** of 77,184. Multi-state share by condition: Calu-3 NL63-active 11.0 %, NL63-inactive 11.0 %, Omicron 16.8 %, Wuhan 23.4 %; LLC NL63-active 7.1 %, NL63-inactive 8.3 %, Wuhan 26.0 %.
* **Why multi-state trajectories are interesting:** only these contain a temporal *course* (e.g. free → confined → immobile, or immobile → free) - the information a single-state label cannot hold. They are, however, few, and their share rises mechanically with observation time (§7).

---

## 3. Data cleaning and preparation

*Code:* [`code/cleaning/`](code/cleaning/) · *report:* [`results/reports/cleaning_report.md`](results/reports/cleaning_report.md) · *tables:* [`results/qc/`](results/qc/)

**Principles (OURS).** Original data are only read; no re-segmentation, no recomputation of D, no interpolation of coordinates, no trajectory is split, merged or truncated; both `class_dcmss` and `class_final` are kept. Missing detections are **absent rows** in the spot tables; missing-frame metrics were recomputed (recomputed missing frames = organizer `n_gaps` for 98,135 / 98,135 QC-passed tracks). 20 technical-validation checks run before any threshold; ambiguous inconsistencies are flagged, never silently corrected.

**Selection criteria (sequential; all thresholds are provisional, *not* validated measurement limits):**

| Criterion | Rule | Tracks failing independently | Primary reason (of 21,654 excluded) |
|---|---|---|---|
| organizer QC | `qc_pass` | 703 (the 1-s movie) | 703 |
| technical validation | any of 20 checks | 1 | 1 |
| minimum detections | ≥ 20 | 4,131 | 4,131 |
| minimum duration | ≥ 0.25 s | 194 | 0 (already excluded above) |
| global gap fraction | ≤ 0.20 | 10,943 | 9,534 |
| unclassified fraction | = 0 | 8,200 | 3,824 |
| local gap density | bad-window fraction ≤ 0.10 (0.5 s windows; bad = local gap fraction > 0.3) | 11,545 | 3,461 |

**Result.** 98,838 tracks → 98,135 pass organizer QC → **77,184 retained (78.1 % of all tracks)**; 274 of 275 movies and all 23 wells retain trajectories; 163,849 DC-MSS segments (All) and 19,948,158 positions are retained. A provisional reference count of 75,808 retained trajectories (origin not documented) differs from ours by +1,376; all but 7 of the difference is explained by treating a missing `frac_unclassified` as zero (a strict re-run gave 75,815). The default (treat as zero) was kept.

**Selection effects (OURS, documented in the report).** Retention differs by condition: Calu-3 Wuhan 86.8 %, Omicron 82.4 %, NL63-inactive 78.3 %, NL63-active 77.7 %; LLC Wuhan 84.3 %, NL63-inactive 64.0 %, NL63-active 57.8 %; by dominant state, immobile-dominant tracks are retained least (68.8 % vs 92.1 % for free-dominant). A permissive 20-detection minimum was chosen because stricter length filtering disproportionately removes NL63 tracks. Retention by well ranges from 51.5 % (LLC well 4, NL63-active) to 90.0 % (Calu-3 day-1 well 1, Wuhan) of QC-passed tracks.

**Wells are the replicate unit.** Trajectories from the same movie or well are not statistically independent, so all comparisons use equal-well weighting (well- and movie-level summaries are never pooled; comparisons require ≥ 3 movies and ≥ 50 trajectories per side). Whether wells within a day are independent biological preparations is not documented (the organizers call the two Calu-3 days "biological replicates"); 2–3 wells per condition per day is therefore a thin basis for inference.

**All vs Land.** `All` is the reference for all primary datasets. Every All-vs-Land discrepancy (5,895 of 89,207 landing tracks, 6.6 %) is a confined ↔ immobile swap, i.e. originates in the organizers' reclassification, whose effective level differs between All and Land (so Land `class_final` is not comparable with All).

<p align="center"><img src="results/reports/figures/criterion_impact.png" width="48%"> <img src="results/reports/figures/gap_diagnostics.png" width="48%"></p>

---

## 4. Motion fingerprints F1, F2, F3 and T

*Code:* `code/fingerprint/vfpfull/` (extraction), `code/fingerprint/tools/build_feature_catalogue.py` (catalogue) · *report:* [`results/feature_clustering_v1/reports/feature_development_and_reliability_report.md`](results/feature_clustering_v1/reports/feature_development_and_reliability_report.md)

### 4.1 Provenance
* **(ORG)** coordinates and frames (TrackMate); DC-MSS segments, `class_final`, the supplied segment diffusion coefficient.
* **(OURS)** all descriptors below, computed from (ORG) positions and segments with our own support rules; the *idea* of several shape descriptors (Wagner-type asymmetry, fractal-dimension/complexity, moment-scaling-spectrum slope) comes from the single-particle-tracking literature and is **adapted, not reproduced**.
* The supplied segment D is per-frame, not µm²/s, and compresses missing frames; we replaced it with a gap-aware, unit-corrected recomputation (§5).

### 4.2 How many features? (exact counts, no mixing of levels)

| Level | Count | Meaning |
|---|---|---|
| Initially screened candidate descriptors | **274** (F1 63 + F2 121 + F3 90) | first catalogue on the 5,000-trajectory pilot sample |
| Corrections and supplementary additions | 65 (F1 +12, F2 +38, F3 +15) | gap-aware D, interpolated MSD, normalised variants … |
| **Complete documented catalogue** | **344 rows** | 274 + 65 + 5 derived columns |
| **Primary conceptual descriptors** | **18** (F1 6 + F2 7 + F3 5) | the default analysis |
| Primary **encoded** dimension | **22 columns** in the pilot (`vfp/preprocess.py`: `first_state` and `final_state` one-hot coded against a reference level, `immobile`, i.e. 3 columns each: 6 + 7 + 3 + 3 + 3) · **24 columns** in the full-dataset code (`vfpfull/prep.py`: symmetric one-hot with all four levels, 4 columns each) | encoding of the same 18 concepts - **not** a discrepancy. F3 is 5 concepts → 9 (reference level) or 11 (full one-hot) encoded columns |
| **Extended** conceptual descriptors | **33** = 18 primary + **15 additions** (F1 +5, F2 +4, F3 +6; `vfp/manifests.py`), i.e. F1 11 + F2 11 + F3 11. Encoded: **37 columns** (33 − 2 categoricals + 2 × 3 one-hot), matching the pilot report. The text of the source reports says "34 conceptual descriptors" / "16 additions", which is an off-by-one in the wording: the explicit lists, the code and the 37 encoded columns all give 33 / 15 | not used as the default (§4.5). Catalogue status `extended_candidate` = 38 rows (a count of catalogue *rows*, not of the manifest's 15 additions) |
| T (detailed multi-state temporal representation) | **11 conceptual descriptors** (≈ 16 encoded columns, inferred from code) | multi-state trajectories only |
| **Supplementary extracted** temporal descriptors | 103 columns in the full-extraction table (transition counts/rates, dwell times, early/late halves …) | extracted for interpretation and the direct analyses; **not** a descriptor-count inconsistency and not all clustered |

Three different things are counted in this table and must not be mixed: **conceptual descriptors** (the design-level list: 18 primary, 33 extended), **encoded dimensions** (what enters PCA/clustering after one-hot coding: 22 or 24 primary, 37 extended in the pilot) and **supplementary extracted descriptors** (the 103-column temporal table and the 344-row catalogue).

Catalogue status of all 344 rows: primary 18 · extended candidate 38 · excluded as redundant 82 · excluded as unreliable 63 · diagnostic only 27 · not selected 116.

### 4.3 Primary descriptors

| Block | Descriptor | What it measures | Unit | Origin |
|---|---|---|---|---|
| **F1** physical (position-only) | `D_effective_100ms` | MSD(0.1 s)/(4·0.1 s), an effective, timescale-explicit mobility (not a Brownian claim) | µm²/s | OURS |
| F1 | `alpha_nonnegative` | anomalous exponent of the MSD, constrained ≥ 0 | – | OURS (corrected) |
| F1 | `radius_gyration_um` | RMS distance from the trajectory centroid | µm | OURS |
| F1 | `asymmetry_wagner` | anisotropy of the position gyration tensor | – | OURS, idea from literature (adapted) |
| F1 | `displacement_autocorrelation_normalized` | lag-1 displacement autocorrelation, bounded [−1, 1] | – | OURS (corrected) |
| F1 | `trajectory_complexity_index` | rescaled fractal-dimension/tortuosity estimator (> 2 for 1,897 trajectories, flagged) | – | OURS, idea from literature (adapted) |
| **F2** state composition | `time_frac_immobile / confined / free / directed` | share of *observation time* in each DC-MSS state | fraction | OURS from ORG states |
| F2 | `occupancy_entropy` | Shannon entropy of the four fractions (exact function of them; removed in reduced sets) | – | OURS |
| F2 | `global_D_dcmss_gap_aware_time_weighted_mean` | gap-aware recomputed D, time-weighted mean | µm²/s | OURS |
| F2 | `global_mss_slope_median` | median moment-scaling-spectrum slope over segments | – | ORG quantity aggregated by us |
| **F3** temporal | `switching_rate_per_s` | state transitions per second | s⁻¹ | OURS |
| F3 | `longest_run_fraction` | longest same-state run / duration | fraction | OURS |
| F3 | `first_state`, `final_state` | categorical boundary states (never treated as ordinal) | – | OURS |
| F3 | `half_mobility_change_normalized` | (late − early)/(late + early) mobility between the two halves | – | OURS |
| **T** multi-state temporal | switching rate, longest-run fraction, rates toward / away from immobility and of immediate reversals (A→B→A), the four early→late occupancy changes (projected to 3 contrasts), first/final state | explicit transition direction and temporal ordering | – | OURS |

### 4.4 Complementarity
* `D_effective_100ms` and the gap-aware segment D are the **same measurement of mobility** (Spearman +0.99): the contribution of F2 is the *state partition*, not the speed.
* F1 is the only block that does not use the segmentation: primary F1 partitions agree with the occupied-state set at ARI 0.42 vs up to 0.96 for partitions containing F2/F3 inputs; within a fixed dominant state the F1 partition tracks the state set at ARI 0.04 (F2 0.91, F3 0.87).
* Within a fixed occupied-state set, F3 tracks the first→final sequence (ARI 0.55 vs 0.008 with dominant state): *same occupancies, different temporal order*.
* F1-containing models are the most predictable from technical covariates alone (balanced accuracy 0.92–0.99 vs baseline 0.5 for two F1 shortlisted models), i.e. F1 is also the block most exposed to acquisition effects.

### 4.5 Why the "extended" set was not retained as the default
Extended clustering costs 11.2 % of trajectories (4,389 vs 4,943 complete cases in the pilot), raises the effective dimensionality by ≈ 40 %, lowers silhouette in 5 of 7 combinations, and "the two most complementary additions are the two least reliable" (`step_cv_robust` RMSE/IQR 0.768; `step_skew` 1.846). Scaling sensitivity is extreme (median ARI standard vs robust scaling 0.910 for primary F1 vs 0.029 for extended F1+F2). One benefit: step-shape structure inside F1. The extended manifest was fixed *before* any extended clustering from reliability evidence alone; it remains a hypothesis-generating variant for **future** use (e.g. if step-shape heterogeneity becomes the question). Extended-feature clustering at scale and descriptor-perturbation stability of cluster *assignments* were **not** run.

<p align="center"><img src="results/feature_clustering_v1/figures/pca/loadings_primary__F1F2F3__canonical.png" width="60%"></p>

---

## 5. Reliability and descriptor sensitivity

*Code:* `code/fingerprint/notebook_code/viral_fingerprint_{screening,reliability}.py`, `code/original_notebooks/viral_fingerprint_downsampling.ipynb` · *tables:* [`results/feature_corrections_reliability_v1/`](results/feature_corrections_reliability_v1/), [`results/feature_clustering_v1/review/`](results/feature_clustering_v1/review/) · 107 / 107 reported findings were independently re-derived in the project (`review/verification_checks.csv`).

| Perturbation | Design | Main result |
|---|---|---|
| **Missing detections** | 172 gap-free reference windows × 4 gap levels (5–20 %) × 2 patterns (isolated, bursts of 2–4) × 10 repeats = 13,760 trials, 0 errors; first/last detection kept so duration is unchanged | `radius_gyration_um` most gap-tolerant; `half_mobility_change_normalized` median relative error 41–47 % even at 20 % gaps; 3.9 % of perturbed trials fail the cleaning criteria (retained on purpose). Zero eligible long *directed* references → no reliability claim for directed motion at length |
| **Shortening** | 46 windows ≥ 100 detections (45 ≥ 200) truncated to 20–150 detections; 4,540 trials | apparent-D bias non-positive in all 10 settings: the pooled "short tracks have higher D" is **not** reproduced by truncating the same particle; short length costs precision (median relative error 23.9 % at 20 detections, 5.4 % at 150), not bias |
| **Down-sampling / frame interval** | 263 windows from 248 trajectories, every 2nd, 3rd … frame, 2,367 paired comparisons; matched physical-time baselines | RMSE/IQR: `radius_gyration_um` 0.016, `D_effective_100ms` 0.043, `alpha_nonnegative` 0.092, `asymmetry_wagner` 0.203, `displacement_autocorrelation_normalized` 0.238, `half_mobility_change_normalized` **0.881** (worst) |
| **Correlation / redundancy** | 274 candidates, ≥ 100 joint pairs | 960 pairs with \|ρ\| ≥ 0.90; first redundancy rule had two defects (pooled correlation misleads: immobile-weighted D vs immobile fraction ρ = 0.943 pooled but 0.052 where the state is present) → corrected rule, 1,104 partitions refitted |
| **Structural missingness / constants** | pilot: 81.84 % single-state | most F3 descriptors are structurally constant for single-state tracks; never imputed as zero; `fitted_msd_200ms_um2` is structurally empty (0 %) and excluded |
| **Duration dependence** | pooled and by well/state/condition | `D_effective_100ms` vs duration ρ = −0.507, negative in all 23 wells; mechanisms (fast particles lost vs immobilised particles stay trackable) cannot be separated → duration is a covariate, not "corrected" |
| **Supplied segment D** | 10,485 segments re-estimated | the supplied D reproduces with *compressed* (index) lags in 98.8 % of cases vs 55.2 % with true frame lags: it is per-frame and not in µm²/s; 44.6 % of segments contain gaps |

**What worked:** timescale-explicit F1 mobility, shape/extent descriptors, interpolation within the MSD curve (never of coordinates), the gap-aware D, paired physical-window baselines.
**What did not:** one-frame apparent D under down-sampling (it fails definitionally), temporal-evolution descriptors (weakest link), step-variability descriptors, descriptors that need long directed references.
**Advantage of a common physical lag:** `D_effective_100ms` (RMSE/IQR 0.043) nearly matches the purpose-built common-lag estimator (0.039) and is ≈ 4× more robust than the gap-aware DC-MSS D (0.188) when the frame rate is halved - the decisive argument for using F1 mobility, not the segment D, as the primary mobility descriptor.

> **Explicit asymmetry in the evidence.** The robustness of **position-based descriptors** (F1) was investigated extensively (gaps, length, down-sampling, redundancy, duration). The robustness of **DC-MSS state segmentation** and of every state-based descriptor (159 F2 descriptors, and F3, which relies on states) was **not** perturbation-tested, because that would require re-running DC-MSS on perturbed trajectories. Later checks (§7) examine the relabelling step and population selection, *not* DC-MSS itself. "Unavailable robustness is not demonstrated robustness."

---

## 6. Unsupervised clustering and methodological evolution

### 6.1 First approach: a mathematically optimal partition (pilot, 5,000 trajectories)
*Code:* `code/fingerprint/vfp/`, `code/fingerprint/run/s1…s15` · *report:* [`results/feature_clustering_v1/reports/fingerprint_pca_and_clustering_report.md`](results/feature_clustering_v1/reports/fingerprint_pca_and_clustering_report.md)

Seven fingerprint combinations (F1, F2, F3, F1+F2, F1+F3, F2+F3, F1+F2+F3) × {primary, extended} = 14 representations; 13 preprocessing configurations (log/log1p/Hellinger transforms, standard vs robust scaling, block weighting 1/√p, redundancy reduction, one-hot encoding, PCA with all / 2 / 3 / 90 %-variance components; two ways of combining blocks); k-means and Ward (k = 2–10), Gaussian mixtures (full/diagonal), HDBSCAN (min cluster size {25, 50, 100, 150, 250} × min samples {5, 25}); silhouette, Calinski–Harabasz, Davies–Bouldin, BIC/AIC, gap statistic; stability by seed (10), subsampling (20 × 80 %), and leave-one-well-out (23 wells), refitting the whole chain each time. **12,834 partitions** were fitted.

**Why a single best partition was insufficient:**
1. The best partitions of F2/F3-containing representations reproduce the **occupied-state set** (ARI up to 0.96) - which is handed to the algorithm by one-hot boundary states and structural zeros. The highest silhouette (0.87) is "essentially a relabelling" of it, and stability is high for the same reason ("high stability is not evidence of discovery").
2. BIC and the gap statistic give no sensible k (BIC minima at k = 10–29; no interior gap solution).
3. Scaling choice changes the partition almost completely (median ARI 0.495) with no principled way to choose.
4. Technical confounding: an F1 split can be predicted from technical covariates alone with balanced accuracy 0.92–0.99.
5. A first reading ("the dominant result is negative") was later judged **overstated**: DC-MSS classifies segments whereas fingerprints describe whole trajectories, and with 82 % single-state trajectories agreement with the state set is almost arithmetically unavoidable; the multi-state question was under-powered (908 multi-state trajectories), not answered negatively. Comparing cluster labels with condition labels by ARI is not a test of biological difference; the right question is whether the *distribution over clusters differs between conditions at well level*.

The pilot therefore delivered a **shortlist through 12 explicit lenses** (29 entries, 25 distinct partitions out of 1,116) instead of a winner - see [`results/feature_clustering_v1/interpretation/model_shortlist.md`](results/feature_clustering_v1/interpretation/model_shortlist.md).

### 6.2 Transition to complementary solutions and recurrent phenotypes
*Code:* `code/fingerprint/vfpfull/`, `run/f1…f7`, `run/s0_population.py`, `phen/`, `catalog/` · *reports:* [`feature_extraction_report`](results/feature_clustering_full_primary_v1/reports/feature_extraction_report.md), [`S24_branchA_homogeneous_acquisition`](results/feature_clustering_S24_primary_v1/reports/S24_branchA_homogeneous_acquisition.md), [`final_integration_and_completion`](results/model_family_comparison_v1/reports/final_integration_and_completion.md), [`automatic_phenotype_catalogue`](results/automatic_motion_phenotype_discovery_v1/reports/automatic_phenotype_catalogue.md)

* **Scale-up.** Primary descriptors were extracted for all 77,184 trajectories; the optimised extractor was verified against the pilot features on 633 trajectories from 12 movies (60 / 60 columns identical, max difference 0). Features are never recomputed per model.
* **Two model families.** **FULL**: fitted on all retained trajectories. **S24**: fitted only on the 29,916 Calu-3 trajectories acquired at 23.9 ms (129 movies, 13 wells), with S20/S33 held out of preprocessing, scaling, PCA and clustering, so that acquisition setting cannot explain a phenotype.
* **Global and multi-state models are separate.** Each family has 330 models: 168 *global* (all trajectories; 7 representations × k-means k = 2–10, full-covariance GMM k = 2–10, 6 HDBSCAN configurations) and 162 *multi-state* (only multi-state trajectories, including T and T+F2). Total **660 models**. *A multi-state F1 model uses position-based features only, but the population it clusters - multi-state trajectories - is still selected by the DC-MSS state classification (`class_final`), so such models are not independent of the state definition.* Multi-state families report both *conditional* prevalence (share of multi-state trajectories) and *unconditional* prevalence (share of all trajectories); the two can disagree (§7).
* **Candidate selection without choosing a model.** Seven complementary strategies (common preferential, rare enriched, apparently condition-specific, shared by a subset, universal reliable, reproducible pattern, multi-state temporal), each with Pareto fronts and diversity caps; objectives are never collapsed into one score. Result: 397 strategy rows → **320 unique shortlisted clusters from 192 models**.
* **Families.** Clusters are grouped into **phenotype families** by membership overlap (Jaccard ≥ 0.5, or asymmetric containment) **and** agreement of the motion profile, never by biological prevalence alone. Jaccard 0.4 / 0.5 / 0.6 / 0.7 would give 31 / **34** / 43 / 59 families. **34 families (PF01–PF34; 12 global, 22 multi-state)**. Families are **not mutually exclusive**: they come from different partitions, so one trajectory can belong to several.
* **Profiling.** Each family has physical, state-occupancy and temporal profiles, equal-well prevalence per condition, a descriptive label (occupancy class + observation-duration class + mobility + diffusion type + switching) and a match (or none) against 16 literature-informed reference behaviours; 6 of 34 match none and are retained.
* **Technical flag.** PF34 (24 trajectories, short tracks) is flagged, not deleted.
* **Recurrence is not validation.** The models share descriptors, preprocessing and trajectories, so a phenotype recurring across models is expected. "No multiplicity correction can make a selected candidate into a validated finding."

### 6.3 The final valid catalogue and the HDBSCAN noise-label issue
Three families (PF15, PF21, PF29) had as representative the HDBSCAN **noise** label (`-1`) because a string test compared labels with `"noise"` while the saved labels are integer `-1` (7 of 320 shortlisted clusters affected; none of the 18 priority families). They are **excluded**; PF21's representative was *not* re-chosen. The **final valid catalogue has 31 families**; the corrected table is [`results/final_targeted_validation_v1/tables/t0_catalogue_corrected.csv`](results/final_targeted_validation_v1/tables/t0_catalogue_corrected.csv). Whether earlier phenotype-discovery modules used the same string test was not re-checked.
*Note on names:* the automatic label of a family (catalogue report) and the descriptive name later used for interpretation can differ (e.g. PF10 is "predominantly immobile … single transition, no reference match" in the catalogue and "multi-state trajectories dominated by confined → immobile transitions" in the targeted-validation report).

<p align="center"><img src="results/automatic_motion_phenotype_discovery_v1/figures/master_heatmap_global.png" width="48%"> <img src="results/automatic_motion_phenotype_discovery_v1/figures/master_heatmap_multistate_conditional.png" width="48%"></p>

**Real trajectories.** The gallery shows typical members (chosen to span the distance-to-centroid distribution, not the most photogenic ones) of every family:

![Representative trajectory gallery](results/automatic_motion_phenotype_discovery_v1/figures/representative_trajectory_gallery.png)

---

## 7. Experimental variability and validation

*Reports:* [`final_scientific_findings.md`](results/final_targeted_validation_v1/reports/final_scientific_findings.md) and the four [`day_effect_*.md`](results/day_effect_investigation_wuhan_v1/reports/) reports.

### 7.1 Levels of variability that were examined
| Source | What was found |
|---|---|
| **Within movie / well** | Movie-to-movie spread inside one well is large; movie-level Jensen–Shannon distance (DC-MSS occupancy) is 0.201 within a well vs 0.215 between days (Wuhan Calu-3), i.e. the day effect is only ≈ 7 % larger than ordinary within-well movie variation |
| **Between wells** | Headline contrasts are completely separated for 2 vs 2 wells on both days; "2 vs 2 separation can occur by chance in ≈ 1/3 of random orderings" |
| **Between days** | Direction usually agrees, magnitude changes (PF11 +12.7 → +6.8 pp; PF07 +3.3 → +8.1 pp); **two families contradict** (PF01 +11.95 vs −6.61 pp; PF08 conditional +15.59 vs −1.89 pp). Wuhan catalogue prevalences move ≈ 6× more between days than NL63-inactive's (median \|D1→D2\| 2.16 vs 0.38 pp) |
| **Acquisition settings** | see 7.2 |
| **Observation duration** | the dominant confounder of multi-state fraction (7.3) |
| **Inoculum volume** | recorded volume does not demonstrably drive fingerprints; every different-volume pair is on day 1 and confounded with day; one pair (NL63-inactive 5 vs 10 µL) behaves like a dose effect but is a single well pair and "should not be used to support a dose claim" |
| **Detected-particle density** | day-2 Wuhan movies are ≈ 1.8–2× denser than day-1 well 2 and have ≈ 2× the median observation duration; density is **not** virus concentration |
| **Trajectory selection** | filters retain 14–93 % depending on condition: itself a selection effect |
| **Immobility reclassification** | 34,386 segments (21 %) differ between `class_dcmss` and `class_final`; see 7.4 |

### 7.2 The unexplained Wuhan day-1 vs day-2 differences (Calu-3)
Trigger: Calu-3 day-1 well 2 has 5,492 original tracks vs 3,135 for day-2 well 2 (same recorded 1 µL), and DC-MSS state composition and fingerprint clusters differ between days (e.g. free fraction ≈ 0.26 vs 0.13–0.17).

| Hypothesis | Verdict |
|---|---|
| Frame interval / field of view explains it | **Withdrawn.** First reading ("33 ms pushes DC-MSS to *free*") was retracted after a within-day-1 contrast: the setting effect has the *opposite* sign (free −0.107 vs day effect +0.161) and `D_effective_100ms` +0.002 vs +0.244 (≈ 1 %). Setting does affect **tracking** (more, shorter, gappier tracks; −4.5/−17.1 pp cleaning retention in the two wells), but ROI and interval are perfectly confounded and cannot be separated |
| Observation duration / track length | **Supported** as the main driver of F3 day sensitivity (matched duration: F3 ratio 1.519 → 1.015); does not remove the DC-MSS/F2 gap |
| Concentration / inoculum | **Not supported** (day-2 is denser although day-1 has more tracks; tracks per 1,000 detections is the reciprocal of mean track length) |
| Dim "low-intensity" movies | **Rejected** as poor data: background offset removed (background 109 → 0, contrast 8.6×), not worse imaging |
| Pipeline invented it | **Rejected**: present in the organizers' DC-MSS output (JS 0.124 / 0.126) |
| Reclassification threshold | Not the cause (JS unchanged) |
| Spatial layout | Does not explain it beyond density |
| Residual biological preparation | **Cannot be excluded** and cannot be tested: a residual physical difference survives every restriction (`D_effective_100ms` day 2 / day 1 median ratio 0.75–0.87) but is not larger than within-well movie spread |

At a **matched setting**, DC-MSS and F2 day effects are indistinguishable from within-well variation (C/A 0.97–0.99), but F3 carries a real, unexplained day effect (1.24). The only fully setting-matched day-1/day-2 comparison, NL63-inactive, gives ratio 1.019. **Wuhan-vs-Omicron separation at matched setting is smaller than NL63-inactive day-1/day-2 repeatability for all 330 models.**

<p align="center"><img src="results/day_effect_investigation_wuhan_v1/figures/roi/f7_signed_effects.png" width="48%"> <img src="results/day_effect_investigation_wuhan_v1/figures/tracking/f2_density_vs_tracklength.png" width="48%"></p>

### 7.3 Duration-controlled temporal complexity
Equal-well multi-state-fraction excess of Wuhan over NL63 (pp; raw → direct-standardised to a common duration distribution):

| Population | vs NL63-active | vs NL63-inactive |
|---|---|---|
| Calu-3 day 1 (S24) | +10.98 → **+1.81** (separation lost) | +7.56 → +3.17 |
| Calu-3 day 2 (S24) | +19.99 → +5.50 (one active well; weakly supported) | +20.79 → +8.17 |
| LLC-MK2 day 1 (S20, t0) | +16.41 → **+11.02** | +17.24 → **+11.89** |

On day 1 the excess is "almost entirely duration-driven"; on day 2 and LLC-MK2 about half persists and is separated in every duration stratum (LLC: +6 pp at 0.5–2 s, +19 pp at ≥ 2 s; +5.3 pp in the first second alone). Omicron behaves like Wuhan (+0.32 pp standardised). *Caveat:* duration restriction can select a different sub-population.

![Duration control](results/final_targeted_validation_v1/figures/fig1_temporal_complexity_duration_control.png)

### 7.4 Sensitivity to selection and to state definition
Frozen-label filters (≥ 40/60 detections, ≥ 1/2 s, gap ≤ 0.10/0.05, combined; ≥ 10 trajectories per well): PF11, PF10 (conditional), PF07 keep sign and separation in 7/7 filters; multi-state and switching contrasts keep sign but shrink (ratio 0.21–1.10); PF25 shrinks under every filter; PF10 *unconditional* (day 2, LLC), `D_effective_100ms` on day 1 and immobile occupancy on day 2 are **not** robust. Re-labelling (threshold ×0.5–×2, 0.5–1.6 % of segments change): multi-state/switching ≤ ≈ 9 %. **Dropping the reclassification altogether** (original DC-MSS) enlarges multi-state contrasts by 8–35 % and flips day-2 immobile-occupancy (+1.86 vs −4.50 pp). Conclusions therefore do **not** depend on the exact threshold but **do** depend on applying the reclassification. This is a robustness check of the relabelled states, *not* a validation of the (inferred) threshold nor of DC-MSS.

![Sensitivity](results/final_targeted_validation_v1/figures/fig2_descriptor_phenotype_sensitivity.png)

### 7.5 Global vs conditional prevalence
For multi-state families *unconditional* enrichment largely follows the multi-state fraction (Wuhan has more multi-state trajectories), so unconditional and conditional contrasts can have opposite signs although each is arithmetically correct (PF10 inactive − Wuhan: conditional +21.1 / +9.3 / +14.0 pp, unconditional +2.1 / −3.4 / −2.2 pp: a *denominator effect*). The conditional contrast is the informative one for phenotype *composition*; the unconditional one for population-level prevalence. For global models the two coincide.

### 7.6 Supported vs confounded comparisons

| Comparison | Status |
|---|---|
| Wuhan vs NL63-active / inactive within one population (Calu-3 day 1, Calu-3 day 2, LLC day 1) | **supported** (replicate-based; 2–3 wells per side) |
| Calu-3 vs LLC-MK2 | **confounded**: cell line ≡ session ≡ acquisition setting; the only same-virus comparison is NL63-active (Calu-3 day 2 S20 vs LLC day 1 S20); Wuhan was not compared across cell lines with matching controls |
| Day 1 vs day 2 | **confounded**: day, preparation, density, session inseparable |
| Omicron vs Wuhan | day 1 S24 only; Omicron day 2 exists only at S20 → no repeatability |
| t0 vs 30 min | same-well comparison, but different movies and fields of view |

**Associations that were rejected or weakened:** PF25 (Omicron − Wuhan +2.86 → +1.32 pp at t0, separation lost); PF08 and PF01 (reverse on day 2); PF10 and PF20 unconditional (reverse); PF09 (rests on one active-NL63 observation on day 2); "PF30 absent from active NL63" (present: 0 on day 1, 1 on day 2, 37 on LLC-MK2); `D_effective_100ms` fragile on day 1.

---

## 8. Direct motion-state sequence analysis

*Code:* `code/fingerprint/final/runs.py`, `run/w1_motifs.py`, `w2_episodes.py`, `w3_spatial.py` · *report:* [`results/final_interaction_patterns_v1/reports/interaction_patterns_report.md`](results/final_interaction_patterns_v1/reports/interaction_patterns_report.md)

**No clustering is needed here.** From the existing segment table, consecutive segments with the same state were merged into *runs*; "mobile" = free or directed, "restricted" = immobile or confined. Integrity: of 86,665 segment boundaries, 0 cross unobserved frames; missing frames lie *inside* 45.1 % of segments, so no transition spans a gap. Contrasts are computed with duration standardisation (five strata), repeated in the first 1 s and 2 s of tracks and re-computed with the original DC-MSS states, **but robustness differs from result to result**: it holds for the selected headline contrast (release after a restricted start, Finding 1) and fails for several others (see the motif count, the original-DC-MSS reversals and the spatial pilot below). It must not be generalised to all sequence or episode results. Descriptors of **observed** state sequences - not of binding or unbinding.

* **Motifs** (nine predefined, e.g. free→confined, immobile→free, free→confined→free). Among 171 evaluated contrasts only 8 met the full robustness rule (all Wuhan − NL63-inactive); confined→directed→confined is essentially unobservable (≤ 3 trajectories per population).
* **Recovery after a restricted start:** see Finding 1 in §10.
* **Duration of restricted motion, reversibility, exit hazards:** whole-track immobility lasts a median 16.3 / 10.4 / 13.2 s for Wuhan (day 1, day 2, LLC) vs 1.9 / 1.4 / 1.4 s for NL63-inactive. The censoring-aware exit hazard from immobile episodes **falls with dwell time** (Wuhan day 1: 0.43 → 0.014 per s from the 0.5–1 s band to ≥ 10 s; NL63-inactive 0.275 → 0.029): a mixture of faster- and slower-leaving observed episodes.
* **Negative / inconclusive:** (i) the Calu-3 vs LLC-MK2 *sequence grammar* shift (after a free run: confined in Calu-3, immobile in LLC) **disappears under original DC-MSS** - it sits on the confined/immobile boundary, which depends on session; (ii) "repeated immobile episodes" is higher in Wuhan under original DC-MSS (+9.0 / +12.7 / +10.8 pp) but not robust under final states (−1.0 / +1.9 / +6.5); (iii) share of tracks *starting* restricted is duration-dependent and not claimed; (iv) **spatial pilot** (one point per trajectory, 12 movies): split-half reproducible in only **2 of 8** evaluable movies; no hotspot is identified and none is claimed.

![Sequence fingerprints](results/final_interaction_patterns_v1/figures/fig1_transition_fingerprints.png)

---

## 9. Integration of fingerprints and direct sequences

*Code:* `code/fingerprint/run/x1_integration.py`, `x2_analysis.py` · *report:* [`results/final_fingerprint_sequence_integration_v1/reports/integration_report.md`](results/final_fingerprint_sequence_integration_v1/reports/integration_report.md)

Frozen cluster assignments of the **31 valid families** were joined to ten direct behaviours (0 label IDs absent, 0 duplicates). Purity P (share of a family's members showing the behaviour) and coverage C (share of the behaviour captured by the family) are reported with explicit denominators (zero / undefined / absent / low-support are never merged).

| Behaviour (Calu-3 day 1 S24) | **Eligible reference population** (denominator for P, C and baseline prevalence) | Baseline prevalence | Best family | P / C (%) | F1-only best |
|---|---|---:|---|---|---|
| Whole-track immobility | all D1 S24 trajectories labelled by the *global* model (n = 16,837) | 10.0 % | PF06 | 100 / 66 | PF11: 50 / 40 |
| Release among restricted starters | restricted-start trajectories inside the *multi-state* reference (n = 1,263 of 2,448) | 69 % | PF02 / PF16 | 100 / 79 · 77 / 89 | PF17: 88 / 20 |
| Release from immobile starts | immobile-start trajectories inside the multi-state reference (n = 405) | 61 % | PF05 / PF13 | 99 / 80 · 100 / 57 | PF17: 84 / 33 |
| Repeated immobile episodes | multi-state trajectories (n = 2,448) | 8.6 % | PF04 | 100 / 67 | PF03: 41 / 70 |
| Interrupted immobilisation I→mobile→I | multi-state trajectories (n = 2,448) | 4.2 % | PF04 | 61 / 77 (enrichment +8.1 vs +48.0 pp under original DC-MSS) | PF30: 43 / 56 |
| Transient confinement F→C→F | multi-state trajectories (n = 2,448) | 6.4 % | PF14 | 38 / 88 | none |
| Progressive immobilisation C→I | multi-state trajectories (n = 2,448) | 13 % | PF10 | 66 / 75 | PF20: 41 / 92 |
| Complex multiphase ≥ 4 runs | multi-state trajectories (n = 2,448) | 7.5 % | PF32 / PF33 | 49 / 49 · 50 / 43 | PF20: 17 / 65 |
| Reaches movie end while immobile | multi-state trajectories (n = 2,448) | 4.0 % | PF12 | 50 / 64 | PF30: 43 / 40 |

*Reading the table.* The reference population differs between rows: only the first row uses all trajectories of the population; every other row is **conditional on the multi-state reference** (and rows 2–3 additionally on the starting state). A baseline prevalence of, say, 4.0 % therefore means 4.0 % *of multi-state trajectories*, and purity/coverage values are not comparable across rows with different references. Multi-state references already have a high release rate (69 %), which limits enrichment for release families. (Counts: `results/final_fingerprint_sequence_integration_v1/tables/x1_phenotype_behaviour_metrics.csv`; P/C are equal-well values as in the report, pooled values are in the table.)

* **Do fingerprints recognise the behaviours?** State-composition behaviours well; sequence-order behaviours partly; rare three-step progressions (F→C→I, 0.8 % of tracks) and movie-boundary censoring are not captured.
* **F1's complementary contribution.** Position-only F1 recovers part of several behaviours *indirectly* (e.g. PF30: 61 % of members have an immobile episode followed by mobility vs 10 % overall; PF17 high-purity release), with low-to-moderate coverage and it fails for F→C→F - the most interesting complementary result, because the F1 *descriptors* do not use the confined/immobile threshold. Caveat: the multi-state F1 models (e.g. PF30, PF17, PF03, PF20) cluster only trajectories already selected as multi-state by the DC-MSS state classification, and the behaviours they are compared with are defined from the same states, so they are position-based in their features but **not independent of the state definition** in their population.
* **Explicit vs indirect encoding.** F2 holds the time fractions, F3 the first/final state and longest run, T the transition counts: much of the top performance is built in ("release among restricted starters" is almost algebraically implied by F2/F3, so PF02/PF16 are not independent discoveries).
* **PF13** is a genuine but narrow release-like phenotype (115 day-1 members, all start immobile, 94 % show immobile → mobile) capturing 17 % of release among all restricted starters.
* **Two immobility regimes in the fingerprints (PF07 S24 vs PF11 FULL; day 1 / day 2):** whole-track immobile 80 / 74 % vs 54 / 48 %; reaches movie end while immobile 43.9 / 46.3 % vs 2.5 / 2.7 %; median duration 35.3 / 22.9 s vs 1.7 / 2.5 s; median `D_effective` 0.02 / 0.06 vs 0.23 / 0.22 µm²/s; the two families hardly overlap (7 and 9 trajectories). The difference persists within duration strata but ≥ 5 s remains duration-confounded.
* **Agreement with direct results:** of 45 Wuhan − inactive family/behaviour/population comparisons, membership and direct differences agree in sign in 33 (17 of 22 where both are separated).
* **Environment.** PF30 (F1-only; immobile-centred reversible sequences) and PF33 (confinement-centred multiphase) mirror the direct Calu-3 vs LLC-MK2 sequence difference but remain session-confounded.
* **Time course (t0 → 30 min), interpreted cautiously.** Within each family's own reference population, the rise of immobile occupancy is larger in several reversible/interrupted-immobility families (PF16, PF04, PF30, PF18) than in the whole-trajectory PF11. This is a descriptive contribution analysis only: the families **overlap** (one trajectory can belong to several), they use **different reference populations** (broad F3 families cover about half of their reference; S24 families cover only 5 wells), and the analysis was **not duration-standardised** and compares different movies. We therefore do **not** conclude that reversible/interrupted families explain most of the overall immobility increase.

> **Agreement here is methodological consistency, not independent validation:** both approaches use the same trajectories and (for F2/F3/T) the same DC-MSS states; FULL and S24 labels are not held-out.

![Integration](results/final_fingerprint_sequence_integration_v1/figures/fig2_behaviour_recognition_purity_coverage.png)

---

## 10. Main discoveries and hypotheses in descending evidential strength

The brief's seven items are all covered below; they are **ordered by assessed evidential strength**, so the numbering differs from the brief in places (brief number in parentheses). All are descriptions of particle motion; none claims attachment, detachment, entry, infectivity or internalisation.

### Finding 1 [R] (brief 1) - Restricted starts are released to mobile states far more often for Wuhan than for NL63
* **Motion type.** Trajectories that *start* immobile/confined and later contain a free/directed run.
* **Families.** Direct sequence result; captured by PF02, PF05, PF16 (F2/F3-based) and, narrowly, PF13 (T+F2) - those families encode the behaviour almost by construction.
* **Conditions.** Calu-3 day 1 and day 2 (S24), LLC-MK2 day 1 (S20, t0).
* **Quantitative evidence (equal-well %, raw).** Wuhan 29.2 / 25.0 / 18.2 vs NL63-inactive 10.7 / 6.6 / 3.3; NL63-active 11.7 / 7.6 / 4.4; Omicron 23.6 (day 1). Duration-standardised Wuhan − inactive **+22.6 / +13.1 / +13.2 pp**, complete well separation in all three populations (≥ 93 positive trajectories on the smallest side), same sign in the first 1 s, first 2 s and under original DC-MSS. Wuhan − active +13.4 / +11.6 / +11.7 pp (same sign, but one active day-2 well → *supportive*). Active − inactive is small (+6.2 / +1.3 / +0.9), so the contrast is **Wuhan vs NL63**, not active vs inactive.
* **Consistency.** Companion contrasts (immobile → free among initially immobile +17.5 / +6.3 / +8.2; confined → immobile among initially confined −9.0 / −5.7 / −5.6) agree. **Not preserved** under original DC-MSS: the step-level "after a confined run, return to free" contrast (+28 / +11 / +20 pp → −1 / −8 / +6 pp).
* **Direct sequence support:** this *is* the direct analysis; the integration shows 33/45 sign-concordant family–direct comparisons.
* **Omicron.** Grouped with Wuhan in the same day-1 session (23.6 %): *supportive* of a virus-class grouping, not a separate Omicron result.
* **Literature-informed hypothesis (not a result).** The spike and NL63 (whose membrane protein binds heparan-sulfate proteoglycans; Naskalska 2019) use different attachment machinery, and surface glycans can tune mobility (HS restricting vs CS promoting diffusion for HSV-1; Abidine 2022). A compatible reading is that Wuhan restricted states are more transient or more heterogeneous in their engagement.
* **Alternatives.** Unknown inactivation method (inactive NL63 may be altered or aggregated); particle brightness/size or tracking differences between viruses; day/session; wells differ in cell condition; Wuhan tracks are longer (more opportunity for release).
* **Evidence assessment.** Strongest exploratory observation of the project; not a mechanism.

![Recovery](results/final_interaction_patterns_v1/figures/fig1_transition_fingerprints.png)

### Finding 2 [R for the descriptive pattern; H for interpretation] (brief 2) - Short-observed, prolonged-observed and reversible immobility
* **Motion type.** Whole-track immobility, split into (a) **short-observed** immobility (NL63: median whole-track immobile duration 1.4–1.9 s) and (b) a **prolonged-observed**, movie-limited subset in Wuhan (PF07-type), plus **reversible** restricted motion (immobile followed by mobility).
* **Families.** PF07 (S24, F1+F2; Wuhan-enriched) vs PF11 (FULL, F1; NL63-enriched); PF06; PF30 and PF04 for reversible/interrupted immobility.
* **Evidence.** Whole-track immobile median (s) Wuhan 16.3 / 10.4 / 13.2 vs NL63-inactive 1.9 / 1.4 / 1.4; **no crossover**: within every duration stratum ≥ 1 s Wuhan tracks are *less* often entirely immobile than NL63-inactive (≥ 5 s: 35 vs 55 %, 40 vs 62 %, 64 vs 87 %), so Wuhan prolonged immobility is a **subset**, not a general tendency. 51–66 % of PF07-labelled Wuhan tracks reach the end of the movie. PF07 higher in Wuhan (+3.3 / +8.1 pp), PF11 lower (−12.7 / −6.8 / −11.9 pp).
* **Consistency.** PF11 and PF07 survive 7/7 filters; exit hazard falls with dwell time; reversible immobile → mobile is more frequent in Wuhan (+10.7 / +5.5 / +5.0 pp) but repeated immobile episodes are sensitive to the immobile definition.
* **Caveats.** **Observation duration is not lifetime.** A trajectory ending while immobile is not evidence of a completed event; the movie bounds what is visible. Prolonged immobility remains density-associated (movie-level Spearman 0.57 for density vs PF07 prevalence); non-cell-associated particles cannot be excluded without a cell mask; PF07/PF11 are FULL/S24 labels (not held-out); PF07 cannot be evaluated on LLC-MK2.
* **Hypothesis.** NL63-inactive restricted motion is predominantly brief; Wuhan additionally has a minority of tracks that stay put for the whole observable time. **Alternatives:** debris/coverslip particles, density-dependent linking, photobleaching or drift, a mixture of populations rather than a single "bound" state.

![Immobile episodes](results/final_interaction_patterns_v1/figures/fig2_immobile_episodes.png)

### Finding 3 [R/S] (brief 5) - NL63 active vs inactive: Wuhan < active < inactive for immobile-type phenotypes
* **Evidence.** PF11 inactive − Wuhan +12.66 / +6.76 / +11.92 pp, complete separation in all three populations; PF10 conditional +21.1 / +9.3 / +14.0; NL63-active intermediate in all three (PF11 inactive − active +6.28 / +5.87 / +4.62 pp, separated in each). Survives all seven selection filters. Multi-state fraction does **not** separate active from inactive (7.4 % vs 7.4 % in the first second on LLC-MK2). PF09 (directed → confined) is slightly higher in active NL63 on day 1 (+2.75 pp) but rests on one active observation on day 2.
* **Caveats.** FULL models (not held-out); PF10 *unconditional* reverses on day 2 and LLC; mean immobile occupancy itself reverses on day 2 (−4.50 pp, not separated); day-1 difference small relative to well spread (inactive − active diff/SD 1.44).
* **Interpretation.** Active and inactive particles behave differently in motion; the inactivation method is unknown, so no specific explanation (surface-protein change, aggregation, detectability) is justified.
* **Assessment.** Moderate for "they differ"; none for any mechanism.

### Finding 4 [S] (brief 3) - Greater temporal heterogeneity in Wuhan after duration control (especially LLC-MK2)
* Numbers as in §7.3. On Calu-3 day 1 the excess vs NL63-active is "almost entirely duration-driven" (+10.98 → +1.81 pp, separation lost); on day 2 and LLC-MK2 roughly half remains (+8.17 and +11.89 pp vs inactive) and is separated in every duration stratum.
* **Families.** Multi-state fraction/switching (direct); multiphase PF32/PF33 and transient-confinement PF14 membership is higher in Wuhan (integration).
* **Caveats.** One active well on day 2; duration restriction may select a different sub-population; fixed-window contrasts on days 1/2 are small and sometimes change sign; density co-varies with duration, so technical (density-dependent linking) and biological explanations cannot be separated.
* **Hypothesis (H).** More reversible transitions between restricted and mobile states for SARS-CoV-2 than for NL63. **Assessment.** Supportive on two of three populations.

### Finding 5 [S/H] (brief 6) - Cell-environment differences (PF10, PF30, PF33)
* **Evidence (NL63-active, Calu-3 day 2 S20 vs LLC-MK2 day 1 S20, t0, duration-standardised; conditional share of multi-state trajectories).** PF10 +10.4 pp, PF33 +4.1, PF30 −8.2, PF18 −2.9. PF30 (LLC-enriched, immobile-centred reversible sequences) and PF33 (Calu-3-enriched, confinement-centred multiphase) keep sign and complete separation in every informative check (7 of 9; the other two have no phenotype trajectories); PF10 is separated overall, at ≥ 2 s and after standardisation but not in short strata.
* **Direct sequence support:** after a free run the next run is confined in Calu-3 and immobile in LLC-MK2 - **but this disappears under original DC-MSS** and cell line ≡ session ≡ setting.
* **What is and is not controlled.** The main comparison (NL63-active, Calu-3 day 2 vs LLC-MK2 day 1) is **matched** for acquisition setting (S20), acquisition window (t0) and - after standardisation - observation duration. What it cannot remove is the remaining confounding of cell line with experimental session/day, preparation and field of view; that **cannot be resolved with the available design**.
* **Caveats.** *Not an isolated cell-line effect.* PF30 is common on LLC-MK2 whatever the virus (Wuhan 12.4 / active 11.0 / inactive 12.4 %), i.e. environment- or session-associated (see also Finding 6a: in Calu-3 it separates Omicron from NL63-active).
* **Literature-informed hypotheses.** Cell-specific glycocalyx (HS/CS) composition, receptor distribution, cortical actin (Abidine 2022; literature on NL63 entry and ACE2 differences, checked in §11). *None of these was measured.* **Assessment.** Moderate for "the phenotype mix differs"; low for any cell-surface explanation.

### Finding 6 [S for the recurring Omicron vs NL63-active differences (PF11, PF30); H for Omicron-specific candidates] (brief 4) - Shared SARS-CoV-2 characteristics and candidate Omicron-specific patterns

Two different kinds of result are kept apart here: (6a) **recurring Omicron – NL63-active differences**, which repeat across two experimental days, and (6b) **weaker candidate Omicron – Wuhan differences**, which do not.

**6a. Recurring Omicron vs NL63-active differences [S].** Calu-3, equal-well prevalence (two wells per side; brackets give the lowest–highest well). Complete well separation occurs in **all six** comparisons below.

*PF11 - global prevalence (share of all trajectories); short-observed, low-mobility, mostly whole-track-immobile motion; FULL model (F1, k-means k = 7).*

| Population | Omicron | NL63 active | Omicron − active |
|---|---:|---:|---:|
| Calu-3 D1 S24 | 4.45 % (4.43–4.47) | 8.01 % (5.18–10.83) | −3.6 pp |
| Calu-3 D1 S24 t0 | 4.38 % (4.28–4.47) | 9.93 % (5.18–14.68) | −5.6 pp |
| Calu-3 D2 S20 | 10.55 % (9.99–11.10) | 17.13 % (15.59–18.67) | −6.6 pp |

*PF30 - conditional prevalence (share of multi-state trajectories); FULL model (multi-state, F1-only Gaussian mixture, k = 7).*

| Population | Omicron | NL63 active | Omicron − active |
|---|---:|---:|---:|
| Calu-3 D1 S24 | 3.79 % (2.94–4.64) | 0.00 % (0.00–0.00) | +3.8 pp |
| Calu-3 D1 S24 t0 | 3.31 % (1.98–4.64) | 0.00 % (0.00–0.00) | +3.3 pp |
| Calu-3 D2 S20 | 6.39 % (5.41–7.37) | 2.99 % (1.65–4.33) | +3.4 pp |

* **How strong is this?** The day-1 t0 population is a **subset** of the day-1 S24 population, not an independent experiment, so there are **two independent comparisons** (day 1, day 2), not three. Acquisition settings differ between the days (S24 vs S20) and the absolute prevalences differ, so only the *direction within a day* is compared. Both phenotypes come from **FULL** models (not held-out). These particular contrasts have **not** been given an additional duration-standardised validation. Hence *supportive* [S], not robust [R].
* **PF11** (lower in Omicron) is the same phenotype that is lower in Wuhan than in NL63 (Findings 2 and 3). Together they suggest a **potentially shared SARS-CoV-2 characteristic: a lower prevalence of shorter-observed, low-mobility motion than NL63.** This is **not** a statement of equivalence: on day 1 S24 Omicron (4.45 %) lies between Wuhan (1.63 %, wells 0.93–2.33) and NL63-active (8.01 %).
* **PF30** is of particular interest because it is discovered from **position-based F1 descriptors** and is nevertheless enriched in **reversible immobility** behaviours (§9: 61 % of its members have an immobile episode followed by mobility vs 10 % overall). Its F1 clustering is applied to **multi-state trajectories only**, so the features are position-based but the population is still selected by the DC-MSS state classification. PF30 is also similarly common across the viral conditions on LLC-MK2 (conditional prevalence at t0: Wuhan 12.4 %, NL63-active 11.0 %, NL63-inactive 12.4 %), so it is a **potentially context-dependent** phenotype: in Calu-3 it separates Omicron from NL63-active, whereas on LLC-MK2 it is common whatever the virus. The earlier wording "absent from active NL63" is true only for Calu-3 day 1 S24 (0 trajectories); at S20 on day 2, 22 NL63-active trajectories (3.0 %) carry it.
* **Not claimed:** a mechanism, a variant-specific signature, or any molecular interpretation.

**6b. Weaker candidate Omicron – Wuhan differences [H].**
* **Similarities, not equivalence:** Wuhan and Omicron have a similar multi-state excess over NL63 (standardised +0.32 pp Wuhan − Omicron, neither separated - an inconclusive difference, not evidence of equality) and a similar direction of release behaviour (Omicron 23.6 % vs Wuhan 29.2 % on day 1; the 5.6 pp gap was not tested for equivalence).
* **Exploratory variant-associated patterns** (PF13, PF18, PF28, PF25; +2.9 to +4.7 pp) were seen in Calu-3 day-1 S24 only. *Availability of labels differs from availability of acquisition-matched comparisons:* PF13 and PF25 are S24-fitted models, so their labels cannot be applied at S20 (Task 6 was not done); PF18 (and PF28) are **FULL-model** phenotypes, so labels exist for Omicron on day 2 (S20), but there is no acquisition-matched Omicron–Wuhan comparison there (Wuhan day 2 was acquired at S24; Omicron has no day-2 S24 data and no LLC-MK2 data) - and the day-1 enrichment is not visible against NL63-active on day 2 (PF18 5.4 % Omicron vs 5.9 % NL63-active, multi-state share). PF25 weakens under every filter (+2.86 → +1.32 pp at t0, separation lost). These patterns are retained as **exploratory** only.
* **Interpretation.** *"The data do not support a variant-specific surface-motion signature beyond small, unreplicated composition differences."* Omicron's reported higher heparan-sulfate affinity (a liposome-on-supported-membrane result; Conca 2025) did **not** translate into a distinct motion signature here, so affinity alone does not predict these phenotypes. **Assessment.** Weak for Omicron-specific patterns (keep as candidates); supportive for the recurring Omicron-vs-NL63-active differences in 6a.

### Finding 7 [H] (brief 7) - Time-dependent increase of immobile occupancy within the same well
* **Evidence.** Duration-standardised immobile occupancy, t0 → 30 min in the same well (11 wells, 4 viruses, both cell lines): rises in **10 of 11 wells, median +19.5 pp** (+7.5 to +27.1), identical under original DC-MSS; the single exception is Calu-3 day-1 NL63-active (10.8 → 2.0 %). The 60-min well (LLC-MK2 Wuhan) is non-monotonic. Reversible/interrupted-immobility families show a larger rise than whole-trajectory immobility (§9), but because families overlap, use different reference populations and were not duration-standardised, this does **not** show that they explain most of the overall increase.
* **Alternatives.** Different movies and fields of view; order of imaging, focus drift, bleaching, local cell coverage; n = 11 wells.
* **Assessment.** A design suggestion for a **same-field time-course**, not a kinetic result.

---

## 11. Contribution of Valency

**From trajectory fingerprints to literature-informed biological questions.** We used Valency's academic semantic-search integration in ChatGPT during the hackathon to connect our computational work with single-particle-tracking and virology research. As a team approaching the problem primarily from quantitative and computational backgrounds, we needed more than a collection of references: we needed to understand which motion measurements have an established physical meaning, which behaviours have been observed in other virus systems, and which biological hypotheses are compatible with our data.

Valency supported three stages of the project: **feature design, interpretation of discovered motion phenotypes, and identification of follow-up analysis directions**. Literature was used to guide interpretation, not to assign biological labels to trajectories or to select a desired scientific outcome.

### 11.1 Research workflow and provenance

The following chronology is reconstructed from our contemporaneous ChatGPT research discussions. The questions are paraphrased, not verbatim tool queries. The exact query strings, complete ranked result lists, and search exports were not saved in the local project. Some literature was found or checked through additional PubMed and publisher searches; we do not attribute every cited publication exclusively to Valency.

| Date (2026) | Research question | Documented use and contribution |
|---|---|---|
| 15 December - descriptor design | How can single-particle trajectories be characterised beyond diffusion coefficients, especially when the particle switches motion states? | Valency-assisted literature search on diffusional fingerprinting, trajectory geometry, motion classification and temporal descriptors. The contemporaneous discussion cited Pinholt (2021), Wagner (2017), Schirripa Spagnolo & Luin (2024), Vega (2018) and other work. This helped establish the physical motivation for our complementary feature blocks. |
| 16 December - variant differences | What is known about SARS-CoV-2 variant-specific attachment and the role of cell-surface glycans? | A documented Valency search returned Conca (2025), Kim (2023) and a 2024 preprint concerning variant-dependent membrane interactions. The preprint is an earlier version of the Conca study, not independent evidence. These records motivated consideration of attachment-factor interactions when interpreting Omicron-associated confinement. |
| 16 December - phenotype interpretation | Which dynamic surface-motion behaviours have been observed for coronaviruses and other viruses, and what physical or biological processes might be compatible with them? | Valency-assisted semantic search, supplemented by PubMed and publisher searches, identified literature on transient confinement, directed motion, renewed mobility, viral attachment and cell-surface organisation. This provided a vocabulary for interpreting the phenotype catalogue and a basis for biological hypotheses. |
| 16–17 December - follow-up analysis directions | Can transient trapping, state sequences and spatially recurring motion patterns be characterised more directly? | Literature retrieval on recurrence analysis, confinement and spatiotemporal membrane mapping suggested methodological precedents for interpreting restricted motion and exploring spatial heterogeneity. Our direct sequence analysis and spatial pilot used our own simpler analyses of the available data, not implementations of the retrieved methods. |

The linked publications below were checked against bibliographic records, abstracts or accessible publisher material on 17 December 2026. This verification is distinct from reconstructing the original Valency search history.

### 11.2 Case study A - Literature-informed fingerprint design

Our starting question was how to describe an entire trajectory rather than treating each elementary motion state or diffusion coefficient in isolation. The literature helped us identify complementary families of descriptors and distinguish established concepts from our own adaptations.

| Publication | Contribution to our thinking |
|---|---|
| [Pinholt et al. (2021), *Single-particle diffusional fingerprinting: A machine-learning framework for quantitative analysis of heterogeneous diffusion*, PNAS](https://doi.org/10.1073/pnas.2104624118) | Demonstrates the value of combining multiple per-trajectory features, including diffusion, shape and state-residence information. Our task differs: we use unsupervised phenotype discovery rather than supervised particle-identity classification. |
| [Wagner et al. (2017), *Classification and Segmentation of Nanoparticle Diffusion Trajectories in Cellular Micro Environments*, PLOS ONE](https://doi.org/10.1371/journal.pone.0170165) | Provides precedents for geometric and diffusional trajectory descriptors and heterogeneous motion classification. Our asymmetry and complexity descriptors were adapted and screened for our own data. |
| [Schirripa Spagnolo & Luin (2024), *Trajectory Analysis in Single-Particle Tracking: From Mean Squared Displacement to Machine Learning Approaches*](https://doi.org/10.3390/ijms25168660) | A broad methodological reference spanning classical diffusion measurements and more complex trajectory analysis. |
| [Vega et al. (2018), *Multistep Track Segmentation and Motion Classification for Transient Mobility Analysis*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5883548/) | Explains DC-MSS, the segmentation supplied by the organisers. It establishes the distinction between elementary motion segments and our whole-trajectory fingerprints. |
| [DeepSPT (2025), *Deep learning-assisted analysis of single-particle tracking for automated correlation between diffusion and function*](https://doi.org/10.1038/s41592-025-02665-8) | Additional context for temporal trajectory representations and future sequence-aware methods; we did not implement or benchmark DeepSPT. |

**Our methodological contribution:** the literature provided precedents and physical interpretations, but we designed and evaluated our own F1 (position-based physics), F2 (state composition), F3 (temporal evolution) and T (detailed multi-state dynamics) representations. We screened 274 initial candidates, documented 344 catalogue entries, selected 18 primary concepts and investigated a 33-concept extended representation in the pilot. The final descriptor selection was based on our data, redundancy and reliability analyses, not on recommendations from a search tool alone.

### 11.3 Case study B - Interpreting discovered motion phenotypes

Following unsupervised clustering, we needed to determine whether the resulting families corresponded to physically recognisable motion behaviours. The literature informed a vocabulary of 16 reference behaviours, including transient confinement, repeated trapping and renewed mobility, persistent immobilisation and multiphase motion.

| Publication | Relevance to our analysis |
|---|---|
| [Ewers et al. (2005), *Single-particle tracking of murine polyoma virus-like particles on live cells and artificial membranes*](https://pubmed.ncbi.nlm.nih.gov/16219700/) | Distinguishes free diffusion, local confinement and drifting confinement; illustrates why confined motion should not be treated as a single homogeneous category. |
| [Schelhaas et al. (2008), *Human papillomavirus type 16 entry: retrograde cell surface transport along actin-rich protrusions*](https://pubmed.ncbi.nlm.nih.gov/18773072/) | Reports several motion regimes, including random motion interrupted by confinement and directed motion. Provides context for temporally heterogeneous trajectories. |
| [Helmuth et al. (2007), *A novel supervised trajectory segmentation algorithm identifies distinct types of human adenovirus motion in host cells*](https://pubmed.ncbi.nlm.nih.gov/17532228/) | A precedent for distinguishing motion regimes within a single viral trajectory. |
| [Christie et al. (2022), *Single-virus tracking reveals variant SARS-CoV-2 spike proteins induce ACE2-independent membrane interactions*](https://pubmed.ncbi.nlm.nih.gov/36490345/) | Supports the general relevance of variant-dependent surface interactions. The study is not a direct replication of our Wuhan–Omicron comparison. |
| [Lin et al. (2026), *High-speed 3D single-virus tracking reveals actin-aided viral trafficking of SARS-CoV-2 on the plasma membrane*](https://doi.org/10.64898/2026.04.03.716319) | Recent preprint describing heterogeneous motion near the membrane; useful context for future studies, not validation of directed motion in our 2D data. |

The reference vocabulary was **an interpretation aid, not ground truth**. Clustering was performed without virus identities or biological phenotype labels. Families were not forced into the reference categories, and six of the original 34 families had no reference match and were retained at the catalogue stage. A lack of match does not establish novelty. Nor does a motion-pattern match establish the same molecular mechanism in different experimental systems.

### 11.4 Case study C - From quantitative discoveries to biological hypotheses

The most valuable part of the literature workflow was connecting our numerical observations with plausible biological questions while avoiding unjustified mechanistic claims.

| Our observation | Literature context | Hypothesis motivated by the combination |
|---|---|---|
| Wuhan recovers mobility after restricted starts more frequently than NL63 across three populations. Omicron shows a similar tendency in the directly comparable population. | [Milewska et al. (2014)](https://doi.org/10.1128/JVI.02078-14) describe NL63 attachment to heparan sulfate proteoglycans (HSPGs); [Naskalska et al. (2019)](https://doi.org/10.1128/JVI.00355-19) implicate the NL63 membrane protein in adhesion. [Abidine et al. (2022)](https://pubmed.ncbi.nlm.nih.gov/36016458/) show that different surface glycans influence HSV-1 lateral mobility. | Differences in particle–surface interactions and local environments could contribute to the observed differences in motion reversibility. HSV-1 is an analogy, not evidence for the same mechanism in coronaviruses. |
| Wuhan exhibits both reversible restriction and a prolonged-observed immobile subset, while NL63 is enriched in shorter-observed low-mobility phenotypes. | Literature on heterogeneous motion regimes and transient confinement (Ewers; Schelhaas; Helmuth). | Observed immobility may reflect heterogeneous physical regimes rather than one uniform interaction state. Observation duration, tracking and movie censoring are alternative explanations. |
| Omicron shows candidate enrichment in short-observed confined motion (PF25), although the contrast weakens after controlling the acquisition window. | [Conca et al. (2025)](https://doi.org/10.1021/acs.analchem.4c04283) identify variant-dependent interactions in spike-decorated liposome and membrane models, including higher heparan-sulfate affinity for BA.1. [Kim et al. (2023)](https://doi.org/10.1016/j.xcrp.2023.101346) investigate variant-dependent glycocalyx interactions. These are the two distinct publications identified in the documented Valency variant-search discussion. | Variant-dependent attachment interactions are a plausible context for differences in lateral motion. The published model systems and our trajectory measurements are different: affinity is not a measurement of confinement, and our data do not establish a causal relationship. |
| Active NL63 shows different temporal phenotype compositions across the matched-S20 Calu-3 and LLC-MK2 populations (PF10, PF30 and PF33). | [Milewska et al. (2018)](https://doi.org/10.1128/JVI.01933-17) study NL63 entry in LLC-MK2 and airway tissue; [Castillo et al. (2022)](https://doi.org/10.1128/spectrum.01639-22) compare susceptibility and ACE2 expression across LLC-MK2 and respiratory culture models. | Cellular surface organisation may contribute to context-dependent motion phenotypes. Neither paper measures the specific Calu-3-versus-LLC-MK2 surface differences in our experiments; cell line remains confounded with session in our data. |
| Active and inactive NL63 differ in selected low-mobility phenotypes. | NL63 attachment literature provides general biological context, but no verified reference establishes the effect of the unknown inactivation treatment used in this dataset. | Preparation-related differences in particle properties are possible; infectivity and the physical consequences of inactivation cannot be separated here. |

**What literature cannot establish:** the dataset does not measure glycan composition, receptor distribution, molecular binding events, internalisation or infectivity. These references make our hypotheses scientifically motivated, not experimentally demonstrated. In particular, we do not infer molecular binding strength from a diffusion state, or attachment lifetime from the duration of a visible track.

### 11.5 Case study D - Follow-up analyses and negative results

Valency-assisted research also helped identify methodological precedents for investigating local trapping and spatial heterogeneity:

- [Detecting Transient Trapping from a Single Trajectory: A Structural Approach (2021)](https://pubmed.ncbi.nlm.nih.gov/34441183/) uses recurrence-based descriptors to characterise changes in trajectory dynamics.
- [Sergé et al. (2008), *Dynamic multiple-target tracing to probe spatiotemporal cartography of cell membranes*](https://doi.org/10.1038/nmeth.1233) describes mapping molecular motion across cell membranes.
- [Precise Detection and Visualization of Nanoscale Temporal Confinement in Single-Molecule Tracking Analysis (2022)](https://pubmed.ncbi.nlm.nih.gov/35877853/) discusses the dependence of confinement detection on experimental and analysis parameters.
- [Analysis of molecular diffusion by first-passage time variance identifies the size of confinement zones (2011)](https://pubmed.ncbi.nlm.nih.gov/21402028/) provides a precedent for using spatial and temporal trajectory structure beyond a mean diffusion coefficient.

These papers provided directions for interpretation and future work. We did not reproduce their algorithms. Our own sequence analysis used ordered DC-MSS runs and explicit motif definitions; our spatial pilot used existing trajectory-level positions. The sequence analysis revealed informative differences in mobility recovery, whereas the spatial pilot did **not** establish reproducible interaction hotspots. This distinction is important: a literature-supported idea is not a reason to retain an unsupported experimental conclusion.

### 11.6 What Valency enabled within the hackathon

The main value of Valency was its integration into an iterative scientific workflow rather than its use as a final citation generator. It helped us move between quantitative trajectory analysis, established physical concepts and relevant biology, including studies of viruses outside our own dataset. This was particularly useful under the hackathon's time constraints and given our limited specialised virology expertise.

**The workflow was: literature-informed descriptors → unsupervised phenotype discovery → targeted literature questions → biological hypotheses → direct checks against our trajectories.** The computations, descriptor screening, statistical comparisons and final evidence assessment remained our own analytical work. The literature search did not validate our results independently, and it was not a systematic review. We cannot quantify the time saved or claim exhaustive coverage or novelty.

We acknowledge Valency as the academic literature-search platform used through ChatGPT during the project. The primary scientific publications are cited individually above; any formal platform citation requested by the hackathon organisers should be added if available.

---

## 12. Correspondence with the original task

| Objective of the task | Approach | Achieved | Partially achieved | Remaining |
|---|---|---|---|---|
| Build a trajectory **fingerprinting module** | Three complementary fingerprints F1/F2/F3 + detailed temporal T; 344-row documented catalogue; 18 primary descriptors; verified extraction for all 77,184 trajectories | Descriptor definitions, reliability evidence for position-based descriptors, scalable extraction | State-based and temporal descriptors lack perturbation testing | DC-MSS-aware robustness; extended/sequence-aware descriptors |
| **No ground truth**: discover structure without labels | Unsupervised clustering with virus/condition never an input; 660 models; candidate selection without a "best model" | 34 families (31 valid) with profiles, labels and reference-behaviour matches | Recurrence across non-independent models | Held-out transfer (S24 → S20 not done); independent replication |
| Interpret motion **phenotypes** | Physical, state-occupancy and temporal profiles; real trajectory gallery; literature-informed vocabulary | Interpretable families; honest non-matches | Mechanism not accessible from trajectories | Experiments with perturbations (§13 B) |
| Associate with **virus / variant / cell environment** | Equal-well prevalence, conditional vs unconditional, duration standardisation, sensitivity filters | Wuhan vs NL63 release; immobility regimes; active vs inactive NL63 (modest); PF30/PF33 | Cell-line effects confounded with session; variant effects unreplicated | Designed replicates (same-session, matched settings) |
| **Replicates and robustness** (organizer sanity checks) | Wells as replicate; day, acquisition, duration, density, selection and state-definition analyses | Quantified within/between-well/day variation; rejected several initial associations | Wuhan day-1/day-2 difference unexplained | Missing metadata (§13 A) |
| **Temporal interpretation** | Direct sequence/episode analysis + integration | Recovery, reversibility, censoring-aware exit hazards, integration with families | Time-dependence is exploratory; spatial pilot negative | Same-field time-course; sequence-aware fingerprints (§14) |

**Why this combination is the proposed solution.** One fingerprint or one clustering model cannot be validated without ground truth, and the pilot showed that a mathematically optimal partition mostly rediscovers the DC-MSS state set. Three complementary fingerprints (position-only physical, state composition, temporal order) expose different aspects; many models and strategies expose the *recurrent* phenotypes rather than one arbitrary partition; and the direct temporal analysis confirms or refutes what the phenotypes suggest without any clustering. Disagreements between layers (e.g. PF07's membership vs whole-track immobility; step-level recovery under original DC-MSS) were treated as information about the definitions, not hidden.

---

## 13. Limitations and how to resolve them

**A. Information missing from the organizer material** (to ask the data owners)
* NL63 inactivation method and particle preparation, labelling and concentration → needed for Finding 3 and hypothesis H3; explains whether "inactive" particles are aggregated or altered.
* Timing of the t0 / 30 min / 60 min windows relative to virus addition → needed for Finding 7.
* Why day 1 and day 2 differ (camera ROI/field of view change, background subtraction on 11 dim movies, linking parameters for the fragmented day-1 well 2, reclassification threshold) → needed for the Wuhan day effect (§7.2).
* Imaging and tracking metadata (detector/linker parameters, DC-MSS parameters and gap handling, microscope settings, raw images, cell masks) → needed for density-dependent linking vs biology (Findings 2 and 4) and to exclude non-cell-associated particles.
* The value of the confined → immobile reclassification threshold (and the 4 unmatched segments in one Calu-3 movie).

**B. Requires new experiments** (cannot be fixed computationally)
* Same-session experiments on both cell lines and both viruses with matched acquisition settings (Findings 5, 6); several independent days per condition (replication at the level of the day).
* Heparan-sulfate/chondroitin-sulfate removal, ACE2 blocking and actin perturbation (hypotheses H1, H4); alternative inactivation methods plus per-particle intensity/size (Finding 3).
* Time-course imaging of *fixed* fields of view (Finding 7); longer movies and cell masks to separate cell-associated from non-associated immobile particles (Finding 2).

**C. Computational follow-ups with existing data** (not run: no new calculations were allowed during packaging)
* Density-matched / randomly thinned re-linking comparison (technical vs biological explanation of the duration-density association, Findings 2 and 4).
* Frozen S24 → S20 model projection (blocked by unrecoverable pickled model objects; Omicron/PF25 and PF13 remain "structurally unavailable").
* DC-MSS re-run on perturbed trajectories to test state-based descriptor robustness; the sensitivity grid of the cleaning thresholds (defined in `vtclean/config.py`, not executed).
* Re-check whether earlier phenotype-discovery modules shared the HDBSCAN noise-string bug; re-choose the PF21 representative.

**D. Fundamental limits**
* Trajectories are positions; **no molecular event is observed.** Observation duration is not interaction lifetime; "landing" is the first detection, not confirmed attachment.
* Two experimental days per Calu-3 condition and 2–3 wells per condition cannot establish causation; many candidates were screened and recurrence across non-independent models is not validation.
* Cell line, session and acquisition setting are inseparable in the available design.

---

## 14. Future methodological perspectives

Three directions follow from what this project found. None is implemented or validated here.

### 14.1 Improved physical and sequential fingerprints

**Sequence-aware fingerprints** - a *hypothesis, not implemented and not validated here*, but **motivated by our own findings** rather than added speculatively: the strongest result (release after a restricted start, Finding 1) is a statement about the *order* of states, yet it is recovered by the clustered fingerprints only where F2/F3/T encode it almost by construction; rare three-step progressions (F→C→I) and movie-boundary censoring are captured by no family; the immobile-episode exit hazard falls with dwell time, which a composition or first/last-state descriptor cannot express; and the interrupted-immobilisation signal depends on the confined/immobile reclassification. The integration (§9) showed that F2/F3/T encode composition and boundary states explicitly but not the ordered *sequence* of runs, that rare three-step progressions and movie-boundary censoring are missed, and that F1 captures reversible sequences only indirectly. A future fingerprint could encode run sequences directly (e.g. a transition-matrix/Markov summary per trajectory, run-length distributions, censoring-aware dwell-time statistics and a duration-aware representation), possibly combined with the *extended* F1 step-shape descriptors (§4.5), and could be evaluated *with the same duration-standardised, equal-well, DC-MSS-sensitivity framework* used here. Candidate descriptors listed in the catalogue report as missing (per-segment confinement radius and centre displacement, heading/turning angles, stop-and-go duty cycle, principal-axis stability) would extend it to geometric behaviours that the current set cannot call (tight confinement, hop-like motion, anisotropic linear diffusion, stop-and-go directed motion, drifting confinement).

### 14.2 Improved unsupervised phenotype discovery and validation
* Held-out and cross-setting validation: frozen S24 → S20 projection (blocked here by unrecoverable model objects) and, ideally, models fitted on one day or cell line and evaluated on another.
* Candidate stability under descriptor perturbation and DC-MSS re-runs (not performed), so that recurrence across models is complemented by genuinely independent evidence.
* Phenotype-family construction that does not allow noise labels as representatives (the fixed HDBSCAN `-1` issue), with duration-aware and density-aware reference populations so that families such as PF07 are not interpreted without their observation window.
* Replicate-level inference as a first-class output (wells and days as units), instead of post-hoc prevalence tables.

### 14.3 Integration with independently measured cellular and particle properties
* Per-particle intensity/size to separate single virions from aggregates (relevant to the unexplained inactive-NL63 differences) and cell masks to separate cell-associated from non-associated particles.
* Same-field time-course imaging and perturbations (heparan-/chondroitin-sulfate removal, ACE2 blocking, actin perturbation) so that phenotype prevalences can be tested against measured cell-surface properties rather than only against cell line.
* Matched same-session designs across cell lines and viruses, with more independent days per condition, so that cell environment, variant and session are no longer confounded.

---

## 15. Reproducibility and repository navigation

> Do **not** read this as "the full pipeline has been independently reproduced": it has **not** been re-executed from this repository (see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)). All code that produced the reported results is included, but the data to run it are not redistributable.

### 15.1 Structure
```
README.md                    this file
environment.yml / requirements.txt   versions installed on the analysis machine
.gitignore
docs/                        STAGES.md (stage → scripts → inputs → outputs → status), REPRODUCIBILITY.md,
                             DATA_AVAILABILITY.md, SCIENTIFIC_CONSISTENCY_REVIEW.md
code/cleaning/               data loading, QC and cleaning package (vtclean) + driver
code/fingerprint/            vfp, vfpfull, dayfx, phen, catalog, final (packages); run/ (stage scripts); tools/; notebooks/
code/original_notebooks/     the one surviving original analysis notebook (down-sampling)
results/<analysis>/          reports/, figures/, tables/ (lightweight, aggregated), logs/ - mirrors the original output folders
tools/set_project_root.py    rewrites the placeholder C:\PROJECT_ROOT to your own path
presentation/                placeholder for the forthcoming visualisation app / video
```

### 15.2 Environment and input data
Python 3.11.5; numpy 1.26.4, pandas 2.1.4, scipy 1.12.0, scikit-learn 1.2.2, matplotlib 3.8.4, pyarrow 14.0.2, joblib 1.2.0, hdbscan 0.8.38.post2, psutil 5.9.0 (`environment.yml`). Input: the organizer dataset `SARS2_surface_dynamics_hackathon/` **(not included; request it from the data owners)**. Machine-specific paths are the placeholder `C:\PROJECT_ROOT` (see `tools/set_project_root.py`).

### 15.3 Scripts by stage (details in [`docs/STAGES.md`](docs/STAGES.md))
| Stage | Script(s) | Main outputs in `results/` | Status |
|---|---|---|---|
| 0 Cleaning/QC | `cleaning/run_cleaning.py` | `reports/`, `qc/`, `config/` | final |
| 1 Descriptor prototypes, screening, reliability, down-sampling | `fingerprint/notebook_code/*`, `original_notebooks/*` | `feature_screen_*`, `feature_corrections_reliability_v1`, `feature_temporal_downsampling_v1` | final (provenance) |
| 2 Pilot clustering grid | `run/s1…s15` | `feature_clustering_v1` | supporting / partly superseded |
| 3 Full extraction | `run/f1a, f1b, f1c` | `feature_clustering_full_primary_v1` | final |
| 4 Global & multi-state clustering | `run/f2…f7b` | idem | final (FULL family) |
| 5 Day effect, acquisition inventory | `run/d1…d11` | `day_effect_investigation_wuhan_v1`, `homogeneous_acquisition_inventory_v1` | supporting |
| 6 S24 branch, phenotype discovery, family comparison | `run/s0_population`, `f*` with `VFP_OUT`, `p1`, `p2` | `feature_clustering_S24_primary_v1`, `model_family_comparison_v1` | final (S24 family) |
| 7 Catalogue | `run/c1…c4` | `automatic_motion_phenotype_discovery_v1` | final |
| 8 Targeted validation | `run/v1…v6` | `final_targeted_validation_v1` | final |
| 9 Sequence analysis | `run/w1…w3` | `final_interaction_patterns_v1` | final |
| 10 Integration | `run/x1`, `x2` | `final_fingerprint_sequence_integration_v1` | final |

**Superseded / exploratory:** `s6` (replaced by `s6b`), `s8` (replaced by `s8b`), the first redundancy rule (`s9` → `s10`), the pilot partitions as a whole. **Unsuccessful approaches kept on purpose:** selection by silhouette alone; "frame interval explains the day effect"; spatial hotspot pilot.

### 15.4 Not redistributable / not included
Organizer data, metadata and code; trajectory-, segment- and spot-level derived data; per-model clustering outputs; movie- and track-level result tables; internal working notes. See [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md). **No licence has been chosen**; citation details are placeholders.

### 15.5 Acknowledgement
Data: Dario Conca and the Marta Bally lab, Umeå University (as named in the organizer documentation). The data owners have not reviewed this repository or its conclusions.

---

## 16. Global impact and future applications

Where this could lead, grounded in what the descriptors measure. The descriptors summarise **how a particle moves on a cell surface and how its motion states are ordered in time**. They do not measure binding, entry or infectivity (see the status note at the top of this file). Every direction below is therefore a proposal that needs new data.

**Labels used in this section.** **near-term** = the existing data point to a specific, feasible test; **plausible** = the method supports it, other data are needed; **speculative** = worth naming, not a claim. These are separate from the [R]/[S]/[H] labels, which grade findings.

**Provenance.** Literature below was searched on 17 December 2026 with Valency's semantic search (run from a Claude Code session, separate from the ChatGPT-based searches in [§11](#11-contribution-of-valency)). Abstracts were read; full texts were not. Otterstrom et al. (2015) was read at title level only. This is not a systematic review. Papers already cited in §11 (Conca, Milewska, Naskalska, Lin, DeepSPT) are not repeated as new evidence.

### 16.1 Directions at a glance

| # | Direction | Label | What it builds on in this project | Literature anchor | What is missing |
|---|---|---|---|---|---|
| 1 | **Antiviral screening** - a compound that changes attachment dynamics shifts the fingerprint within minutes, before an infection assay | plausible | The recovery-of-mobility measure (Finding 1) and the F1/F2/F3 fingerprints | [Zhu et al. 2025](https://pubmed.ncbi.nlm.nih.gov/39692754/): quantum-dot single-virus tracking plus machine learning predicted drug efficacy within 90 min. Attachment blockers usable as positive controls: [Clausen 2020](https://pubmed.ncbi.nlm.nih.gov/32699853/), [Tandon 2021](https://pubmed.ncbi.nlm.nih.gov/33173010/), [Zhang 2020](https://pubmed.ncbi.nlm.nih.gov/33298900/) | No drug or blocker condition in the data; the fingerprint has not been tested as an assay |
| 2 | **Attachment-factor biology** - heparan sulfate (HS) and related factors as entry-inhibitor targets | near-term, as a designed experiment | Findings 1, 2 and 6 and the HS hypotheses in §10 | NL63 uses HS proteoglycans ([Milewska 2014](https://pubmed.ncbi.nlm.nih.gov/25187545/)); SARS-CoV-2 uses HS with ACE2 ([Clausen 2020](https://pubmed.ncbi.nlm.nih.gov/32699853/)). Counterpoint: Omicron binds HS more strongly yet is *more mobile* on an HS matrix ([Froese 2024](https://pubmed.ncbi.nlm.nih.gov/39741163/)), so the sign of the effect is not obvious | HS removal or ACE2 blocking on the same setup (already listed in §14.3); the data cannot show that HS causes the Wuhan–NL63 difference |
| 3 | **Tropism** - compare fingerprints across cell types to predict which tissues a variant engages | plausible, not near-term | Finding 5 (cell environment) | [Conca 2025](https://pubmed.ncbi.nlm.nih.gov/39976108/) suggest, as a hypothesis, that Omicron's HS use may shape upper-airway tropism | Cell line is confounded with session here; Omicron was not run on LLC-MK2. Needs every virus on every cell line in one session, several wells each |
| 4 | **Viral vector engineering** - AAV, lentiviral and oncolytic vectors are engineered for tropism; attachment dynamics are a design parameter | plausible | The idea of a label-free, cell-based readout of attachment dynamics | AAV9 glycan-binding avidity set liver versus systemic spread in mice ([Shen 2012](https://pubmed.ncbi.nlm.nih.gov/22787229/)); AAV2 heparin binding can be removed and a new tropism introduced ([Shi 2006](https://pubmed.ncbi.nlm.nih.gov/16544984/)); reviews: [Buchholz 2016](https://pubmed.ncbi.nlm.nih.gov/26497425/), [He 2024](https://pubmed.ncbi.nlm.nih.gov/39456875/) | The viruses here are not vectors, and coronaviruses are not vector platforms. It is not shown that the fingerprint predicts transduction |
| 5 | **Vaccines, serum or antibody readout** - does vaccinated serum change the virus fingerprint? | plausible | Same imaging and fingerprints, plus serum/antibody conditions | Single-particle neutralisation work relates antibody stoichiometry to influenza fusion kinetics ([Otterstrom 2015](https://pubmed.ncbi.nlm.nih.gov/25404330/)); drug-efficacy precedent as in row 1 | No serum or antibody condition; this is an assay idea, not a measure of immune response |
| 6 | **Vaccines, immune-cell fingerprint** - apply the same state-sequence logic to immune-cell tracks | plausible | The state-sequence idea (§8, §14.1) | T cells that stop and keep long contacts with dendritic cells are being primed, motile ones with brief contacts are tolerised ([Hugues 2004](https://pubmed.ncbi.nlm.nih.gov/15516925/)); T-cell track patterns separated antigen-specific from non-specific cells at 72% accuracy ([Kelemen 2014](https://pubmed.ncbi.nlm.nih.gov/24878724/)); adjuvants change dendritic-cell motility ([Sen 2010](https://pubmed.ncbi.nlm.nih.gov/20404167/)); behaviours and their *sequences* were clustered for NK cells ([cellPLATO, Shannon 2024](https://pubmed.ncbi.nlm.nih.gov/38738282/)) | No immune-cell data. Scale differs (virus: tens of ms over seconds; cells: seconds over hours), so descriptors and the DC-MSS-based states would have to be rebuilt and re-validated |
| 7 | **Virus and immune cell in one dish** | speculative | - | Related tracking exists for macrophage–virus interaction ([Lê-Bury 2017](https://pubmed.ncbi.nlm.nih.gov/27684087/)); no study matching this proposal was found | Two-colour tracking, new protocol, biosafety review |

Rows 5 and 6 can be read side by side (does a candidate block attachment; does it trigger an immunity-type motion pattern), but no paper doing exactly this was found.

### 16.2 What is and is not new
Tracking single viruses on cells, and turning trajectories into per-particle fingerprints for drug testing, are established ([Zhu 2025](https://pubmed.ncbi.nlm.nih.gov/39692754/); fingerprinting in general: Pinholt 2021, cited in §11). The same applies to unsupervised grouping of cell tracks and of their behaviour sequences ([cellPLATO](https://pubmed.ncbi.nlm.nih.gov/38738282/)). The contribution of this project is narrower: **label-free recurrent phenotypes plus direct state-sequence analysis, with replicate wells as the unit and duration standardisation, applied to four viral conditions and two cell lines.**

### 16.3 What these data do not support
- Any effect of a vaccine, antibody or drug; any prediction of tropism or infectivity.
- A molecular mechanism, including a role for heparan sulfate (§11.4 already sets this limit).
- That a trajectory fingerprint can replace titres, infection assays or protection data.

### 16.4 Cheapest next steps
1. More independent wells per condition, matched in one session (§13, §14.3). This decides how much any current finding, and any application above, can carry.
2. One positive-control experiment on the existing setup: heparin or HS removal, with the recovery-of-mobility readout (tests rows 1 and 2 with data of the kind already analysed).
3. A pilot on existing immune-cell tracks to see whether the fingerprint logic runs at cell scale before any new imaging (whether a suitable open dataset exists was not checked).

### 16.5 References (new in this section; all retrieved through Valency, 17 December 2026)
Clausen 2020 [PMID 32699853](https://pubmed.ncbi.nlm.nih.gov/32699853/) · Zhang 2020 [PMID 33298900](https://pubmed.ncbi.nlm.nih.gov/33298900/) · Tandon 2021 [PMID 33173010](https://pubmed.ncbi.nlm.nih.gov/33173010/) · Zhu 2025 [PMID 39692754](https://pubmed.ncbi.nlm.nih.gov/39692754/) · Froese 2024 [PMID 39741163](https://pubmed.ncbi.nlm.nih.gov/39741163/) · Shen 2012 [PMID 22787229](https://pubmed.ncbi.nlm.nih.gov/22787229/) · Shi 2006 [PMID 16544984](https://pubmed.ncbi.nlm.nih.gov/16544984/) · Buchholz 2016 [PMID 26497425](https://pubmed.ncbi.nlm.nih.gov/26497425/) · He 2024 [PMID 39456875](https://pubmed.ncbi.nlm.nih.gov/39456875/) · Otterstrom 2015 [PMID 25404330](https://pubmed.ncbi.nlm.nih.gov/25404330/) · Hugues 2004 [PMID 15516925](https://pubmed.ncbi.nlm.nih.gov/15516925/) · Kelemen 2014 [PMID 24878724](https://pubmed.ncbi.nlm.nih.gov/24878724/) · Sen 2010 [PMID 20404167](https://pubmed.ncbi.nlm.nih.gov/20404167/) · Shannon 2024 [PMID 38738282](https://pubmed.ncbi.nlm.nih.gov/38738282/) · Lê-Bury 2017 [PMID 27684087](https://pubmed.ncbi.nlm.nih.gov/27684087/) · Conca 2025 [PMID 39976108](https://pubmed.ncbi.nlm.nih.gov/39976108/) (already cited in §11.4)
