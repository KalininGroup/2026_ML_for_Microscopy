# Addendum: within-D1 acquisition contrast and the dataset-wide acquisition survey

Companion to `day_effect_investigation_report.md`. Tasks 7 and 8 of the day-effect investigation.

**Scope.** Task 7 compares the two acquisition settings *inside* `Calu3_D1_W1` and `Calu3_D1_W2`, where both settings were used on the same day, in the same well, with the same cells and the same virus. Task 8 surveys the acquisition settings of all 275 movies across all 23 wells.

**Restrictions honoured.** No large-ROI movie was excluded, no batch correction was applied, no clustering model was refitted, no primary feature definition was changed, and no existing result was modified. The saved `F2__kmeans__k4` and `F3__gmm__k3` assignments were read from disk only.

**The two settings are treated throughout as one factor, never as two:**

- **Setting L** — ROI 196.47 µm per side, 33.10 ms frame interval, 1809 frames
- **Setting S** — ROI 141.70 µm per side, 23.89 ms frame interval, 2508 frames

---

## 1. Headline: my earlier interpretation was wrong, and this contrast shows why

In the main report I proposed that the longer frame interval on D1 was the most likely explanation of the state-composition difference — that coarser sampling pushes DC-MSS towards `free` and raises apparent diffusion. **The within-D1 contrast refutes this directly.**

Within D1, setting L (the long interval) produces **less** free motion, not more:

| quantity | D1 setting L | D1 setting S | setting effect (L − S) | observed day effect (D1 − D2) | same direction? |
|---|---|---|---|---|---|
| `time_frac_free` | 0.628 | 0.735 | **−0.107** | **+0.161** | **no** |
| `time_frac_immobile` | 0.179 | 0.099 | +0.080 | −0.112 | no |
| `D_effective_100ms` | — | — | **+0.002** | **+0.244** | yes, but ~1% of the size |
| `alpha_nonnegative` | — | — | −0.102 | +0.108 | no |
| `global_mss_slope_median` | — | — | −0.043 | +0.073 | no |
| `is_multistate` | — | — | −0.029 | −0.118 | yes, ~24% of the size |
| `n_transitions` | — | — | −0.014 | −0.263 | yes, ~5% of the size |
| `n_spots` | — | — | −19.6 | −158.1 | yes, ~12% of the size |

(movie-equal-weighted means; trajectory-weighted values in `tables/t7_signed_effects.csv` agree in every sign)

The acquisition setting moves the mobility and state-composition measures in the **opposite** direction to the day, or by a negligible amount. `D_effective_100ms` is the clearest case: the setting changes it by +0.002 while the day changes it by +0.244, a factor of about 120.

**The acquisition setting is therefore not the explanation of the physical D1–D2 difference.** I withdraw that hypothesis.

---

## 2. What the within-D1 design can and cannot control

| well | setting L | setting S | window controlled? | confounded with |
|---|---|---|---|---|
| `Calu3_D1_W2` | 5 movies, t0, m01–m05 | 5 movies, t0, m06–m10 | **yes**, all t0 | **imaging order** (L first, S second) |
| `Calu3_D1_W1` | 6 movies, t0, m05–m10 | 4 movies, 30min, m01–m04 | no | **acquisition window** (t0 vs 30min) |

The two wells are confounded in **different** ways, and also in opposite ways for background subtraction: in `D1_W2` four of the five setting-S movies are background-subtracted and none of the L movies are; in `D1_W1` three of the six L movies are and none of the S movies are.

This is what makes the contrast usable. An effect that appears in **both** wells cannot easily be explained by imaging order (which would only apply in W2), by acquisition window (only W1), or by background subtraction (which runs in opposite directions). Agreement across the two wells is the evidence; a result in one well alone is not.

---

## 3. The acquisition setting strongly affects tracking mechanics

Seventeen metrics agree in direction across both D1 wells with |Cliff's δ| > 0.1. Setting L consistently produces:

| metric | W1: L − S | W2: L − S | direction |
|---|---|---|---|
| tracks per 1000 detections | **+1.06** | **+2.69** | more track objects per detection |
| positions per track | −30.5 | −6.0 | shorter tracks |
| gap fraction | +0.015 | +0.023 | more missing frames |
| gap events | +0.5 | +1.0 | more interruptions |
| max consecutive missing | +0.5 | +1.0 | longer interruptions |
| **cleaning retention (%)** | **−4.5** | **−17.1** | more trajectories excluded |
| failing global-gap criterion (%) | +0.97 | +10.6 | — |
| failing local-gap criterion (%) | +6.1 | +16.9 | — |
| median step length (µm) | +0.011 | +0.054 | larger apparent displacement |
| detection quality | −0.45 | −0.89 | lower |
| median SNR | −0.070 | −0.058 | slightly lower |
| end-point distance from ROI edge (relative) | +0.17 | +0.69 | tracks end further from the edge |

**Fragmentation, not merely shorter observation.** A purely shorter observation history lowers positions-per-track while leaving tracks-per-detection unchanged. Here tracks-per-1000-detections *rises* in both wells (+1.06, +2.69) — the same detections are divided among **more** track objects. Combined with the higher gap fraction and more gap events, this is the signature of linking failing more often, not of particles simply being watched for less time.

The larger median step length at setting L (+0.011, +0.054 µm) is the expected direct consequence of the longer frame interval: a particle moves further between consecutive frames, which makes linking harder. This is a coherent mechanical chain — longer interval → larger inter-frame displacement → more link failures → more, shorter, gappier tracks → heavier exclusion by our gap criteria.

**The TrackMate linking distance, gap-closing distance and maximum frame gap are not present in this export** (verified in Task 1), so whether the linking parameters were themselves adjusted between settings cannot be checked. Everything above is measured from the linked output.

---

## 4. Effect on physical and temporal behaviour: small, and not day-like

### Original DC-MSS populations (before our cleaning)

| well | setting | n | multi-state % | immobile | confined | free | directed |
|---|---|---|---|---|---|---|---|
| D1_W1 | L | 2,246 | 20.5 | 0.128 | 0.154 | 0.703 | 0.012 |
| D1_W1 | S | 683 | 26.5 | 0.162 | 0.132 | 0.687 | 0.018 |
| D1_W2 | L | 3,442 | 10.8 | 0.247 | 0.167 | 0.551 | 0.021 |
| D1_W2 | S | 2,050 | 14.0 | 0.101 | 0.141 | 0.724 | 0.033 |
| D2_W1 | S | 5,927 | 28.6 | 0.240 | 0.204 | 0.523 | 0.013 |
| D2_W2 | S | 3,135 | 31.4 | 0.290 | 0.213 | 0.482 | 0.012 |

The occupancies move in **opposite directions** in the two wells (immobile: L lower in W1, L much higher in W2), which is what one expects if the setting has no systematic effect on composition and the differences are movie-level noise.

### Multi-state prevalence — the fragmentation hypothesis, partly supported

Setting L shows lower multi-state prevalence in both wells, and matching the observation length shrinks but does not remove the gap:

| well | setting | all | at matched `n_spots` |
|---|---|---|---|
| D1_W1 | L | 20.7% | 24.4% |
| D1_W1 | S | 26.3% | 27.7% |
| D1_W2 | L | 11.8% | 9.4% |
| D1_W2 | S | 14.0% | 12.8% |

So fragmentation **does** depress multi-state prevalence, by roughly 2–6 percentage points. But the D1-versus-D2 gap is far larger: 11.8–20.7% on D1 against **29.2–31.4%** on D2, about 15 points. The acquisition setting accounts for at most a third of it, and only about 24% by the signed-effect measure.

### Existing cluster assignments

JS distance between the two settings' cluster prevalence, within a well:

| model | `Calu3_D1_W1` | `Calu3_D1_W2` |
|---|---|---|
| `F2__kmeans__k4` | 0.0624 | 0.1656 |
| `F3__gmm__k3` | 0.0516 | 0.0485 |

Both are at or below the typical within-well movie-to-movie distance (0.098 for F3, 0.226 for F2), i.e. changing the acquisition setting shifts the cluster composition no more than swapping one movie for another.

---

## 5. The acquisition effect measured against the day effect

Movie-level median Jensen–Shannon distance, by pair type:

| pair type | n pairs | DC-MSS | F2 k=4 | F3 k=3 |
|---|---|---|---|---|
| **A** within well, within setting | 177 | 0.2251 | 0.2261 | 0.0983 |
| **B** within well, between setting (D1 only) | 49 | **0.1443** | **0.1625** | **0.0980** |
| **C** between day, both at setting S | 216 | 0.2221 | 0.2200 | 0.1218 |
| D between day, mixed settings | 264 | 0.2233 | 0.2325 | 0.1740 |
| E within day, between well | 240 | 0.1906 | 0.1830 | 0.1088 |

Ratios:

| reference | B / A | C / A |
|---|---|---|
| DC-MSS dominant state | **0.641** | 0.986 |
| `F2__kmeans__k4` | **0.719** | 0.973 |
| `F3__gmm__k3` | **0.997** | 1.239 |

**B is below A for every reference.** Two movies of the same well recorded at *different* acquisition settings resemble each other **more** than two movies of the same well at the *same* setting. On composition, the acquisition setting contributes essentially nothing above movie-to-movie noise.

**C ≈ A for DC-MSS and F2 (0.97–0.99).** Once both days are restricted to the shared setting S, the between-day difference is indistinguishable from within-well variation — consistent with the matched comparisons in the main report.

**F3 is the exception: C/A = 1.24 while B/A = 1.00.** The temporal fingerprint carries a genuine between-day signal at matched acquisition settings that is *not* produced by the setting itself. Comparing D (mixed settings, 0.174) with C (matched, 0.122) shows the setting inflates the *apparent* F3 day effect by about 43% — it exaggerates a real difference rather than creating one.

---

## 6. Dataset-wide acquisition survey (all 23 wells, 275 movies)

The ROI is not recorded in the metadata, so it was measured from the detections. Grouping movies by nominal frame interval and taking the largest extent any of them reached identifies exactly **three** acquisition settings; the sub-0.2 ms spread within a group (19.88–20.01 ms, 23.83–23.89 ms) is frame-rate jitter of one setting, since every movie in a group shares the ROI and the frame count.

| ROI (µm/side) | Area (µm²) | Frame interval | Frames | Duration | Movies | Sessions |
|---|---|---|---|---|---|---|
| 128.920 | 16,620 | ≈20.0 ms | 2993 | 59.9 s | 153 | LLC_D1, Calu3_D2 |
| 141.696 | 20,078 | ≈23.9 ms | 2508 | 59.9 s | 110 | Calu3_D1, Calu3_D2 |
| 196.468 | 38,600 | 33.1 ms | 1809 | 59.9 s | 11 | Calu3_D1 only |
| 128.920 | 16,620 | 49.8 ms | 1198 | 59.7 s | 1 | LLC_D1 (50 ms exposure) |

Total movie duration is ≈60 s in every case — the settings trade imaged area against temporal resolution at fixed total time. 198 of 275 movies have detections reaching their identified ROI boundary; the rest are assigned by frame count, which is exact metadata.

### The confound is dataset-wide, not Wuhan-specific

Share of each condition's tracks by setting:

| condition | 128.9 / ~20 ms | 141.7 / ~23.9 ms | 196.5 / 33.1 ms |
|---|---|---|---|
| Calu-3 \| Wuhan | 0.0% | 67.5% | **32.5%** |
| Calu-3 \| Omicron BA.1 | 49.5% | 50.5% | 0.0% |
| Calu-3 \| NL63 active | 53.4% | 46.6% | 0.0% |
| Calu-3 \| NL63 inactive | 0.0% | **100.0%** | 0.0% |
| LLC \| Wuhan | 97.0% | 0.0% | 0.0% |
| LLC \| NL63 active | 99.2% | 0.0% | 0.0% |
| LLC \| NL63 inactive | 100.0% | 0.0% | 0.0% |

### How setting-matched is each Calu-3 D1 vs D2 comparison?

Overlap 1.0 means both days used the same settings in the same proportions; 0.0 means they share none.

| condition | D1 settings | D2 settings | overlap |
|---|---|---|---|
| **NL63 inactive** | 141.7 (100%) | 141.7 (100%) | **1.000** |
| Wuhan | 141.7 (32.5%), 196.5 (67.5%) | 141.7 (100%) | 0.325 |
| NL63 active | 141.7 (100%) | 128.9 (95.5%), 141.7 (4.5%) | 0.045 |
| **Omicron BA.1** | 141.7 (100%) | **128.9 (100%)** | **0.000** |

This is the most consequential finding of the survey. **The Omicron D1-versus-D2 comparison is a pure acquisition-setting comparison** — the two days share no setting at all. NL63-active is nearly as bad (0.045). Only **NL63-inactive** is a clean biological replicate comparison, with both days fully at 141.7 µm / ≈23.9 ms.

The Wuhan wells I investigated are in the middle at 0.325 — which, given the results of Section 5, is fortunate: the setting turned out not to drive the composition differences anyway.

### Cell-line comparisons

LLC is imaged almost entirely at 128.9 µm / ≈20 ms. Calu-3 uses that setting only in the D2 NL63-active and Omicron wells. So:

- **Calu-3 vs LLC for Wuhan** (the main cell-line contrast) is fully setting-mismatched: Calu-3 Wuhan uses 141.7 and 196.5, LLC uses 128.9.
- **Calu-3 vs LLC for NL63-active** can be made at a matched setting — `Calu3_D2_W5`/`W6` (128.9) against the LLC NL63-active wells (128.9). This is the only setting-matched cell-line contrast available, and it was not explored here.

### Wells that mix settings

Only `Calu3_D1_W1` and `Calu3_D1_W2` mix two different ROIs within one well (plus `Calu3_D2_W5`, which has 11 movies at 128.9 and 3 at 141.7). These are the only places in the dataset where an acquisition contrast can be made with the day, well, cells and virus held fixed — which is why this analysis was possible at all.

---

## 7. Confirmed, plausible, unresolved

### Confirmed

1. **The acquisition setting causes track fragmentation.** Tracks per 1000 detections rises in both D1 wells (+1.06, +2.69), with more gap events, higher gap fraction and larger inter-frame steps at setting L.
2. **It causes substantial cleaning loss**: retention −4.5 and −17.1 percentage points, driven by the global- and local-gap criteria.
3. **It does not explain the physical D1–D2 difference.** `D_effective_100ms` moves by +0.002 between settings versus +0.244 between days; `time_frac_free` moves in the *opposite* direction.
4. **On composition, the setting contributes nothing above movie noise**: B/A = 0.64–1.00 for all three references.
5. **At matched settings the DC-MSS and F2 day effect is indistinguishable from within-well variation** (C/A = 0.97–0.99).
6. **F3 carries a real day effect at matched settings** (C/A = 1.24), which the setting mismatch inflates by about 43%.
7. **Three acquisition settings exist dataset-wide**, each pairing one ROI with one frame rate at ≈60 s total duration.
8. **The Omicron D1-vs-D2 comparison shares no acquisition setting between the days** (overlap 0.000); NL63-active overlaps 0.045; only NL63-inactive is fully matched.

### Plausible but not established

- **Fragmentation is driven by inter-frame displacement.** The chain longer interval → larger step → link failure is coherent and every link is measured, but the linking parameters are not exported, so a parameter change cannot be excluded.
- **Fragmentation partly depresses multi-state prevalence.** Supported in direction in both wells and reduced by length matching, but it accounts for at most about a third of the D1–D2 gap.
- **The residual D1–D2 difference reflects something about the biological preparation** — virus batch, cell state, labelling. Nothing in the data identifies which, and none is recorded.

### Unresolved

- **ROI versus frame interval remains inseparable.** All three settings pair one ROI with one rate; no movie exists at a crossed combination.
- **What does drive the physical day difference.** Having eliminated the acquisition setting, the cause is now *less* clear than before this analysis, not more.
- **Whether imaging order matters.** In `D1_W2` the setting is perfectly aligned with order. The agreement with `D1_W1`, where order is not aligned that way, argues against an order explanation for the tracking effects, but does not exclude order as a contributor.
- **The F3 day effect at matched settings** is real but unexplained.

---

## 8. My interpretation

The within-D1 contrast separates two things that I had previously conflated.

**The acquisition setting is a tracking-quality factor, not a physics factor.** It changes how reliably particles are linked, how many trajectories survive cleaning, and how often a trajectory is long enough to show more than one motion state. It does not change what the particles are measured to be doing, once they are tracked. That is a clean, useful result and it is consistent across two wells confounded in different ways.

**My previous sampling hypothesis was wrong**, and I think it is worth being precise about why. I reasoned from a plausible mechanism — coarser sampling blurs confinement, so DC-MSS should call more motion `free` — without the comparison that could test it. The comparison existed in the data all along, and it shows the opposite sign. The mechanism may well be real in principle; it is simply not what distinguishes these two days.

**What this means for the project.** The news is mixed. For the main analysis, the DC-MSS and F2 between-session distances are, at matched settings, no larger than within-well variation — so the B ≈ 2×A pattern I flagged earlier is probably *not* mostly acquisition artefact for those representations. But F3's day sensitivity is real and survives matching, and the dataset-wide survey shows that **the Omicron D1/D2 comparison and most of the NL63-active one are not biological replicate comparisons at all** — they are acquisition comparisons wearing a replicate label. Any repeatability statement about those conditions needs that caveat attached.

The one condition where "D1 versus D2" means what it appears to mean is **NL63-inactive**.

---

## 9. Proposed follow-ups (not executed)

1. **Recompute the main analysis's D1/D2 repeatability per condition, annotated with the setting-overlap fraction** from `t8_d1_d2_setting_overlap.csv`. Cheap, metadata-only join; it would tell us immediately which repeatability numbers in the full report are interpretable.
2. **Use NL63-inactive as the reference replicate comparison** for any statement about day-to-day reproducibility, since it is the only fully setting-matched one.
3. **The setting-matched Calu-3 vs LLC NL63-active contrast** (`Calu3_D2_W5`/`W6` against the LLC NL63-active wells, both at 128.9 µm / ≈20 ms) — the only cell-line comparison in the dataset free of the acquisition confound.
4. **Ask the data owner** why the ROI changed mid-session in `Calu3_D1_W1` and `Calu3_D1_W2`, and whether TrackMate linking parameters were adjusted along with it.

---

## 10. Files

```
tables/  t7_within_d1_design.csv              movie-by-movie design of the contrast
         t7_within_d1_groups.csv              group composition and confounds
         t7_movie_level_all.csv               all movie-level metrics
         t7_tracking_by_setting.csv           tracking metrics, signed differences
         t7_setting_effect_agreement.csv      direction agreement across the two wells
         t7_original_states_by_setting.csv    DC-MSS before cleaning
         t7_descriptors_by_setting.csv        primary descriptors by setting
         t7_multistate_matched_length.csv     multi-state at matched observation length
         t7_cluster_prevalence_by_setting.csv saved F2/F3 assignments by setting
         t7_ABC_variability.csv               A / B / C / D / E pair distances
         t7_signed_effects.csv                signed effects, both weightings
         t8_movie_acquisition_all.csv         all 275 movies with recovered ROI
         t8_distinct_settings.csv             the acquisition settings that exist
         t8_setting_by_well_window.csv        per well and acquisition window
         t8_settings_per_well.csv             which wells mix settings
         t8_condition_x_setting.csv           condition x setting, movies
         t8_condition_x_setting_tracks.csv    condition x setting, tracks
         t8_condition_session_setting.csv     condition x session x setting
         t8_d1_d2_setting_overlap.csv         setting overlap of each D1/D2 comparison
         t8_setting_by_session.csv            per imaging session
figures/roi/  f7_* within-D1 contrast, f7_signed_effects.png, f7_ABC.png,
              f8_condition_x_setting*.png
logs/         task7_roi_contrast.txt, task8_acquisition_survey.txt
```

Code: `fingerprint/run/d7_roi_contrast.py`, `fingerprint/run/d8_acquisition_survey.py`.

The analysis stops here for review.
