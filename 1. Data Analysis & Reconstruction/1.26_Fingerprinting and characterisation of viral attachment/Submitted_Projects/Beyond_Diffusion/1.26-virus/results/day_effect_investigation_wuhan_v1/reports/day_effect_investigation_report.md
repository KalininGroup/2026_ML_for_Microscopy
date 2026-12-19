# Targeted investigation of the Calu-3 D1 versus D2 discrepancies

**Population:** Wuhan SARS-CoV-2 on Calu-3, the four wells with a recorded inoculum volume of 1 µL — `Calu3_D1_W1`, `Calu3_D1_W2`, `Calu3_D2_W1`, `Calu3_D2_W2`. 44 movies, 17,483 original trajectories, 15,181 retained after our cleaning.

**Status:** exploratory diagnosis. Two experimental days provide no replication at the level of the day, so nothing below establishes a cause. No existing result was modified, no clustering model was refitted, no batch correction was applied, and no movie or trajectory was removed from any project dataset.

**Outputs:** `cleaned_data/day_effect_investigation_wuhan_v1/` — `tables/` (26 CSV/parquet tables), `figures/` (acquisition, tracking, detection, spatial, motion, matched), `logs/` (one per task), `reports/day_effect_investigation_explorer.ipynb`.

---

## 1. Summary of what was found

The headline result is that **the largest D1–D2 differences are acquisition differences, not biological ones, and they were present before our pipeline touched the data.** Two camera settings differ between the days and are perfectly confounded with each other. A third difference — heavier track fragmentation in `Calu3_D1_W2` — explains most of the trajectory-count gap that prompted this investigation.

A second, equally important result cuts the other way: **once the comparison is made at the movie level, the day effect is barely larger than the ordinary movie-to-movie variation inside a single well.** The pooled trajectory-level differences look dramatic largely because a handful of movies contribute very unequal numbers of trajectories.

| Question | Answer |
|---|---|
| Is there a confirmed acquisition difference? | **Yes** — camera ROI and frame interval, perfectly coupled |
| Does it explain the 5,492 vs 3,135 track gap in W2? | **Largely yes**, via imaged area plus fragmentation — not via particle concentration |
| Do the dim movies indicate poorer image quality? | **No** — they are background-subtracted exports, on both days |
| Is the difference already in the organisers' DC-MSS output? | **Yes**, before any of our features |
| Does our cleaning amplify it? | **Modestly**, and specifically on the large-ROI movies |
| Does our fingerprinting amplify it? | **Only the temporal fingerprint (F3)** does so clearly |
| Does matching acquisition parameters remove it? | **Partially**; it falls below within-well spread only in subsets too small to be reliable |

---

## 2. Confirmed acquisition differences

### 2.1 Two camera ROIs, perfectly coupled with the frame interval

The camera ROI is not recorded in the metadata. It was recovered from the detections themselves: the maximum observed coordinates cluster exactly on two values.

| ROI (µm per side) | Imaged area (µm²) | Frame interval | Frames | Movie duration | Movies | Wells |
|---|---|---|---|---|---|---|
| 196.468 | 38,600 | 33.10 ms | 1809 | 59.88 s | 11 | D1_W1, D1_W2 only |
| 141.696 | 20,078 | 23.89 ms | 2508 | 59.92 s | 33 | all four wells |

Movies per ROI and well:

| well | 141.70 µm | 196.47 µm |
|---|---|---|
| Calu3_D1_W1 | 4 | 6 |
| Calu3_D1_W2 | 5 | 5 |
| Calu3_D2_W1 | 14 | 0 |
| Calu3_D2_W2 | 10 | 0 |

The larger ROI covers **1.92× the area** and is *always* recorded at the longer frame interval. This is the expected behaviour of a camera where a bigger readout region costs frame rate. The consequence for this investigation is unavoidable: **ROI size and temporal sampling cannot be separated in these data.** Every "frame interval" effect below is equally consistent with an imaged-area effect, and vice versa.

Total movie duration is essentially constant (59.88 vs 59.92 s) — the two settings trade spatial extent against temporal resolution at fixed total time.

**D2 used only one setting; D1 used both.** This alone makes "D1 versus D2" a comparison of mixed settings against a single setting.

### 2.2 What is identical

Exposure is 20 ms for all 44 movies. TrackMate version is v7.11.1 throughout. Detector radius is a constant 0.500 µm in every movie — this is an analysis setting and is **not** interpreted here as a physical virion size.

### 2.3 Timestamps are reconstructed, not measured

Across all 44 movies, `time_s` equals `frame × frame_interval_s` to a maximum absolute deviation of **6.4 × 10⁻¹⁴ s**, with every within-movie deviation identical. The implied interval matches the recorded one to a relative error of 2.4 × 10⁻¹⁴.

The exported timestamps therefore carry **no independent timing information**. They cannot be used to verify the recorded frame interval or to detect frames dropped at acquisition. Any acquisition-level timing irregularity would be invisible in this dataset.

### 2.4 What is not recoverable

The following were checked for and are **not** in the export. None of them is inferred anywhere in this report: detector type and threshold; linking maximum distance; gap-closing distance and maximum frame gap; TrackMate track filters; DC-MSS parameters; the numerical confined-to-immobile reclassification threshold; acquisition clock times; laser power, gain, binning, objective and pixel size; cell passage, confluence, labelling batch and virus titre; and the raw microscopy images.

The `trackmate_export_date` field spans 12–15 March for D1 and 21–22 March for D2, but this is a **processing** date, not an acquisition time, and is not used as evidence.

**An identical recorded inoculum volume of 1 µL does not establish an identical viral concentration.** Stock titre, dilution history and handling are not recorded. The four wells were chosen because they are the least unequal starting point available, not because they are known to be equivalent.

---

## 3. Confirmed tracking and detection differences

### 3.1 The trajectory-count gap is not a concentration difference

Your preliminary observation is confirmed: `Calu3_D1_W2` has 5,492 original trajectories against 3,135 for `Calu3_D2_W2`, from 10 movies each at the same recorded inoculum. But the direction of the underlying particle density is the **opposite** of what a higher viral concentration on D1 would predict.

| well | detections per frame (median) | particles per 1000 µm² | positions per track (median) | tracks per 1000 detections |
|---|---|---|---|---|
| Calu3_D1_W1 | 34.5 | 0.97 | 69.0 | 3.65 |
| Calu3_D1_W2 | 25.5 | 1.27 | 40.8 | **7.71** |
| Calu3_D2_W1 | 47.5 | 2.37 | 89.5 | 3.62 |
| Calu3_D2_W2 | 42.0 | 2.09 | 93.3 | 3.05 |

**D2 is the denser day** — roughly twice as many simultaneously detected particles per unit area (2.44× pooled, Cliff's δ = −0.68). Yet D1_W2 yields more trajectories, because each D1_W2 trajectory is far shorter: a median of 41 positions against 93, and **2.5× more tracks produced per 1000 detections**.

That ratio is the direct fragmentation signature. `Calu3_D1_W2` is the clear outlier on it; the other three wells sit together at 3.0–3.7. Within D1_W2 the effect is further concentrated on the large-ROI movies (9.27 tracks per 1000 detections, 38 positions per track) relative to its own small-ROI movies (6.58 and 44).

So the extra D1_W2 trajectories are mostly **the same particles, linked into more and shorter tracks**, observed over a 1.92× larger area in half the movies — not more virus.

### 3.2 Observation history

Trajectory-level, all QC-passed trajectories of the four wells:

| metric | D1 median | D2 median | ratio | Cliff's δ |
|---|---|---|---|---|
| detected positions | 51 | 89 | 1.75 | −0.44 |
| duration (s) | 1.62 | 2.22 | 1.37 | −0.29 |
| longest gap-free run (frames) | 35 | 60 | 1.71 | −0.35 |
| gap fraction | 0.041 | 0.032 | 0.78 | +0.08 |
| gap events | 2 | 2 | 1.00 | −0.12 |
| max consecutive missing | 2 | 2 | 1.00 | −0.08 |

D2 trajectories are substantially longer; gap *structure* is almost identical. The length difference, not the gap rate, is what distinguishes the days.

**But at the movie level none of these reaches the within-well spread.** Dividing the between-day difference of well-equal-weighted means by the pooled within-well standard deviation of movie values gives 0.70 for positions, 0.59 for duration, 0.46 for gap fraction, 0.97 for gap events — every value below 1.

### 3.3 Spatial distribution

All densities normalised to each movie's own ROI. D2 is denser (2.44×) and more crowded (nearest-neighbour distance between simultaneously detected particles 5.28 vs 6.95 µm, δ = +0.50), with more detections within 5 µm of the image boundary (8.0% vs 3.5%). Clumping is comparable and, if anything, slightly lower on D2 (Morisita 5.4 vs 6.9).

Of the spatial metrics, only `detections_per_µm²` has a between-day difference exceeding the within-well movie spread (ratio 1.29). Spatial clumping (0.04), particle separation (0.83), step length (0.63) and the spatial variability of local mobility (0.85) all fall below it.

No statement is made about where attachment sites or cellular structures are: **no microscopy images exist in this dataset**, so focus, confluence and cell morphology could not be inspected.

---

## 4. Particle appearance and the low-intensity movies

### 4.1 The dim movies are background-subtracted, not poor quality

Grouping was done by 2-means on log median spot intensity across all 44 movies, pooled over both days, before any clustering or repeatability result was consulted. The separation is unambiguous: 11 movies at 12–26 intensity units against 32 at 116–142, with a gap of 90 units and no movie in between.

| metric | normal (n=32) | low (n=11) | ratio | Cliff's δ |
|---|---|---|---|---|
| median spot intensity | 126.5 | 16.0 | 0.13 | +1.00 |
| **background proxy** (median per-spot minimum) | **109.0** | **0.0** | **0.00** | **+1.00** |
| **signal amplitude** (per-spot max − min) | **57.0** | **67.0** | **1.18** | −0.39 |
| **contrast** | **0.062** | **0.539** | **8.62** | **−1.00** |
| SNR | 1.074 | 0.878 | 0.82 | +0.76 |
| detection quality | 3.291 | 3.402 | 1.03 | −0.10 |
| intensity std | 12.94 | 15.62 | 1.21 | −0.47 |

This is **not** weaker particle signal and **not** poorer image quality. The background has been driven to zero while the signal amplitude is unchanged or slightly higher and contrast rises by a factor of 8.6. Detection quality — the quantity TrackMate actually uses to accept a spot — is essentially identical (1.03×).

The pattern is the signature of **an additive background offset having been removed** from those movies before export (background subtraction, or a different camera offset setting). The modest SNR drop (0.82×) is consistent with SNR being computed against a near-zero baseline in those movies rather than with a genuinely noisier image.

### 4.2 Low-intensity movies occur on both days

| well | low-intensity | normal | incomplete features |
|---|---|---|---|
| Calu3_D1_W1 | 3 | 7 | 0 |
| Calu3_D1_W2 | 4 | 6 | 0 |
| Calu3_D2_W1 | 2 | 12 | 0 |
| Calu3_D2_W2 | 2 | 7 | 1 |

Their contribution to each day's trajectories is unequal: **29.7% of D1 trajectories against 10.0% of D2's**. So the groups are not balanced across days even though both days contain them.

### 4.3 Tracking and motion outcome by intensity group

Low-intensity movies yield slightly shorter observations (61 vs 82 positions, δ = +0.43) and fewer tracks per movie (281 vs 393), but **cleaning retention is identical** (90.3% vs 90.1%, δ = +0.01) and the DC-MSS occupancies differ only mildly (free 0.669 vs 0.637, confined 0.133 vs 0.173).

Within each intensity group the days still differ in the same direction (e.g. immobile fraction D1 → D2: 0.159 → 0.266 in low-intensity movies, 0.114 → 0.175 in normal ones), so the day effect is **not** carried by the intensity groups.

### 4.4 An undocumented data discrepancy

`Calu3_D2_W2_t0_m08` carries `qc_intensity == "ok"` in the organisers' metadata, but exports intensity, SNR and contrast for only **13.6%** of its 202,390 spots. Only two movies in the whole dataset are flagged `partial`, and this is not one of them. It was excluded from the intensity grouping and reported separately; nothing was deleted. This is flagged for the data owner rather than silently accepted.

---

## 5. Differences in the original motion classification

**The day difference is already present in the organisers' own DC-MSS output, before any feature of ours.** Point-weighted `class_final` (the fraction of observed time in each state):

| well | immobile | confined | free | directed |
|---|---|---|---|---|
| Calu3_D1_W1 | 0.632 | 0.095 | 0.265 | 0.0051 |
| Calu3_D1_W2 | 0.600 | 0.128 | 0.260 | 0.0080 |
| Calu3_D2_W1 | 0.695 | 0.129 | 0.168 | 0.0036 |
| Calu3_D2_W2 | 0.702 | 0.164 | 0.128 | 0.0028 |

The free fraction is roughly **twice as high on D1** (0.26 vs 0.13–0.17). The Jensen–Shannon distance between days is 0.124 on `class_dcmss` and 0.126 on `class_final` — i.e. the confined-to-immobile reclassification neither creates nor removes the day difference.

Reclassification rates are similar (median fraction of DC-MSS confined segments relabelled immobile: 0.527 on D1, 0.492 on D2, δ = −0.08). Since the threshold itself is not exported, a rate difference of this size is equally consistent with a different threshold or with a different underlying distribution of segment diffusion coefficients; the data cannot distinguish them.

Multi-state prevalence (original tables, QC-passed) differs strongly and **not** in a simple day-wise way:

| well | n | multi-state % |
|---|---|---|
| Calu3_D1_W1 | 2,929 | 21.9 |
| Calu3_D1_W2 | 5,492 | **12.0** |
| Calu3_D2_W1 | 5,927 | 28.6 |
| Calu3_D2_W2 | 3,135 | **31.4** |

D1_W2 — the most fragmented well — has by far the lowest multi-state prevalence. Shorter tracks contain fewer segments and therefore fewer observable state changes, so this is the expected mechanical consequence of fragmentation rather than independent evidence of different biology.

Segment-level diffusion coefficients are systematically lower on D2 within every state (immobile 0.57×, confined 0.53×, free 0.73×), while segment point counts are higher (confined 1.72×, free 1.36×). Both are in the direction expected from the shorter frame interval and longer tracks on D2.

### 5.1 The critical dispersion check

Jensen–Shannon distances between **movie-level** DC-MSS occupancy profiles, by pair type:

| pair type | n pairs | median JS | mean JS |
|---|---|---|---|
| within the same well | 226 | 0.201 | 0.225 |
| same day, different well | 240 | 0.180 | 0.214 |
| **different days** | 480 | **0.215** | 0.247 |

Two movies from the *same well* disagree by 0.201; two movies from *different days* disagree by 0.215. **The day effect is only about 7% larger than the movie-to-movie variation inside one well.**

---

## 6. Differences introduced or amplified by cleaning

Cleaning retention is 89.96% (D1_W1), **82.70%** (D1_W2), 87.80% (D2_W1), 89.31% (D2_W2). D1_W2 is the outlier, and the excess exclusion is specific:

| well | fail global gap | fail local gap | fail unclassified | fail min spots |
|---|---|---|---|---|
| Calu3_D1_W1 | 1.02% | 7.24% | 2.90% | 0.00% |
| Calu3_D1_W2 | **8.38%** | **13.91%** | 3.02% | 0.78% |
| Calu3_D2_W1 | 1.92% | 5.97% | 6.02% | 1.64% |
| Calu3_D2_W2 | 1.95% | 5.04% | 5.55% | 0.00% |

Splitting D1_W2 by camera setting localises it completely:

| well | ROI | movies | original | retained | retention |
|---|---|---|---|---|---|
| Calu3_D1_W1 | 196.47 µm | 6 | 2,246 | 1,992 | 89.9% |
| Calu3_D1_W1 | 141.70 µm | 4 | 683 | 643 | 94.4% |
| Calu3_D1_W2 | 196.47 µm | 5 | 3,442 | 2,650 | **76.5%** |
| Calu3_D1_W2 | 141.70 µm | 5 | 2,050 | 1,892 | **93.6%** |

**Our cleaning does amplify the day difference, and it does so through the gap criteria acting on the fragmented large-ROI movies.** This is a real amplification, but it is a *response* to a genuine difference in data quality, not an artefact introduced from nothing: those trajectories genuinely have more missing frames per unit of observation. Retention on the small-ROI D1_W2 movies (93.6%) is the highest of any subgroup here.

Interestingly, D2 excludes a *higher* share for unclassified motion (5.6–6.0% vs 2.9–3.0%), so the cleaning criteria do not all push the same way.

---

## 7. Differences in physical motion

Primary descriptors, all 15,181 retained trajectories:

| descriptor | D1 median | D2 median | ratio | Cliff's δ |
|---|---|---|---|---|
| `D_effective_100ms` | 1.158 | 0.873 | 0.75 | +0.19 |
| `alpha_nonnegative` | 0.978 | 0.913 | 0.93 | +0.15 |
| `radius_gyration_um` | 0.932 | 0.845 | 0.91 | +0.10 |
| `displacement_autocorr_normalized` | 0.055 | 0.020 | 0.36 | +0.12 |
| `global_mss_slope_median` | 0.401 | 0.321 | 0.80 | +0.22 |
| `time_frac_free` | 1.000 | 0.661 | 0.66 | +0.18 |
| `asymmetry_wagner` | 0.200 | 0.217 | 1.09 | −0.05 |
| `msd_logfit_r2` | 0.993 | 0.991 | 1.00 | +0.10 |

D1 particles appear more mobile, more Brownian and more persistent by every mobility measure. The effect sizes are small to moderate (|δ| ≤ 0.22) — these are heavily overlapping distributions, not separated populations.

**At the movie level, not one descriptor's between-day difference exceeds the within-well movie spread.** The largest ratios are `global_mss_slope_median` 0.89, `D_effective_100ms` 0.86 and `global_D_dcmss_gap_aware` 0.81; all 17 descriptors tested fall below 1.0.

This is the central tension in the whole investigation. Pooled over trajectories the day difference looks substantial; measured against the movie-to-movie spread it is unexceptional. Both statements are true, and they differ because trajectories are not independent — a single movie can contribute 1,331 of them.

---

## 8. Does matching the acquisition parameters reduce the disagreement?

The ratio **`js_between_day / js_within_well`** on movie-level prevalence profiles. Below 1.0 means the day effect is smaller than ordinary within-well variation. Measured against the model-free DC-MSS dominant state and against two existing fitted partitions, read from disk and never refitted.

| comparison | trajectories | DC-MSS | F2 k-means k=4 | F3 GMM k=3 | reliable |
|---|---|---|---|---|---|
| A — all four wells | 15,181 | 1.074 | 1.086 | 1.519 | yes |
| B — W2 only | 7,342 | 1.057 | 1.114 | 1.861 | yes |
| C — t0 only | 13,186 | 0.977 | 0.963 | 1.640 | yes |
| **D — common frame interval (23.9 ms)** | 10,539 | **0.970** | **0.951** | **1.209** | yes |
| D′ — W2 only, common interval | 4,692 | 1.236 | 1.280 | 1.669 | yes |
| E — gap-free, common interval | 2,508 | 1.152 | 1.048 | 1.100 | yes |
| F — matched duration | 7,910 | 1.151 | 1.096 | 1.015 | yes |
| G — matched SNR | 8,727 | 1.071 | 1.012 | 1.202 | yes |
| G′ — matched contrast | 7,828 | 0.858 | 0.858 | 1.130 | yes |
| S2 — normal-intensity movies only | 11,826 | 1.002 | 0.939 | 1.426 | yes |
| S3 — low-intensity movies only | 2,981 | 3.203 | 2.729 | 1.677 | **no** |
| S4 — matched SNR and contrast | 8,101 | 1.058 | 1.002 | 1.512 | yes |
| S5 — common interval + normal intensity | 7,883 | 0.836 | 0.757 | 0.930 | **no** |
| S6 — W2, common interval, normal intensity | 2,366 | 0.502 | 0.450 | 1.400 | **no** |

`reliable == no` marks subsets where some well falls below three movies, which makes the within-well reference unstable. S5 and S6 reduce `Calu3_D1_W2` to a **single** movie and S3 leaves only two movies in two wells, so their attractive-looking ratios are not evidence.

What the reliable rows show:

- **Matching the frame interval helps consistently.** D: 1.074 → 0.970 (DC-MSS), 1.086 → 0.951 (F2), 1.519 → 1.209 (F3). Because ROI and interval are coupled, this is simultaneously an area match.
- **Restricting to normal-intensity movies helps mildly** for DC-MSS and F2 (1.074 → 1.002; 1.086 → 0.939) but leaves F3 high (1.426).
- **Matching duration or detected-position count helps F3 specifically and dramatically** (1.519 → 1.015), while slightly *worsening* DC-MSS and F2. This is coherent: F3 is built from switching rates and run lengths, which depend directly on how long a particle was watched and how finely it was sampled.
- **Matching contrast gives the largest reliable reduction** for DC-MSS and F2 (both 1.074/1.086 → 0.858).
- **Restricting to W2 alone makes things worse, not better** (D′ ratios 1.24–1.67). W2 is the pair with the fragmentation problem, so the cleanest design comparison is also the most affected one.

Crucially, the restrictions **do not remove the physical difference**. `D_effective_100ms` keeps a D2/D1 median ratio of 0.75 (all movies), 0.75 (common interval), 0.87 (matched duration), 0.84 (matched SNR) and 0.75 (normal intensity only). Matching duration moves it most, but a residual mobility difference survives every restriction tried.

---

## 9. What is supported, unsupported and unresolved

### Supported by the evidence

1. **Two camera settings differ between the days** (ROI 196.47 vs 141.70 µm, frame interval 33.10 vs 23.89 ms), perfectly coupled, with D2 using only one of them. Recovered directly from the detections.
2. **The W2 trajectory-count gap is not a particle-concentration difference.** D2 is roughly twice as dense per unit area; D1_W2 produces 2.5× more tracks per detection with half the track length.
3. **`Calu3_D1_W2` is specifically affected by track fragmentation**, concentrated in its large-ROI movies.
4. **The dim movies on both days are background-subtracted, not poor quality**: background 109 → 0, contrast 8.6× higher, detection quality unchanged.
5. **The day difference exists in the organisers' DC-MSS output** before any feature of ours, and the confined-to-immobile reclassification does not create it.
6. **Our cleaning amplifies the difference** via gap criteria on fragmented large-ROI movies (D1_W2 retention 76.5% at large ROI vs 93.6% at small ROI).
7. **At the movie level the day effect does not exceed within-well variation** for any of the 17 descriptors tested, nor for DC-MSS state profiles (JS 0.215 between days vs 0.201 within a well).
8. **Matching the frame interval reduces the measured disagreement** on all three references, consistently and in reliable subsets.
9. **The temporal fingerprint F3 is the most day-sensitive representation** (ratio 1.52 vs 1.07–1.09), and its sensitivity is largely removed by matching observation length (→ 1.015).
10. **`Calu3_D2_W2_t0_m08` has an undocumented partial intensity export** that contradicts its `qc_intensity == "ok"` flag.

### Not supported

- That D1 and D2 received different amounts of virus. Nothing here speaks to the inoculum; the density difference runs opposite to the track-count difference, and titre is not recorded.
- That the dim movies represent degraded imaging. Detection quality is unchanged and contrast is far higher.
- That the day difference is an artefact our pipeline invented. It is visible in the organisers' own state assignments.
- That the day difference is large. It is small relative to movie-to-movie variability, which is the relevant yardstick.
- That matching acquisition parameters makes the days equivalent. A residual mobility difference (`D_effective_100ms` ratio ≈ 0.75–0.87) survives every restriction.

### Unresolved

- **ROI versus frame interval cannot be separated** — they are perfectly confounded in this population. Resolving this needs movies at one ROI and two intervals, or vice versa.
- **The cause of the D1_W2 fragmentation.** Candidates not distinguishable here: linking parameters applied per movie, focus drift, particle motion fast enough to break links at 33.1 ms, or lower signal at the larger ROI. The linking parameters are not exported and the images do not exist.
- **Whether a genuine biological difference remains** after the technical differences. The residual mobility difference is real in the data but is not larger than within-well movie spread, so it cannot be attributed.
- **Whether the background subtraction was deliberate** or a per-movie acquisition setting, and whether it affects localisation precision. The latter would require the images.
- **The reclassification threshold**, and therefore whether the reclassification rate difference reflects a threshold change or a genuine distribution shift.

---

## 10. My interpretation

I want to be explicit about which parts are evidence and which are inference.

**Evidence.** The acquisition settings differ, the fragmentation difference is measurable and localised to specific movies, the dim movies are background-subtracted, the state difference predates our pipeline, and the movie-level dispersion comparison places the day effect at roughly the same size as the within-well spread.

**My reading of it.** I think the D1–D2 discrepancy is best described as a **sampling-and-linking difference rather than a biological one**, and that it was amplified at three successive stages. The camera setting changed what was imaged and how often. The longer frame interval and larger ROI on D1 made linking harder, producing shorter, more fragmented tracks in D1_W2. Our gap-based cleaning criteria then removed a disproportionate share of exactly those trajectories. Finally, the F3 temporal fingerprint — which is built from quantities that scale with observation length and sampling rate — is the representation most affected by what remains.

The mobility difference (D1 more mobile, more Brownian) is in the direction I would expect from the sampling difference alone: at a 33.1 ms interval, a particle's apparent displacement per frame is larger and short confinement episodes are less resolvable, which pushes DC-MSS towards `free` and raises the apparent diffusion coefficient. D1 has 0.26 free fraction against D2's 0.13–0.17, and 11 of its 20 movies use the long interval. **I regard this as the most likely single explanation of the state-composition difference, but I cannot prove it**, because no movies exist at the other combination of ROI and interval.

**The conclusion I would draw for the project** is narrower than "there is a day effect". It is that `session` in our clustering results is partly a **proxy for acquisition settings**, and that any D1-vs-D2 comparison on Calu-3 Wuhan is confounded by camera ROI and frame interval in a way that cannot be unmixed. This matters directly for the main analysis, where the B (within-condition, between-session) distances run at roughly twice the A (within-condition, within-session) distances: part of that gap is plausibly this, not day-to-day biology.

**What I would not do.** I would not batch-correct against day or frame interval. The confound is structural, not additive, and a correction would silently remove whatever genuine biology is entangled with it. I would also not exclude the large-ROI movies: they are valid data, and removing them would trade a known confound for an unknown selection effect.

---

## 11. Proposed follow-ups (not executed)

None of these was run; they are recorded for a decision.

1. **Extend this diagnosis to the other conditions.** NL63 and Omicron wells span the same two sessions. If the free-fraction difference tracks frame interval there too, the sampling explanation gains considerable support at no extra experimental cost.
2. **A within-day ROI contrast.** `Calu3_D1_W1` and `Calu3_D1_W2` each contain both ROI settings on the same day. Comparing the two settings *within* D1 isolates the acquisition effect from the day entirely — this is the single most informative analysis still available in these data, and it was deliberately not started here.
3. **Repeat the main-analysis repeatability metrics on the common-interval subset** of the full dataset, to see how much of the project-wide B/A ≈ 2 gap is sampling rather than day.
4. **Ask the data owner** about: the ROI and frame-rate change, the background subtraction on the 11 dim movies, the linking parameters for the D1_W2 movies, the reclassification threshold, and the partial intensity export of `Calu3_D2_W2_t0_m08`.

---

## 12. Where everything is

```
cleaned_data/day_effect_investigation_wuhan_v1/
  tables/    t1_* acquisition, ROI, timestamps, unavailable parameters
             t2_* populations, detection density, gaps, exclusions
             t3_* per-movie and per-track detection, intensity groups
             t4_* spatial metrics
             t5_* DC-MSS classification, descriptors, movie JS distances
             t6_* matched comparisons, retained counts, descriptor effects
  figures/   acquisition/ tracking/ detection/ spatial/ motion/ matched/
  logs/      task1..task6 full console records
  reports/   this report + day_effect_investigation_explorer.ipynb
```

Code: `fingerprint/dayfx/` (config, io, stats, plots) and `fingerprint/run/d1…d6`, plus `fingerprint/tools/build_dayfx_notebook.py` and `dayfx_facts.py`.

The investigation stops here, as requested, so that the next step can be decided.
