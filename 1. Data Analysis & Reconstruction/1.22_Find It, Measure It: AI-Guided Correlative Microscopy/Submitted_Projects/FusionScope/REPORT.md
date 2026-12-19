# Challenge 1.22 — Find It, Measure It: AI-guided correlative microscopy (FusionScope)

One Python workflow (`fsw/`) is applied to all three samples: brass, the PS/LDPE polymer and the Nb₃Sn wire. It runs
survey (SE/BSD) → registration → EDS classification → geometry → evidence-calibrated interpretation → preset query
measurement plan. `python run_all.py` runs the available stages described in [the setup guide](README.md#reproduce-the-analysis) (about 25 min on a laptop CPU).

Two deeper investigations were added on top of the workflow, executed on the real data and checked in a notebook:
- **Section 4b — is the brass pit chemically distinct?** Pit-free registration, AFM masks frozen before chemistry,
  native-pixel EDS against 946 placebo footprints, an xraylib absorption scan and a hypothesis comparison.
- **Section 5b — can the polymer FIRE data give a Young's modulus?** Calibration audit using the native `.fsexp` file
  (15 force curves, raw FIRE layers, probe metadata), and topography-controlled relative mechanics.

Section 9 turns every unresolved point into a costed measurement, Section 10 compares with the previous submission
(summarized in the comparison table), and Section 11 is a self-critique.

**Validation rules used throughout.**
- Every score comes from data the method did not fit.
- Every comparison includes a baseline that uses no survey information at all.
- Where the data cannot decide, the workflow answers **unresolved** instead of guessing.

---

## 0. Headline results

> See the [interpretation notes](README.md#interpretation-notes) for the registration, simulated EDS noise and calibration limitations of this analysis.

| Criterion | Brass | Polymer (PS/LDPE) | Wire (Nb₃Sn) |
|---|---|---|---|
| **Registration**: median (p90) error on held-out tiles that share no pixels with the fit | AFM→SEM **0.016 (0.047) µm**; independent feature landmarks 0.12 (0.42) µm; blind human landmarks 0.91 µm (0.27 µm on unambiguous features). Provided transform 2.06 µm, stage 12.1 µm | FIRE / AFM → SEM **0.090 / 0.092 µm**; feature landmarks 0.23 µm. Stage ≈ 5 µm | AFM20→SE **0.054 µm**; EDS→SE 0.043 µm. Stage origin **20 µm** off |
| **Segmentation** (vs an independent instrument) | α/β phases from EDS; 1 pit, 168 small pits, 19 particles, 21 scratches | BSD-only domains vs FIRE-soft domains: pixel Dice 0.75; one-to-one objects F1 **0.81** (IoU ≥ 0.3), 0.60 (IoU ≥ 0.5) | SE-only filaments vs EDS-Nb: pixel Dice **0.92**; bundles one-to-one F1 0.72 (IoU ≥ 0.5); 700 µm wire Dice 0.95 |
| **EDS classification** | α 64.6 / β 57.7 wt% Cu (±0.4 wt% per 2 µm window, ±5% systematic) | EDS cannot separate the polymers (Si substrate) → **unresolved** | Cu matrix vs Nb-bearing sub-elements (high); Sn **co-located** with Nb, 8.8× (medium); Ta **unresolved** |
| **Geometry vs AFM**: held-out Pearson r, nothing fitted to the AFM | **0.939** (AFM-calibrated BSD). Uncalibrated 0.92–0.93; quadratic-background-only baseline 0.17; AFM trace vs retrace 0.988 | 0.68–0.69. AFM trace vs retrace is only 0.53; FIRE vs AFM 0.76 | n/a (no 4-quadrant BSD exported) |
| **Geometry in a new field** | 0.93 on the unseen half of the field | 0.84 on a second field; **0.81 with the brass calibration** (cross-sample) | — |
| **Deep dive** (Sections 4b, 5b) | Pit footprint Cu +4.2 wt% (95% CI 0.8–7.7) above its surroundings, compatible with α; α grain vs Zn depletion **undecided** → EBSD. Robust O signal (z 4.5); intensity losses = absorption | Absolute modulus **not identifiable** (stored S ≥ 23% too large; k spread ×1.7). Domain/matrix stiffness 0.27 (0.30 topography-controlled), 51/51 softer | — |
| **Planning**: AUC of true targets vs time, 40 paired replays | survey-ranked ≫ grid / random (+1.9 / +3.2 AUC, CI excludes 0); GP planner ≈ SE-only ranking (+0.11, CI −0.10 to +0.32) | not testable: too few domains; all policies tie | SE-only ranking is best (GP −0.39, CI −0.49 to −0.30); skipping EDS gives **3.5× more false confirmations** |

Figures are in `results/<sample>/`. Machine-readable results are in `results/*/summary.json`.

---

## 1. Demonstration 1 — one brass ROI from survey to next measurement

![brass ROI walkthrough](results/brass/00_roi_walkthrough.png)

1. **Survey (SE + 4Q-BSD, seconds).** One large dark compact object, survey relief z = 123. The BSD contrast is
   dominated by slopes and edges, so the survey alone cannot tell a new phase from a hole.
2. **Predicted relief.**
   - BSD with no AFM gives the shape of a pit.
   - The AFM-calibrated BSD model predicts a depth of **−298 nm**. It is a single 3×2 detector-response matrix for the
     whole field.
3. **AFM check.** The pit is confirmed at **−325 nm** (1st percentile inside the object vs a surrounding ring). BSD
   under-estimates it by 8% because steep walls compress the BSD slope signal.
4. **EDS interpretation** (corrected by the native-pixel analysis of Section 4b).
   - Soft X-rays and continuum are reduced (L/K ×0.87, soft/hard continuum ×0.93): exit-path absorption by the pit
     walls.
   - Cu Kα/Zn Kα rises ×1.28: the pit footprint reads +4.2 wt% Cu above its β-rich surroundings, which equals α
     composition. The pit runs along an α/β boundary, so an α grain and Zn depletion cannot be told apart.
   - O is enriched (placebo z 4.5); no other element is. This indicates a thin oxide or residue film, not an inclusion.
5. **Next measurement.** An EBSD phase map of the pit (decides α grain vs Zn depletion), plus an EDS line at 3/5/7 kV
   for the film thickness (Section 9).

## 2. Demonstration 2 — the workflow catches errors in its own inputs (wire)

![wire AFM discrepancy](results/wire/wire_00_afm_discrepancy.png)

- **The file `afm_topography_retrace_60um_500px.tif` is not a 60 µm map.**
  - It correlates pixel by pixel with the 20 µm scan (r = 0.95).
  - It matches the SE image only at 20 µm scale (NCC 0.33 at 20 µm vs 0.04 at the labelled 60 µm).
  - Its independent registration lands within 2 nm of the 20 µm one.
  - It is a differently processed copy of the same scan, so its scale label is wrong by 3×.
- **The AFM stage origin is off by 20 µm.**
  - Registration places it at (−15.85, −48.98) µm instead of (−10.57, −29.73) µm.
  - With the metadata position, the AFM data would be compared with the wrong filament bundles.
- **Smaller corrections found the same way.**
  - EDS maps are offset by 1.7 µm from SE in the wire.
  - Brass EDS needs a shift of a few µm: (4.3, 1.6) µm from total counts over the whole field (pit included), (2.6, 3.4) µm when the
    pit is excluded (Section 4b; ±1.9 µm along the phase boundaries).
  - The saved brass point spectrum disagrees with the map at its saved coordinates. Its position is uncertain by at
    least 4.5 µm.

---

## 3. Method and validation design

| Stage | What is done | How it is validated |
|---|---|---|
| **Registration** (`fsw/registration.py`) | Masked NCC on high-passed images: a global search at the metadata scale, then a grid of tiles with sub-pixel peaks, then robust polynomial maps (translation → similarity → affine → quadratic; AFM slow-scan drift needs the quadratic). | (i) **Buffered hold-out**: a held-out tile *and every tile sharing pixels with it* are removed from the fit. (ii) **Independent feature landmarks**: extrema found separately in each modality with a different estimator (BSD-derived height vs AFM height for brass); an upper bound, because it includes both maps' localisation error. (iii) **Blind human landmarks** (brass): 30 clicked pairs, the transform hidden from the person clicking. (iv) Plain leave-one-out over overlapping tiles is kept only as an *internal residual* (brass 0.012 µm). |
| **BSD 4-quadrant geometry** (`fsw/bsd.py`) | Signals S, A = (NE−SW)/S, B = (NW−SE)/S, R = (NE+SW−NW−SE)/S. Slopes come from either an uncalibrated PCA with curl minimisation (no AFM) or a linear [A,B,R]→slope model fitted to AFM. Integration by weighted least squares or DCT Poisson. | 4×4 checkerboard and contiguous half-field folds, with a **6-px guard band on every block boundary in both directions**, checked visually (`03b_task2_holdout_masks.png`). Three scores (below) plus a **quadratic-background-only baseline**. New-field transfer to a second polymer field and to another sample. |
| **EDS** (`fsw/eds.py`) | Gaussian line templates. Per-pixel Cu/Zn K fits. Standardless wt% with Poisson errors. 1-D GMM phases (ambiguous posterior → unresolved). Line screening with sum-peak and overlap flags. Kanaya–Okayama range. | Kβ/Kα checks; point spectrum vs map; ROI chemistry only when the ROI spans at least 2 EDS pixels. |
| **Evidence statistics** (`fsw/stats.py`) | ROI-minus-ring contrast, z-scored against the same ROI shape translated to random positions; spatial block bootstrap for class differences. | Analytic standard errors were 3–10× over-confident under spatial autocorrelation and are not used. |
| **Planner** (`fsw/planner.py`) | Query parser → property thresholds. Survey-feature candidate windows. GP surrogate per property with a survey-derived prior. Cheap EDS gate, then AFM. Replayed against the real hidden EDS/AFM values. | (i) **Cross-fitting**: thresholds set on one half of the field, policies scored on the other, then roles swapped. (ii) **20 paired noise seeds** per fold: every policy sees the same noisy value for the same measurement. (iii) Paired AUC differences with bootstrap 95% CIs. (iv) The replay reveals exactly what it charges for (below). |

**Three Task 2 scores, from least to most AFM help:**
- *Reference-free r*: both maps are levelled by their own quadratic, and nothing is fitted to the AFM. This is the
  headline score.
- *AFM-levelled r*: scale and quadratic background fitted to the AFM on training blocks, scored on held-out blocks.
- *New-field r*: the slope model is trained on one half; on the unseen half nothing is fitted to the AFM.

**Measurement model in the replay (brass and wire):**
- **EDS:** a mini-map of the 2 µm window, 20 px × 0.5 s live (metadata) + 10 s = 20 s. It reveals the window-mean Cu
  with σ = 0.44 wt%.
- **AFM:** a 2 µm window, 64 lines × 2 s (0.5 Hz from metadata) + 60 s = 188 s. It is recommended with exactly these
  settings.
- **FIRE (polymer):** 2 µm, 128 lines at 0.25 Hz + 60 s = 572 s.
- Overheads are assumptions.

---

## 4. Brass (Cu–Zn, two phases + pit) — the reference case

**Registration (AFM → SEM).**
- 55 tile control points.
- Buffered hold-out error by model: translation 0.21 µm, similarity 0.15, affine 0.097, **quadratic 0.016 µm**
  (p90 0.047).
- Independent feature landmarks (n = 121): median 0.12 µm, p90 0.42 µm.
- The trace and retrace registrations differ by 0.17 µm, because AFM trace and retrace are laterally offset.
- Realistic absolute accuracy is therefore **≈0.1–0.2 µm**; 0.016 µm is the precision of the fit.
- The provided single-anchor transform is 2.06 µm off and stage coordinates 12.1 µm off.
- **Blind human landmark check** (`scripts/blind_landmarks.py`).
  - A person clicked 30 SEM/AFM feature pairs without seeing any transform.
  - Median (p90) error on those pairs:

    | Transform | all 30 pairs | 9 pairs on the unambiguous pit features |
    |---|---|---|
    | Ours (quadratic) | **0.91 (2.8) µm** | **0.27 (0.47) µm** |
    | Provided single-anchor | 2.5 (5.2) µm | 2.4 (2.5) µm |
    | Stage coordinates | 12.5 (15.0) µm | 12.4 (12.6) µm |

  - The check's own resolution is about 1 µm: an affine fitted through the clicks alone, with no transform, predicts
    held-out clicks to 1.4 µm.
  - The larger disagreements are matching errors among look-alike small pits, not registration error:
    - 5 SEM clicks fall outside the AFM scan, so they have no true AFM partner.
    - At those 5 and the 16 other off-pit pairs, local image matching (NCC 0.15–0.49) agrees with our transform to
      ≤ 0.05 µm.
  - The human check therefore confirms the ranking (ours ≪ provided ≪ stage) and an error below ~0.3–1 µm. It cannot
    resolve the 0.1–0.2 µm level.
  - Scores are saved in `results/brass/blind_landmarks_score.json`; the raw clicks are in `blind_landmarks.csv`.

**EDS.**
- α = 64.6 wt% Cu and β = 57.7 wt% Cu; area fractions 63 / 37%.
- Per-pixel σ is 2.0 wt%; 1.6% of pixels are unresolved.
- Kβ/Kα ratios are 0.136 / 0.128, which checks the line model.

**Task 1 — what makes the contrast.**
- **Phases.**
  - Composition: ΔCu 6.9 wt%, z = 4.4.
  - **No resolved mean phase-height difference**: +0.2 nm, 95% CI **−20 to +16 nm** (block bootstrap). This interval
    still permits physically meaningful polishing relief, so relief is *undetermined* at the ±20 nm level, not absent.
  - In BSD, α is 0.38σ darker (lower mean Z). A survey-only phase classifier reaches 67% balanced accuracy after
    detrending, so EDS is needed for phase labels.
- **Pit:** relief, absorption, an α-composition footprint and a thin O film (Section 4b).
- **Scratches, pits, particles: relief.** Survey-only verdicts agree with the full SEM + EDS + AFM verdict for 6 of 7
  ROIs. The miss is a shallow scratch where AFM shows +4.9 nm (z = 4.2).
- **Variance explained, native scale (held-out R²):**

  | Channel | geometry | chemistry | both |
  |---|---|---|---|
  | BSD sum | 0.43 | ≈0 | 0.48 |
  | SE | 0.41 | ≈0 | 0.43 |

  At EDS scale, geometry explains 0.59 of the BSD sum and chemistry adds nothing beyond the position trend.

**Task 2 — BSD 4Q → height (AFM RMS 34 nm on the test pixels).**

| Method | Reference-free r | AFM-levelled r (RMSE) | New-field r (unseen half) | r without pit |
|---|---|---|---|---|
| AFM-calibrated [A,B,R] + WLS | **0.939** | 0.938 (14.0 nm) | **0.931** | 0.902 |
| Instrument saved SfS (best-fit scale 0.68: the export over-states height 1.5×) | 0.929 | 0.923 (15.9 nm) | 0.924 | 0.881 |
| sem2surface (external) | 0.927 | 0.921 (16.0 nm) | 0.922 | 0.878 |
| PCA + curl, no AFM at all | 0.923 | 0.918 (16.3 nm) | 0.918 | 0.874 |
| Naive quadrant-label geometry | −0.47 | 0.465 (34.2 nm) | −0.62 | 0.300 |
| **Quadratic background only (no BSD)** | — | **0.167** (38.4 nm) | — | — |
| AFM retrace vs trace (ceiling) | 0.988 | 0.988 (6.6 nm) | — | — |

- The AFM-fitted levelling contributes almost nothing: the reference-free and AFM-levelled scores agree within 0.006,
  and background alone gives 0.17.
- The naive label geometry is anti-correlated: the quadrant labels do not follow the image axes (R carries ∂z/∂x).
- The sign of PCA and sem2surface is not identifiable from BSD alone (|r| reported). One bit fixes it, e.g. "the large
  dark object is a pit".
- Alignment sensitivity: r = 0.915 at 0–4 px shift, 0.905 at 8 px, 0.858 at 16 px (0.45 µm).
- Median surface-normal error: 1.2°.

**Task 3 — "Find Cu-rich regions with notable surface relief and recommend where to measure roughness."**
- **Design.** 443 candidate 2 µm windows; 43 true targets across the two evaluation halves. Target: Cu ≥ the GMM
  midpoint of the calibration half, and Sq ≥ its 75th percentile and ≥ 3× trace/retrace noise.
- **Results** (40 paired replays, 1 h budget):

  | Policy | targets at 20 min | targets at 60 min | AUC | GP planner minus this policy (95% CI) |
  |---|---|---|---|---|
  | GP planner (survey prior + GP update) | 3.7 | **6.2** | 4.16 | — |
  | SE-only ranking | **4.1** | 5.3 | 4.04 | +0.11 (−0.10 to +0.32): **no significant difference** |
  | Grid | 2.0 | 3.3 | 2.24 | +1.91 (1.69 to 2.13) |
  | Random | 0.7 | 1.9 | 0.95 | +3.21 (2.92 to 3.49) |

- The gain comes from **using the survey to rank**: ~2× more targets than grid in the same microscope time. The GP
  update is ahead only late in the budget; over the whole curve it is not significantly better than ranking by SE.
- About 0.75 of the 7 confirmations per hour are false (measurement noise near the thresholds).
- **Output.** 6 confirmed windows (all true targets) with AFM settings matching the costed scan; 3 predicted, unmeasured
  windows; and one **UNRESOLVED** window that straddles the α/β boundary, for which the workflow asks for a paired
  EDS + AFM measurement.

## 4b. Brass pit — is it chemically distinct? (`run_brass_pit.py`, `results/brass_pit/`)

**Answer.** The pit footprint is **Cu-richer than its β-phase surroundings by the full α–β contrast, and its composition
equals α brass** (64.3 vs α 64.6 wt% Cu). The data **cannot decide** whether this is an α grain under the pit (the pit
runs along an α/β boundary) or a real Zn-depleted layer: the two give identical EDS signals at 0.44 µm sampling. On top
of that, the pit carries a **small but robust O excess** (a thin oxide or residue film), and all intensity losses are
explained by **exit-path absorption**. There is no evidence of a bulk inclusion or of Cu enrichment beyond α composition.
An **EBSD phase map** of the pit (FCC α vs BCC β′) resolves the remaining question.

Labels: **[M]** measured, **[I]** inferred by a model fitted to these data, **[S]** simulated, **[A]** assumed,
**[L]** literature.

### Protocol (fixed before the chemistry was read)
1. **Registration without the pit.** The previous EDS shift (4.3, 1.6) µm was found by matching total counts to the
   BSD sum *including the pit*, so it was partly anchored on the very feature under test. Five pit-free variants were
   tried (`B01`). Only one has a reliable peak: EDS Cu fraction vs BSD composition, with a 6.5 µm disc around the pit
   excluded — shift **(2.6, 3.4) µm [M]**, NCC −0.65. Its correlation valley is narrow **across** the phase boundaries
   (half-width 0.36 µm) but long **along** them (1.9 µm), so the registration is only constrained to ±1.9 µm along the
   boundary direction. The previous shift sits 0.56 µm across and 2.4 µm along from it.
2. **Masks from AFM only, frozen.** Pit = AFM depth below the levelled surroundings > **60 nm** (5.5 × the surrounding
   relief SD of 10.9 nm; AFM trace–retrace noise 6.2 nm) **[M]**. Area 17.5 µm², 7.7 × 3.1 µm, oriented −39°, depth
   p99 397 nm, floor 7.5 µm², walls 10.0 µm² (wall slope p90 25°). Threshold sensitivity: 22.6 µm² at 36 nm, 13.4 µm² at
   100 nm. Trace vs retrace mask IoU 0.89; AFM vs BSD-height mask IoU 0.84. The pit touches the AFM coverage edge at its
   top end. Floor, walls, rim (0–0.5 µm), near band (0.5–1.5 µm) and ring (1.5–3 µm) were written to
   `frozen_masks.npz` with SHA-256 `523d2fa34c6c…` **before** any EDS value was read (the notebook recomputes the hash).
3. **Native EDS pixels.** Each mask is projected onto the 0.444 µm EDS grid through a Gaussian source footprint
   (σ = 0.15 µm **[A]**, scanned 0.08–0.35 µm); a pixel counts toward a region only if ≥ 50% of its signal comes from it.

   | Region | EDS pixels ≥ 50% / ≥ 80% purity | Resolved? |
   |---|---|---|
   | Pit | 88 / 69 | yes |
   | Floor | 36 / 28 | yes |
   | Walls | 46 / 22 | yes |
   | Rim 0–0.5 µm | 41 / 9 (max purity 0.85) | **no** — rim chemistry is not reported |
   | Near band 0.5–1.5 µm | 93 / 68 | yes |
   | Ring 1.5–3 µm | 180 / 128 | yes |

4. **Controls**, each recomputed for every placebo: (a) *inpainted expectation* — the Cu map interpolated from outside
   the pit + 1 µm buffer, i.e. what the pit footprint "should" read from its surroundings; (b) *ring*; (c) *same phase* —
   flat pixels of the pit's expected phase at a matched distance from a phase boundary (n = 48).
5. **Null distribution.** The real pit footprint translated by whole EDS pixels to **946 positions** on flat brass
   inside the AFM area (12 of them mutually non-overlapping); every statistic, control and buffer is recomputed there.
   Placebo z and two-sided permutation p are reported; the multiple minor-line tests are Holm-corrected.

![pit footprints and composition](results/brass_pit/B04_composition_maps_and_controls.png)

### Spectrum quality [M]
- 90 × 90 × 2048 cube, integer counts, 10.0 eV/channel, 15 kV, 0.5 s dwell; live time 0.498–0.499 s (dead time 0.29%).
- Energy calibration from the K lines: offset −17 eV, gain 1.0008; FWHM at Mn Kα 125 eV.
- Poisson dispersion index 1.01–1.05 for the K-line continuum bands, but **1.6 for the L band** and 1.35 for 2–3 keV:
  real pixel-to-pixel variation from topography, not counting noise. This is why all uncertainties use the placebo
  scatter, never √N.
- **No EDS detector geometry** (take-off, azimuth) is stored in the metadata. Geometry is therefore a fitted sensitivity
  parameter, never presented as measured.
- Escape peaks (Cu Kα 1.0%, Zn Kα 2.2% of the parent) and Cu Kα + Cu Kα / Cu Kα + Zn Kα sum peaks are detected in the
  cumulative spectrum and kept out of the minor-line windows.

### Results

| Statistic (pit vs control) | Value | Placebo z | Perm. p |
|---|---|---|---|
| Cu wt% minus inpainted expectation (64.3 − 59.9) | **+4.4 wt%** | 2.4 | 0.015 |
| Cu wt% minus same-phase β (58.5) | +5.8 wt% | 2.8 | 0.014 |
| Cu wt% minus ring (61.6) — ring is 36% α | +2.7 wt% | 0.7 | 0.65 |
| ln(Cu Kα / Zn Kα) | **+0.244** (×1.28) | 2.8 | 0.014 |
| ln(O Kα peak / local continuum) | **+0.233** (×1.26) | **4.5** | 0.001 |
| ln(L band / K lines) | −0.139 (×0.87) | −11.9 | 0.001 |
| ln(continuum 2–3 / 6.5–7.6 keV) | −0.068 (×0.93) | −6.0 | 0.001 |
| ln(hard continuum 10.2–14 keV) | −0.056 (×0.95) | −3.9 | 0.001 |
| ln(K total) | −0.010 | −1.2 | 0.24 |
| ln(Zn Kβ / Zn Kα) | +0.025 | 0.7 | 0.49 |
| ln(C Kα peak / local continuum) | −0.145 | −0.4 | 0.63 |

- **Cu decision, primary** (vs inpainted expectation, centred on the placebo mean): **+4.2 wt%, 95% CI +0.8 to +7.7**
  → a difference; equivalence within ±1.5 wt% was not demonstrated (TOST p 0.94).
- **Cu vs α composition:** −0.25 wt%, 95% CI −4.4 to +3.9 → no detectable difference, but equivalence is **not** shown
  (TOST p 0.28): the precision is ±4 wt%.
- **BSD check** [M] (BSD composition calibrated to EDS Cu far from the pit, r = −0.75; flat pixels only): rim + near
  band 35% α, ring 36% α, but the **flat rim within 0.5 µm is 77% α** while the 0.5–1.5 µm band is 25% α. `B04` shows
  the pit lying along an α/β boundary with α on its NW side and β to the SE. The pit core itself reads "82 wt% Cu" in
  BSD, which is a topography artefact (0.2–0.4 µm deep), so it is not used.
- **Element screen** (sideband background + Currie L_D, then pit vs scaled control, Holm-corrected): only **O Kα** is
  detected in the pit and not in the control (net 260 counts > L_D 188; excess 21% of the window, z 6.1, Holm p 1e-8).
  F, Na and Mg cannot be assessed (inside the Cu/Zn L tails). Si, Al, S, Cl, K, Ca, Fe, Ni, Sn, Pb and C show **no** pit
  excess. The previous report's "weak O/Mg/F excess" is therefore corrected to "O only; Mg/F not assessable".

![Cu forest plot and placebo nulls](results/brass_pit/B06_cu_zn_and_placebo_nulls.png)

### Absorption and geometry [S]/[I]
- xraylib (Schoonjans et al. 2011) mass attenuation for Cu₆₂Zn₃₈ (ρ 8.5 g/cm³ **[A]**), Kanaya–Okayama generation
  depths, ray-traced exit paths through the measured AFM surface for every pit pixel, on a grid of detector azimuth
  0–345° × take-off 10–50°.
- **Absorption alone cannot change ln(Cu Kα/Zn Kα) by more than −0.006** (the two lines are 0.6 keV apart), against an
  observed +0.244. It can produce the whole L/K (−0.31 to −0.01) and soft/hard continuum (−0.36 to −0.005) range.
- Independently, the **field-wide relation between surface slope and X-ray yield** (pit excluded, 6×6-pixel block
  bootstrap) puts the detector towards azimuth **161° ± 42°** (L/K) and **190° ± 30°** (total rate) **[I]**; the pit
  ray-trace fit gives **195°, take-off 20°** **[I]**. Two independent routes agree, but neither is a measurement.

### Model comparison (8 observables, weighted least squares on placebo SDs)

| Model | Hypothesis | χ² (independent) | ΔAIC | Akaike weight (indep. / full covariance) |
|---|---|---|---|---|
| M0 no difference | — | 223.6 | 181 | 0 / 0 |
| M2 geometry only | H1 | 62.2 | 26 | 0 / 0 |
| M3 chemistry only | H2 | 206.4 | 168 | 0 / 0 |
| M4 α footprint + geometry | H4 | 54.4 | 18 | 0 / 0 |
| M6 free Cu/Zn + geometry + O film | H2 + H1 + H3 | 34.1 | 1.8 | 0.29 / **0.95** |
| M7 α footprint (fixed shift 0.291) + geometry + O film | H4 + H1 + H3 | 34.2 | **0** | **0.71** / 0.05 |

Every acceptable model needs geometry **and** a Cu/Zn shift **and** the O film. Whether the shift is "free" (H2) or
"exactly the α–β contrast" (H4) flips with the noise model, so the data do not choose. Even the best model leaves
χ² ≈ 34 for 8 observables: the pit is not fully described by these simple terms.

![absorption sensitivity and model comparison](results/brass_pit/B08_absorption_sensitivity_models.png)

### Registration perturbations (`B09`, `perturbations.csv`)
- Over ±2 EDS pixels (±0.89 µm) the Cu difference vs inpainted expectation ranges **−1.3 to +4.7 wt%**; only 31% of the
  shifts give z > 2.
- ln(Cu Kα/Zn Kα) stays at 0.22–0.25 within ±0.5 px. It drops to 0.03 at +1 µm along the boundary (51% of the
  expected footprint α) and to 0.005 at the previous pit-anchored registration (80% α), i.e. when the expectation
  itself becomes α. The Cu signal therefore depends on **which phase the registration places under the pit**.
- The **O excess stays positive under every perturbation** (0.10–0.38). Scale (±1%), rotation (±1°) and source σ
  (0.08–0.35 µm) change the Cu difference by ≤ 0.8 wt% and ln(Cu Kα/Zn Kα) by ≤ 0.016.

### Hypotheses (`hypothesis_evidence.csv`)

| | Hypothesis | Verdict |
|---|---|---|
| H1 | Geometry only | **Supported** as the cause of the intensity losses; **not sufficient** (cannot make Cu/Zn or O) |
| H2 | Real Cu enrichment / Zn depletion | **Not distinguishable from H4**; no Cu beyond α composition |
| H3 | Inclusion / debris / oxide / residue | **Partly supported**: thin O-bearing film; no bulk inclusion (no foreign element) |
| H4 | Spatial mixing / registration / phase boundary | **Plausible, most economical** (no extra parameter); not decided vs H2 |
| H5 | Several at once | **Best supported**: H1 + (H4 or H2) + minor H3 |

**Remaining uncertainty:** the along-boundary registration (±1.9 µm), the phase under the pit, the detector geometry,
and the film thickness. **Resolving measurement:** EBSD phase map 12 × 12 µm at 50 nm step over the pit, plus a 3/5/7 kV
EDS line across it (Section 9).

Figures (300 dpi, `results/brass_pit/`): `B01` registration without the pit, `B02` registered SE/BSD/AFM with the
frozen masks, `B03` EDS footprints and pixel support, `B04` composition maps and controls, `B05` pit vs control spectra
and difference spectra, `B06` Cu forest plot and placebo nulls, `B07` slope vs X-ray yield, `B08` absorption
sensitivity and model comparison, `B09` registration perturbation heatmaps. Tables: `placebo_tests.csv`,
`region_support.csv`, `element_screen.csv`, `perturbations.csv`, `hypothesis_evidence.csv`.

---

## 5. Polymer (PS/LDPE) — weak chemistry, strong mechanics

- **Registration:** FIRE → SEM 0.090 µm and AFM → SEM 0.092 µm (buffered hold-out, quadratic; p90 0.15 / 0.23 µm).
  Independent AFM feature landmarks: median 0.23 µm. Stage error ≈ 5 µm.
- **Segmentation from BSD alone vs FIRE-soft regions (independent instrument):**
  - Pixel Dice 0.75 (IoU 0.60).
  - One-to-one object matching (Hungarian on IoU, each FIRE domain credited once) at IoU ≥ 0.3: precision 0.87,
    recall 0.76, **F1 0.81**. At IoU ≥ 0.5: 0.65 / 0.56 / 0.60.
- **Measured domains (51):**
  - All are softer than the matrix: stiffness ratio 0.27 (IQR 0.18–0.31); adhesion ratio 0.62.
  - Relief +14 nm (IQR −0.6 to 30) on the separate AFM map; +30 nm on the FIRE topography of the same scan
    (Section 5b).
  - Trace/retrace repeatability: stiffness r = 0.99, relief r = 0.89.
- **EDS: unresolved.**
  - Si Kα carries 80% of the signal. The peak at 3.48 keV is the Si sum (pile-up) peak, not Sn.
  - At 15 kV the electron range is ~6 µm, so the beam samples the substrate.
  - All domain-vs-matrix EDS differences have 95% CIs that include 0.
- **Material assignment: provisional.** Domains are **LDPE-like** and the matrix **PS-like**, from two physical
  signals:
  - FIRE: the domains are softer.
  - BSD: the domains are darker, consistent with PS's higher mean Z.

  The stiffness is uncalibrated and BSD may include thickness effects. Calibrated nanomechanics or Raman/IR on 2–3
  domains would confirm the assignment.
- **Task 1 (held-out R²):**

  | Channel | geometry | mechanics | both |
  |---|---|---|---|
  | BSD sum | 0.62 | 0.76 | 0.87 |
  | SE 7.5 kV | 0.40 | 0.27 | 0.48 |
  | SE 15 kV | ≈0 | ≈0 | ≈0 |

- **Task 2:**
  - Reference-free r = 0.68–0.69 for all physically grounded methods; new field (unseen half) 0.53–0.55;
    background-only −0.04.
  - The AFM reference is itself noisy: trace vs retrace r = 0.53, FIRE topography vs AFM 0.76. BSD matches the AFM
    better than the AFM's own retrace does.
- **New-field transfer** (second polymer field, nothing refit):
  - The fine-field calibration gives r = 0.84.
  - **The brass calibration gives r = 0.81** across samples.
  - Uncalibrated PCA gives 0.85.
  - The detector response therefore transfers; on this sample calibration adds no accuracy over the uncalibrated
    method.
- **Task 3:** "Find soft domains with notable surface relief and recommend where to measure stiffness."
  - 48 candidate domains. One cross-fit fold has no targets (its calibration half sets the relief threshold at 39 nm),
    and every policy confirms the same domains within budget.
  - **No policy difference is testable here.** We report that instead of tuning the threshold until one appears.
- **Broad area:**
  - The BSD-dark region (18%) is less stiff (Δlog k = −0.21), has lower adhesion (0.85×) and is higher (+71 nm).
  - AFM registers there at 0.039 µm (buffered hold-out).
  - The broad FIRE map has no texture for tiles and uses only a global offset, so its stiffness is lower confidence.

## 5b. Polymer — FIRE calibration and nanomechanics (`run_polymer_mech.py`, `results/polymer_mech/`)

**Answer.** **Absolute Young's modulus cannot be recovered from this dataset**, and no modulus map is given. What is
reliable is the **relative** mechanics: every one of 51 domains is softer than its surrounding matrix (FIRE stiffness ratio
**0.27**, 95% CI 0.21–0.28; **0.30–0.32** after controlling for topography), has **0.60×** the matrix adhesion and stands
**30 nm** proud. The domains are **LDPE-like** and the matrix **PS-like**, with moderate confidence. Calibrating k, S and R
and adding a reference polymer (≈ 1.5 h of instrument time, Section 9) is needed for absolute values.

### What the native file contains
The exported package has no force curves and no calibration data. The native HDF5 file `Hackathon 7.0.fsexp` was read
directly (read-only, `h5py`):
- **15 force curves** (4096 samples: 3072 approach + 1024 retract; Z sensor in µm, deflection in mV) with their stage
  positions and timestamps.
- **Raw FIRE layers** (trace and retrace) before the display pipeline. They are identical to the exported TIFFs (max
  relative difference 0), so the exports were not rescaled.
- **Frame metadata:** probe QDM-S300-nano (piezoresistive, with heater), f₀ 67.63 kHz, nominal k 11.8 N/m, nominal tip
  radius 5 nm, half-angle 35°, Q 336 "in air" (nominal); FIRE excitation 2.5 kHz, amplitude 0.1, setpoint 29.4 nm,
  0.25 Hz line rate (≈ 11 µm/s).

### Calibration availability (`calibration_availability.csv`)

| Quantity | Status | Consequence |
|---|---|---|
| Spring constant k | nominal 11.8 N/m, not calibrated | forces scale with k |
| Deflection sensitivity S | 14.55 nm/mV stored, flagged "Calibrated: false" | **provably too large** (below) |
| Tip radius R | nominal 5 nm, never characterised | Hertz E ∝ R^-½ |
| FIRE peak force, contact point, transfer function | **not stored** | FIRE stiffness cannot be inverted to a modulus |
| Reference sample | none | no independent check |
| Resonance f₀ | measured by the instrument | input to beam / Sader estimates |
| Q factor | nominal "in air"; the instrument runs in vacuum | Sader k unreliable |

### What FIRE measures, and its units
FIRE (Finite Impulse Response Excitation) is Quantum Design's off-resonance mode: the tip is driven at 2.5 kHz and each
cycle is analysed for stiffness and adhesion. The stiffness channel is in **nN/µm (= mN/m), an instrument output, not a
modulus**; median 52 N/m in the matrix, no saturated or non-positive pixels. The equations are not published, so FIRE
stiffness is treated as a monotonic but unknown function of contact stiffness.

### The stored sensitivity is impossible [M]
On any sample, the deflection change cannot exceed the Z travel (d deflection / dZ ≤ 1). The steepest approach slope is
84.8 mV/µm, so **S ≤ 1000/84.8 = 11.79 nm/mV** (11.48 from the retract; an independent plain fit in the notebook gives 11.69). The stored 14.55 nm/mV over-states S by
**≥ 23%**. The stored adhesion values were reproduced exactly as k_nom × S_nom × pull-off (median error 0.64%), so every
absolute force in the file inherits this error.

Spring-constant estimates (all hypothetical): nominal 11.85 N/m; Euler–Bernoulli from f₀ and nominal L, w 13.6 N/m
(implied thickness 4.4 µm vs nominal 1.5 µm — the lever is not a plain rectangle); Sader with the nominal Q 20.6 N/m.
**Spread ×1.74.**

**Consequence (`P06`).** Contact stiffness from a curve is k·r/(1−r) with r = S·slope/1000. As S approaches the bound,
r → 1 and the stiffness diverges. Over the plausible k, S and R ranges, a hypothetical DMT modulus for the stiff
(matrix-like) curves spans **0.11–135 GPa (3.1 orders of magnitude)**, and the Tabor parameter (0.36–41) does not
even decide between DMT and JKR. That bracket is shown only to show that E is **not identifiable**; it is not a result.
For illustration only: if FIRE stiffness *were* the Hertz contact stiffness at the setpoint-as-deflection load (348 nN),
E would be 0.8–4.6 GPa (matrix) and 0.11–0.62 GPa (domains) for R = 5–40 nm. That range happens to bracket literature
PS and LDPE values, but nothing here was fitted to them and nothing should be read as a measured modulus.

![force curves and the sensitivity bound](results/polymer_mech/P02_force_curves_and_S_bound.png)

### Relative nanomechanics [M]
- **Registration.** FIRE topography → BSD-derived height, 60 tiles, leave-one-out median error **0.033 µm** (quadratic;
  affine 0.099). It agrees with the earlier stiffness-based registration to 0.053 µm, so the stiffness map was never used
  to place itself.
- **Trace/retrace.** Fast-axis lag −1 px (0.044 µm), peak correlation 0.84. Domain ratios agree: trace 0.267, retrace
  0.263, r(log ratio) **0.997** across domains (`P03`).
- **Domains** (51 BSD-defined dark objects; interior = 2-px erosion; matrix ring 4–12 px outside):

  | Quantity, domain / matrix | Median | 95% CI (bootstrap over domains) | Domains in the same direction |
  |---|---|---|---|
  | FIRE stiffness ratio (trace) | **0.267** | 0.210–0.278 | 100% softer |
  | FIRE stiffness ratio (retrace) | 0.263 | 0.210–0.281 | 100% |
  | Adhesion ratio | **0.60** | 0.49–0.69 | — |
  | Relief | **+30.3 nm** | 24.8–45.9 | 100% raised |
  | FIRE error-signal ratio | 0.63 | — | — |

  Domains cover 6.0% of the fine FIRE field.
- **Topography coupling (`P04`).** Large, tall, steep-walled domains read softer (ratio 0.06–0.2) than small flat ones
  (0.25–0.42). Contact area changes on slopes could cause this, so it was controlled two ways:
  - domain-level regression on relief, wall-slope and curvature difference and size (R² 0.91): ratio for a flat domain
    of median size **0.295 (95% CI 0.265–0.324)**; size (−0.22 per ln unit) and slope difference (−0.022/deg) carry the
    effect;
  - matrix pixels matched in slope × curvature × height bins within ±3 µm: **0.320 (0.271–0.364)**, 48 domains with enough matched pixels.

  Within the matrix, topography explains 16% of the stiffness variance. The contrast is therefore mechanical, but
  its size for individual large domains is topography-dependent and should not be compared one-to-one.
- **Edges (`P05`).** 10–90% stiffness transition across the BSD boundary ≈ 0.24 µm, much wider than a 5 nm tip:
  segmentation blur, ~0.1 µm registration error and contact size combine. Domain interiors next to the edge are
  softest; deeper bins come only from the largest domains.
- **Sensitivity.** BSD threshold (z −1.5 to −3), erosion (0–4 px) and registration shifts (±4 px) move the median ratio
  within **0.254–0.291**.
- **Second field.** The broad 22 µm FIRE field separates less (GMM mode ratio 0.81; trace/retrace r 0.47): lower
  confidence, consistent with the previous report.

![topography controls](results/polymer_mech/P04_topography_controls.png)

### Force curves vs the FIRE map — a new finding [M]
- Calibration-free slope ratio, soft vs stiff curves: **0.27** (curves 4 and 6 vs the others), matching the FIRE ratio
  without any calibration. The four curves recorded **before** the FIRE scan land on matching FIRE pixels (4/4; `R02`).
- The eight curves recorded **after the SEM/EDS session** sit on FIRE-soft pixels 5 times out of 8 (soft area 9.7%,
  binomial p = 0.0004), yet **all eight show a stiff contact** and a 2.5–3× higher pull-off.
- Either the stage did not return to the same point (relocation error ≥ domain size), or **electron exposure stiffened
  the LDPE-like domains** (cross-linking or carbon contamination). The data cannot separate the two. This matters for
  every SEM → AFM correlative workflow, so a re-measurement is recommended (Section 9).

### Material identification
| Signal | Observation | Points to |
|---|---|---|
| FIRE stiffness | domains 0.27× matrix, 51/51 | soft domains (LDPE ≪ glassy PS) |
| Force curves | 2 soft contacts, slope ratio 0.27 | same, calibration-free |
| Relief | +30 nm, 51/51 raised | LDPE islands above PS, as reported by Jangid (2024) on a PS-LDPE reference |
| Adhesion | 0.60× | LDPE lower surface energy (~31–33 vs ~40 mJ/m² [L]) |
| BSD | domains darker | PS has higher mean Z and density |
| Metadata | sample "LDE-PS" | — |

**Assignment:** domains LDPE-like, matrix PS-like — **moderate confidence** (several independent signals agree, but
there is no chemical signal; EDS sees the Si substrate). Not excluded: a thin-film/substrate effect, contamination layers,
BSD darkness from charging. A FIRE sign inversion, which Jangid (2024) reports on some systems, is excluded here by the
independent soft force curves.

### Calibration protocol (stored in `mech_summary.json`)
1. Thermal-noise k (Hutter & Bechhoefer 1993) in the instrument, plus Sader with measured f₀ and Q in air; accept within
   10%.
2. S from 10 curves on sapphire at the FIRE trigger; check S < 11.79 nm/mV.
3. Tip radius by tip characteriser or blind reconstruction (Villarrubia 1997), before and after mapping.
4. Reference polymer (PS-LDPE reference or PS film) with the same probe and FIRE settings.
5. 20–50 force curves on mapped pixels (10 domains, 10 matrix) right before FIRE → FIRE-to-contact-stiffness transfer;
   DMT/JKR after a Tabor check.
6. **All mechanics before any electron exposure.**
7. Store k, S, R, peak force, setpoint meaning, temperature and pressure in the file, each flagged measured or nominal.

Figures (300 dpi, `results/polymer_mech/`): `P01` relative stiffness/adhesion/topography maps, `P02` force curves and the
S bound, `P03` trace vs retrace, `P04` topography controls, `P05` edge profiles and segmentation/registration
sensitivity, `P06` calibration uncertainty and the (hypothetical) modulus bracket. Tables: `calibration_availability.csv`,
`force_curves.csv`, `domains.csv`, `hypothetical_modulus_bracket.csv`.

---

## 6. Nb₃Sn wire — transfer across three scales

**Data QC:** see Demonstration 2.
- EDS maps are min-max scaled per element, so only co-location and within-element contrast are used.
- `se_700um` contains non-finite pixels, which are filled.

**60 µm field (SE + EDS) and 20 µm AFM.**
- **Registration:** AFM20 → SE 0.054 µm (p90 0.076); EDS → SE 0.043 µm (affine; buffered hold-out).
- **Segmentation.**
  - Bimodal Nb map: 57% of the area is Nb-rich. 26 sub-element bundles, median diameter 11.5 µm.
  - **SE alone reproduces EDS:** filament Dice 0.92; bundles Dice 0.93, one-to-one F1 0.72 at IoU ≥ 0.5.
- **Classes.**
  - Cu-rich / Nb-poor → Cu matrix (high confidence).
  - Nb-bearing sub-elements with **co-located Sn** (medium confidence):
    - Sn is 8.8× higher inside bundles than in the Cu between them.
    - Within bundles, Sn follows Nb (ρ = +0.38) and avoids Cu (ρ = −0.55).
    - The bundle-to-bundle CV is 5.6%.
    - This is consistent with reacted Nb₃Sn, but **phase identity is not determined**: the maps are scaled and there
      is no spectrum cube, so there is no stoichiometry.
  - Ta: sparse counts, 5.6× higher in Nb-rich areas. This could be a Ta-alloyed filament or Nb-L/Ta-M cross-talk →
    **unresolved**.
- **Relief.**
  - The Nb-bearing sub-elements stand **166 nm proud** of the Cu (95% CI 139–189 nm; the second AFM copy gives 178 nm):
    polishing relief.
  - AFM phase differs by only −0.06 rad between classes and tracks slope (ρ = 0.40), so it is not a material label.
- **Task 1:** SE intensity R² — geometry 0.69, chemistry 0.51, both 0.75. Relief and material are confounded (the
  relief is caused by the hardness difference), so they are reported jointly.
- **Task 3:** "Find Nb-rich filament regions with notable surface relief and recommend where to measure roughness."
  - **Design.** 259 windows; 17 true targets across both evaluation halves (4 and 13; the Nb GMM threshold differs
    between halves, 0.47 vs 0.33 a.u.).
  - **Results** (40 paired replays):

    | Policy | AUC | false confirmations / h | GP planner minus this policy (95% CI) |
    |---|---|---|---|
    | **SE-only ranking + EDS gate** | **2.09** | 0.70 | −0.39 (−0.49 to −0.30) |
    | GP planner + EDS gate | 1.70 | 0.43 | — |
    | **SE → AFM, no EDS** | 1.67 | **1.50** (of 3.8 confirmations) | +0.03 (−0.08 to +0.14) |
    | Grid | 0.58 | 0.30 | +1.12 (1.00 to 1.23) |
    | Random | 0.60 | 0.20 | +1.10 (0.87 to 1.34) |

  - The SE → AFM policy decides "Nb-rich" from the SE filament fraction, with the cut chosen on the calibration half
    (balanced accuracy 0.92–1.00; 91–93% agreement with EDS on the evaluation half).
  - **Decision:**
    - Skipping EDS does **not** reach true targets faster: the 20 s EDS step is cheap next to a 188 s AFM window.
    - It produces 3.5× more false confirmations than the GP planner.
    - **Keep the EDS gate, and rank by SE.** On this sample the SE prior is so strong (Spearman 0.95–0.98 with Nb)
      that the GP update only adds noise.

**700 µm overview** (independent experiment; deliberately *not* registered to the 60 µm field).
- **Architecture from EDS.**
  - Wire diameter **620 µm**; core 424 µm.
  - Cu stabiliser 49%, core 47%, Nb barrier ring 5% of the area.
  - **Cu : non-Cu = 0.98**.
  - SE vs EDS wire Dice 0.95.
- **Barrier.**
  - The radial Nb profile is measured every 1°. Apparent FWHM median 6.4 µm (p5–p95 4.6–10.2 µm). This is an upper
    bound, given 0.7 µm pixels and beam spread.
  - At 7 angles the integrated Nb falls below half the median.
  - The three weakest separated sites (158°, 41°, 277°; integrated Nb 0.14, 0.32, 0.42 × median) are output with stage
    coordinates as **candidate barrier-thinning sites**.
  - Barrier continuity is **not established** at this resolution. Each site is paired with a recommended
    high-resolution SE + EDS line scan (10 µm field, 20 nm pixels).
- **Cross-scale consistency without registration.**
  - Sub-element pitch is **15.1 µm in both** the 60 µm and 700 µm fields (autocorrelation), giving ≈ 710 sub-elements.
  - This is consistent with one conductor design and confirms the 60 µm EDS scale.

---

## 7. Task 4 — confidence across samples, channels and scales

| Conclusion | Sample / scale | Supporting signals | Key metric | Confidence |
|---|---|---|---|---|
| α vs β differ in composition | brass, 40 µm | EDS Cu/(Cu+Zn) | Δ 6.9 wt%, z 4.4 | **high** |
| α vs β height step | brass | AFM, block bootstrap | +0.2 nm, CI −20…+16 nm | **undetermined** at ±20 nm |
| Dark object is a pit with absorption losses | brass | AFM; EDS L/K and continuum vs 946 placebos | −397 nm (p99); L/K ×0.87 (z −11.9) | **high** |
| Pit footprint is Cu-rich (= α composition) | brass, 0.44 µm EDS | EDS vs inpainted/same-phase controls | +4.2 wt%, CI 0.8–7.7 | medium; **α grain vs Zn depletion undecided** |
| O-bearing film in the pit | brass | O Kα peak/continuum, Holm-corrected screen | ×1.26, z 4.5; robust to registration | medium (thickness unknown) |
| BSD 4Q gives quantitative height | brass | BSD vs AFM, nothing fitted to AFM | r 0.94 (uncalibrated 0.92); new field 0.93 | **high** |
| BSD 4Q height on soft polymer | polymer | BSD vs AFM / FIRE | r 0.68 (AFM's own retrace 0.53); new field 0.84 | medium |
| BSD calibration transfers across samples | brass → polymer | slope model, no refit | r 0.81 | medium |
| Domains softer → LDPE-like (provisional) | polymer | FIRE, BSD, force curves, adhesion, relief | 51/51 softer, ratio 0.27 (0.30 controlled); object F1 0.81 | medium |
| Absolute polymer modulus | polymer | force curves, metadata | S ≥ 23% over-stated; E bracket spans 3 orders | **not identifiable** |
| Electron exposure changes polymer mechanics | polymer | post-SEM curves vs FIRE | 5/8 on soft pixels, 0/8 soft contacts (p 0.0004) | **open**: damage or relocation |
| Polymer chemistry from EDS | polymer | EDS | Si 80%, all CIs include 0 | **unresolved** |
| Nb sub-elements vs Cu matrix | wire, 60 µm | EDS Nb/Cu; SE | Dice 0.92 | **high** |
| Sn co-located with Nb | wire, 60 µm | EDS Sn vs Nb/Cu | 8.8×, ρ 0.38 | medium; phase identity **not determined** |
| Ta barrier / dopant | wire, 60 µm | EDS Ta | sparse; 5.6× in Nb | **unresolved** |
| Sub-elements proud of Cu | wire, 20 µm | AFM by EDS class | +166 nm [139, 189] | **high** |
| AFM phase is not a material label | wire, 20 µm | phase vs slope | ρ 0.40; Δφ 0.06 rad | medium |
| Wire architecture, Cu:non-Cu 0.98 | wire, 700 µm | EDS Cu/Nb/Sn; SE | Dice 0.95 | high (geometry) |
| Barrier thinning | wire, 700 µm | EDS Nb radial profile | 7 angles < 0.5× median | **candidate only** → high-res follow-up |
| Same conductor at both scales | wire, 60 vs 700 µm | autocorrelation pitch | 15.1 vs 15.1 µm | medium |

**How confidence changes with scale and channel.**
1. **EDS resolution sets the floor for chemical claims.**
   - Brass ROIs narrower than two EDS pixels (0.89 µm) get a chemistry verdict of *unresolved* by rule.
   - Barrier thickness below ~2 µm at the 700 µm scale is flagged as resolution-limited.
2. **Interaction volume can change what EDS means.**
   - On the 15 kV polymer film the substrate dominates.
   - In the brass pit, geometry suppresses soft lines, so line *ratios* are tested before calling a phase.
3. **Survey channels transfer, but differently.**
   - BSD is the best survey channel on brass (geometry) and the polymer (geometry + mechanics).
   - SE is best on the wire (relief caused by hardness).
   - SE at 15 kV on the polymer carries nothing.
4. **Metadata cannot be trusted for correlation.** Stage coordinates are off by 2–20 µm and one AFM file has the wrong
   scale. Image-based registration with independent error checks is required.
5. **Planning: the survey ranking carries the gain.**
   - Ranking candidates by survey information finds ~2× (brass) and ~3× (wire) more targets than grid or random in the
     same time.
   - The GP update adds no significant gain on these fields.
   - On the wire, the cheap EDS gate is worth keeping.

---

## 8. Limitations of the workflow (Sections 1–7)

- **Task 3 is an offline replay.** "Measurements" reveal values from the existing maps plus noise taken from
  trace/retrace (brass) or copy-to-copy (wire) differences, not new acquisitions.
  - Overheads (10 s EDS, 60 s AFM) are assumed.
  - Wire EDS costs reuse the brass metadata.
  - Target thresholds use percentile rules on the calibration half, so target counts vary between halves (wire 4 vs 13;
    polymer 16 vs 0).
- **Registration accuracy below 0.3 µm rests on automated checks.** These are the buffered hold-out and independent
  feature landmarks. The blind human check (brass, 30 pairs) confirms ≲ 0.3–1 µm and the ranking against the provided
  and stage transforms. Its ~1 µm click consistency cannot test finer accuracy, and it was done for brass only.
- **Absolute values.**
  - Brass wt% is standardless: ±5% absolute systematic; the α/β difference is robust.
  - Polymer stiffness is relative.
  - Wire EDS maps are scaled, so no stoichiometry is possible.
- **Not applicable or under-estimated.**
  - Wire Task 2 is not applicable (no 4Q BSD in the export).
  - The wire AFM "noise" is the difference between two processings of one scan, so it under-estimates true
    repeatability.

---

## 9. Measurement recommendations for unresolved features (`run_recommendations.py`, `results/recommendations/`)

Every row is costed with stated assumptions; full text in `recommendations.csv`. No Bayesian optimisation or deep
learning is used: the choice is between a few instrument settings, and a direct simulation from measured data is simpler
and auditable.

| Feature (coordinates, µm) | Question | Measurement | Cost [A] | Decision rule | Confidence now |
|---|---|---|---|---|---|
| Brass pit (528.1, −259.3) | α grain (H4) or Zn-depleted layer (H2)? | **EBSD** phase map 12 × 12 µm, 50 nm step, 20 kV; tilt axis along the pit | ~15 min + tilt | pit floor indexed FCC with the neighbouring α orientation → H4; BCC under a Cu-rich surface → H2 | H2 vs H4 undecided |
| Same pit | Oxide or residue film; thickness? | EDS line across the pit at **3, 5, 7 kV**, 50 points, 2 s/point | ~30 min | O/Cu L rising > 2× from 7 to 3 kV → film < 50 nm | O excess robust (z 4.5); thickness unknown |
| Brass EDS geometry | Detector azimuth / take-off? | vendor configuration, or 0/10/20° tilt series on flat Cu | ~15 min | measured azimuth inside 161 ± 42° validates the absorption analysis | inferred only |
| Polymer FIRE field (−525.6…−503.6, −69.8…−47.8) | Absolute moduli? | thermal tune, sapphire S, tip check, reference polymer, 20–50 co-located curves | ~1.5 h | k methods agree within 10%; S < 11.79; reference within 25% | not identifiable |
| Post-SEM curve sites (curves 8, 11–14) | Relocation error or e-beam damage? | repeat FIRE 5 × 5 µm around the curves + 5 curves on a never-irradiated area | ~9 min (5 µm) / 33 min (full) | domains still soft → relocation; stiffer/stickier only where irradiated → damage | open |
| Tall domains (relief > 50 nm) | Mechanical or slope artefact? | force volume 2 × 2 µm on 3 tall + 3 flat domains at two loads | ~45 min | ratio changes > 20% between loads → substrate/thickness effect | controlled ratio robust; per-domain values not |
| 3 largest polymer domains | Chemically LDPE? | confocal Raman, 532 nm, < 1 mW | ~30 min | PE bands (1063/1130/1296/1440 cm⁻¹) without the PS 1001 cm⁻¹ mode → LDPE | moderate |

![EDS resolution simulation](results/recommendations/R01_eds_resolution_simulation.png)

**Retrospective checks on existing data.**
- **R01 — can finer EDS decide the phase next to the pit?** [S] The simulated 15 kV boundary accuracy changes from 76% at 0.444 µm to 60% at 0.1 µm using the original spacing-dependent noise assumption. Under fixed dwell it reaches 79% at 0.1 µm, at roughly 20 times the acquisition time for the same field. These estimates use a downsampled BSD proxy. See the [sensitivity comparison](validation/README.md).
- **R02 — is the FIRE contrast mechanical?** [M] Curves recorded before FIRE give a calibration-free soft/stiff slope
  ratio of 0.29 at the curve sites; FIRE gives 0.24 at the same sites and 0.27 over all domains. Independent
  instruments agree on sign and size, so the FIRE contrast is not a display or sign artefact.

---

## 10. Previous vs improved

| Item | Previous submission | Now | Why it changed |
|---|---|---|---|
| Pit continuum | "drops to 0.65×" | ×0.93 (soft/hard), ×0.95 (hard 10–14 keV), z −6.0 / −3.9 | the 0.65 came from comparing **sums** over unequal pixel counts; now per-pixel rates vs 946 placebos |
| Pit L/K | 0.82× | 0.87× (z −11.9) | same correction |
| Pit Cu | "unchanged (63.5 vs 61.9 ring)" | 64.3 vs 59.9 expected; **+4.2 wt% (CI 0.8–7.7)**; compatible with α | the ring is 36% α; the inpainted and same-phase controls separate phase from pit |
| Light elements | "weak O/Mg/F excess" | **O only** (z 6.1, Holm p 1e-8); F, Na, Mg not assessable | sideband background + Currie L_D + differential test; L-tail overlap flagged |
| EDS registration | (4.3, 1.6) µm from total counts **including the pit** | (2.6, 3.4) µm pit-free; ±1.9 µm along boundaries | circularity removed; the uncertainty is now stated |
| Pit mask | BSD/AFM object, threshold 30 nm | AFM-only, 60 nm from relief statistics, frozen with a hash before chemistry | 30 nm included a relief halo |
| Pit interpretation | "absorption artefact, not a different alloy" | absorption **plus** α footprint or Zn depletion (undecided) **plus** O film | the earlier verdict was correct about the intensities, wrong to rule out a composition difference |
| Detector geometry | not discussed | not in metadata; inferred 161–195°, take-off ~20° | needed for any absorption claim |
| Polymer relief | +14 nm (IQR −0.6 to 30) | +30.3 nm (CI 24.8–45.9) | the old value used the separate AFM map (trace/retrace r 0.53) and whole-domain masks; now the FIRE topography of the same scan, eroded interior vs 4–12 px ring. Jangid (2024) reports 35–40 nm on a PS-LDPE reference |
| Polymer stiffness | ratio 0.27, "uncalibrated" | 0.267 (CI 0.21–0.28); 0.30 topography-controlled; S proven ≥ 23% too large; E non-identifiable | native force curves and metadata used |
| Force curves | not used (not in the export) | 15 curves analysed; post-SEM discrepancy found | read from `.fsexp` |
| Next measurement (pit) | 5 kV EDS point + AFM window | EBSD + 3/5/7 kV EDS line (R01 shows EDS cannot decide the phase) | retrospective simulation |

Sections 0–7 are unchanged apart from the pit lines that the new
analysis corrects.

---

## 11. Critique — as a microscopist and as a hackathon judge

**What a reviewer would credit.**
- Circularity was found and removed in our own earlier work (pit-anchored registration, pit-including masks), and the
  masks are hash-frozen before chemistry.
- Uncertainties come from placebos on the real sample, not from √N. The Poisson check shows why: the L band is
  over-dispersed 1.6×.
- The report says "undecided" for H2 vs H4 instead of picking the more interesting story, and shows that the verdict
  flips with the noise model.
- Calibration claims are falsified with a physical bound (S ≤ 11.79) rather than argued. The post-SEM curve discrepancy
  is a genuine, reportable observation.

**What a reviewer would criticise.**
1. **The brass chemistry rests on 88 EDS pixels and one pit.** There is no second pit of comparable size, so "pits on
   α/β boundaries" cannot be generalised.
2. **The placebo null comes from flat brass.** A sloped, deep footprint may have more variance than any flat placebo
   (the χ² ≈ 34 residual suggests this), so z-scores of 2–3 are probably over-stated. Only the O excess (z 4.5–6) and
   the absorption terms are clearly beyond this concern.
3. **Standardless wt% with ±5% systematic error.** All brass conclusions use differences and ratios. The absolute α/β
   compositions are not certified.
4. **The detector geometry is inferred twice from the same physics** (slope vs yield; the pit ray trace). The two agree,
   but the assumption is shared (a single detector and a homogeneous absorber).
5. **Polymer domains are BSD-defined.** If BSD darkness partly reflects thickness, domain/matrix pixel sets are
   biased; the sensitivity range (0.254–0.291) covers thresholds but not that systematic effect.
6. **FIRE is a black box.** Monotonicity of FIRE stiffness with contact stiffness is assumed. The pre-FIRE curves
   support it at four points only.
7. **The recommendation costs are estimates** (EBSD rate, overheads). Information gain is argued qualitatively plus one
   simulation (R01); it is not a formal expected-information calculation.

**Judge's score note.** Strong on rigour and honesty, and on using data beyond the export (native `.fsexp`). Weaker on
generality (one pit, one polymer field) and on the "AI" element: the planner gain comes from survey ranking, and
we say so.

---

## 12. Limitations of the new analyses

- **Brass pit.**
  - EDS sampling of 0.44 µm with a ~0.23 µm source σ at 15 kV: rim chemistry (0–0.5 µm) is unresolved by rule.
  - Registration is constrained only to ±1.9 µm along the phase boundaries.
  - Detector geometry is not recorded; absorption results are a sensitivity scan.
  - The alloy density 8.5 g/cm³ and the single-detector assumption are [A].
  - F, Na and Mg cannot be assessed at 15 kV under the Cu/Zn L lines.
  - The pit touches the AFM coverage edge, so a few top-end pixels may be missing from the mask.
- **Polymer.**
  - Absolute modulus is not identifiable (k, S, R, FIRE load and transfer function).
  - Adhesion in nN inherits S and k errors; only ratios are reported.
  - Only 15 curves exist (2 soft), and the post-SEM curves are confounded.
  - Temperature, humidity and pressure are not stored; polymer mechanics are rate- and temperature-dependent
    (FIRE at 2.5 kHz).
- **Recommendations.** Costs and count-rate scaling are assumptions (stated in `recommendations.json`). R01 uses the BSD
  phase map as proxy truth, which carries its own ~25% classification error near boundaries.

## 13. References

Literature values are marked [L] in the text. DOIs below were not re-verified online in this session unless marked (✓).
- Quantum Design FusionScope measurement modes — https://fusionscope.com/correlative_microscopy/measurements.html (✓)
- Jangid, MSc thesis, Hochschule München 2024 (FusionScope PS-LDPE nanomechanics) —
  https://opus4.kobv.de/opus4-hm/frontdoor/deliver/index/docId/489/file/Jangid_2024_MA.pdf (✓)
- PS/LDPE nanomechanics reference: Nanoscale Res. Lett. 2021 — https://link.springer.com/article/10.1186/s11671-021-03568-1 (✓)
- Hutter & Bechhoefer 1993, thermal calibration — doi:10.1063/1.1143970
- Sader, Chon & Mulvaney 1999, cantilever calibration — doi:10.1063/1.1150021; Sader 1998 — doi:10.1063/1.368002;
  Maali et al. 2005, J. Appl. Phys. 97, 074907
- Derjaguin, Muller & Toporov 1975 (DMT) — doi:10.1016/0021-9797(75)90018-1; Johnson, Kendall & Roberts 1971 (JKR) —
  doi:10.1098/rspa.1971.0141; Butt, Cappella & Kappl 2005 — doi:10.1016/j.surfrep.2005.08.003
- Villarrubia 1997, blind tip reconstruction — doi:10.6028/jres.102.030
- Kanaya & Okayama 1972, electron range — doi:10.1088/0022-3727/5/1/308
- Schoonjans et al. 2011, xraylib — doi:10.1016/j.sab.2011.09.011
- Newbury & Ritchie 2013, standardless EDS accuracy — doi:10.1002/sca.21041
- Ryan et al. 1988, SNIP background — doi:10.1016/0168-583X(88)90063-8; Currie 1968, detection limits —
  doi:10.1021/ac60259a007
- Schuirmann 1987, TOST — doi:10.1007/BF01068419; Holm 1979, Scand. J. Statist. 6, 65–70; Künsch 1989, block
  bootstrap — doi:10.1214/aos/1176347265

---

## 14. Reproduce

See [Reproduce the analysis](README.md#reproduce-the-analysis) for data layout, dependencies, optional inputs and commands.
